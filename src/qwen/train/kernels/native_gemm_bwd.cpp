#include "train/kernels/native_gemm_bwd.h"

#include <algorithm>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/command.h>

#include "train/kernels/native_gemm_bwd_kernel.h"

namespace luisa::qwen::train::kernels {
namespace {

using compute::NativeShader;
using compute::NativeShaderCompileInfo;
using compute::NativeShaderExt;
using compute::NativeShaderLanguage;
using compute::NativeShaderSourceType;
using compute::Usage;

constexpr uint32_t binding_count = 3u;
constexpr uint32_t scalar_bytes = 8u * sizeof(uint32_t);
constexpr NativeGemmBwdConfig tiles[NativeGemmBwd::tile_count] = {
    {64u, 64u, 32u, 4u},
    {32u, 64u, 32u, 2u},
    {128u, 64u, 32u, 8u},
};
constexpr NativeGemmBwdConfig wgrad_tile{128u, 128u, 32u, 16u};

[[nodiscard]] Status err(StatusCode code, luisa::string message, luisa::string detail = {}) {
    return Status::error(code, std::move(message), std::move(detail));
}

void substitute(luisa::string &text, luisa::string_view token, uint32_t value) noexcept {
    const auto replacement = luisa::format("{}", value);
    for (auto pos = text.find(token); pos != luisa::string::npos;
         pos = text.find(token, pos + replacement.size())) {
        text.replace(pos, token.size(), replacement);
    }
}
void substitute(luisa::string &text, luisa::string_view token, luisa::string_view value) noexcept {
    for (auto pos = text.find(token); pos != luisa::string::npos;
         pos = text.find(token, pos + value.size())) {
        text.replace(pos, token.size(), value);
    }
}

[[nodiscard]] luisa::string_view entry_name(NativeGemmBwdKind kind) noexcept {
    switch (kind) {
        case NativeGemmBwdKind::forward: return "qwen_train_native_fwd";
        case NativeGemmBwdKind::dgrad: return "qwen_train_native_dgrad";
        case NativeGemmBwdKind::wgrad: return "qwen_train_native_wgrad";
    }
    return {};
}

[[nodiscard]] luisa::unique_ptr<compute::Command> fail(luisa::string *error,
                                                        luisa::string message) noexcept {
    if (error != nullptr) { *error = std::move(message); }
    return nullptr;
}

}// namespace

Status validate_native_gemm_bwd_config(const NativeGemmBwdConfig &cfg) noexcept {
    if (cfg.block_k != 32u || cfg.block_m == 0u || cfg.block_n == 0u ||
        cfg.block_m % 32u != 0u || cfg.block_n % 32u != 0u) {
        return err(StatusCode::unsupported, "native training GEMM requires 32x32 warp tiles and BK=32");
    }
    const auto nw = cfg.block_n / 32u;
    if (cfg.warps == 0u || nw == 0u || cfg.warps % nw != 0u ||
        cfg.block_m != (cfg.warps / nw) * 32u) {
        return err(StatusCode::unsupported, "native training GEMM warp grid does not tile the block");
    }
    const auto block = static_cast<uint64_t>(cfg.block());
    if ((static_cast<uint64_t>(cfg.block_m) * 16u) % block != 0u ||
        (static_cast<uint64_t>(cfg.block_n) * 16u) % block != 0u) {
        return err(StatusCode::unsupported, "native training GEMM staging must divide the CTA evenly");
    }
    const auto smem = 2ull * (static_cast<uint64_t>(cfg.block_m) + cfg.block_n) * 20ull * 4ull;
    if (smem > 48ull * 1024ull) {
        return err(StatusCode::unsupported, "native training GEMM shared tile exceeds 48 KiB",
                   luisa::format("{} B", smem));
    }
    return Status::success();
}

Result<NativeGemmBwdPlan> plan_native_gemm_bwd(
    uint64_t out_m, uint64_t out_n, const NativeGemmBwdConfig &cfg) noexcept {
    if (auto status = validate_native_gemm_bwd_config(cfg); !status.ok()) {
        return Result<NativeGemmBwdPlan>::failure(std::move(status));
    }
    NativeGemmBwdPlan plan;
    plan.block = cfg.block();
    if (out_m == 0u || out_n == 0u) { return Result<NativeGemmBwdPlan>::success(plan); }
    const auto bx = (out_m + cfg.block_m - 1u) / cfg.block_m;
    const auto by = (out_n + cfg.block_n - 1u) / cfg.block_n;
    if (by > 65535u || bx > 0x7FFFFFFFull / plan.block) {
        return Result<NativeGemmBwdPlan>::failure(err(
            StatusCode::unsupported, "native training GEMM grid exceeds the CUDA dispatch envelope"));
    }
    plan.blocks_x = static_cast<uint32_t>(bx);
    plan.blocks_y = static_cast<uint32_t>(by);
    plan.threads_x = plan.blocks_x * plan.block;
    return Result<NativeGemmBwdPlan>::success(plan);
}

luisa::span<const NativeGemmBwdConfig> native_gemm_bwd_tiles() noexcept {
    return luisa::span<const NativeGemmBwdConfig>{tiles, NativeGemmBwd::tile_count};
}

luisa::string native_gemm_bwd_cuda_source(NativeGemmBwdKind kind,
                                           const NativeGemmBwdConfig &cfg) {
    if (!validate_native_gemm_bwd_config(cfg).ok()) { return {}; }
    auto source = luisa::string{native_gemm_bwd_cuda_template};
    substitute(source, "@MODE@", static_cast<uint32_t>(kind));
    substitute(source, "@BM@", cfg.block_m);
    substitute(source, "@BN@", cfg.block_n);
    substitute(source, "@WARPS@", cfg.warps);
    substitute(source, "@ENTRY@", entry_name(kind));
    return source;
}

Status NativeGemmBwd::create(compute::Device &device) noexcept {
    reset();
    if (luisa::string_view{device.backend_name()} != "cuda") {
        return err(StatusCode::unsupported, "native training GEMM is CUDA-only",
                   luisa::string{device.backend_name()});
    }
    auto *ext = device.extension<NativeShaderExt>();
    if (ext == nullptr) {
        return err(StatusCode::unsupported, "CUDA NativeShaderExt/NVRTC is unavailable");
    }
    _ext = ext;
    Clock clock;
    clock.tic();
    const auto compile_one = [&](NativeGemmBwdKind kind, const NativeGemmBwdConfig &cfg,
                                 NativeShader &out, luisa::string &error) -> bool {
        auto source = native_gemm_bwd_cuda_source(kind, cfg);
        NativeShaderCompileInfo info;
        info.language = NativeShaderLanguage::CUDA_NVRTC;
        info.source = luisa::string_view{source};
        info.source_type = NativeShaderSourceType::SourceCode;
        info.entry_point = entry_name(kind);
        info.block_size = make_uint3(cfg.block(), 1u, 1u);
        info.push_constant_size = scalar_bytes;
        info.optimize = true;
        info.enable_fast_math = false;
        auto result = ext->compile(info);
        if (!result.ok()) {
            error = luisa::string{result.error};
            return false;
        }
        if (result.bindings.size() != binding_count) {
            error = luisa::format("native training GEMM reflected {} buffers, expected 3",
                                  result.bindings.size());
            return false;
        }
        auto metadata = ext->load(result);
        if (!metadata.valid()) {
            error = "native training GEMM load() rejected the module";
            return false;
        }
        if (metadata.bindings.size() != binding_count ||
            any(metadata.block_size != make_uint3(cfg.block(), 1u, 1u))) {
            error = "native training GEMM reflection/block-size contract mismatch";
            ext->destroy_shader(metadata.handle);
            return false;
        }
        out = NativeShader{*ext, std::move(metadata)};
        return true;
    };

    luisa::string error;
    for (uint32_t i = 0u; i < tile_count; ++i) {
        if (!compile_one(NativeGemmBwdKind::forward, tiles[i], _forward[i], error) ||
            !compile_one(NativeGemmBwdKind::dgrad, tiles[i], _dgrad[i], error)) {
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error, "CUDA NVRTC training GEMM compilation failed",
                       std::move(error));
        }
    }
    if (!compile_one(NativeGemmBwdKind::wgrad, wgrad_tile, _wgrad, error)) {
        _jit_ms = clock.toc();
        reset();
        return err(StatusCode::internal_error, "CUDA NVRTC training wgrad compilation failed",
                   std::move(error));
    }
    _jit_ms = clock.toc();
    _valid = true;
    LUISA_INFO("qwen train CUDA BF16 tensor-core GEMMs: fwd/dgrad 64x64,32x64,128x64; "
               "wgrad 128x128/16 warps; BK=32; cold JIT {:.1f} ms", _jit_ms);
    return Status::success();
}

void NativeGemmBwd::reset() noexcept {
    for (auto i = 0u; i < tile_count; ++i) {
        _forward[i].reset();
        _dgrad[i].reset();
    }
    _wgrad.reset();
    _valid = false;
    _ext = nullptr;
}

uint32_t NativeGemmBwd::_tile_for(uint64_t out_m, uint64_t out_n) const noexcept {
    static_cast<void>(out_m);
    static_cast<void>(out_n);
    return 2u;
}

luisa::unique_ptr<compute::Command> NativeGemmBwd::build_forward(
    const compute::BufferView<float> &x, const compute::BufferView<uint32_t> &w,
    const compute::BufferView<float> &y, uint32_t m, uint32_t n, uint32_t k,
    uint32_t y_stride, uint32_t y_col_offset, luisa::string *error) const noexcept {
    if (!_valid) { return fail(error, "native training GEMM is not compiled"); }
    if (m == 0u || n == 0u || k == 0u || (k & 1u) != 0u || y_stride < n) {
        return fail(error, "native BF16 forward needs nonzero M/N/K, even K and a valid output stride");
    }
    const auto index = _tile_for(m, n);
    auto planned = plan_native_gemm_bwd(m, n, tiles[index]);
    if (!planned.ok()) { return fail(error, luisa::string{planned.status.message}); }
    auto launcher = _forward[index].launcher();
    launcher.add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, w, Usage::READ)
        .add_buffer_by_index(2u, y, Usage::READ_WRITE)
        .add_uniform(m).add_uniform(n).add_uniform(k)
        .add_uniform(y_stride).add_uniform(y_col_offset)
        .add_uniform(0u).add_uniform(0u).add_uniform(0u);
    return std::move(launcher).build(make_uint3(planned.value->threads_x, planned.value->blocks_y, 1u));
}

luisa::unique_ptr<compute::Command> NativeGemmBwd::build_dgrad(
    const compute::BufferView<float> &dy, const compute::BufferView<uint32_t> &w,
    const compute::BufferView<float> &dx, uint32_t m, uint32_t n, uint32_t k,
    uint32_t dy_stride, uint32_t dy_col_offset, bool accumulate,
    luisa::string *error, uint32_t n_begin, uint32_t n_end, uint32_t n_slices) const noexcept {
    if (!_valid) { return fail(error, "native training GEMM is not compiled"); }
    if (n_end == 0u) { n_end = n; }
    if (m == 0u || n == 0u || k == 0u || (k & 1u) != 0u || dy_stride < n ||
        n_begin >= n_end || n_end > n || n_slices == 0u || n_slices > 65535u) {
        return fail(error, "native BF16 dgrad needs nonzero M/N/K, even K and a valid dY stride/N slice");
    }
    const auto index = _tile_for(m, k);
    auto planned = plan_native_gemm_bwd(m, k, tiles[index]);
    if (!planned.ok()) { return fail(error, luisa::string{planned.status.message}); }
    auto launcher = _dgrad[index].launcher();
    launcher.add_buffer_by_index(0u, dy, Usage::READ)
        .add_buffer_by_index(1u, w, Usage::READ)
        .add_buffer_by_index(2u, dx, Usage::READ_WRITE)
        .add_uniform(m).add_uniform(n).add_uniform(k)
        .add_uniform(dy_stride).add_uniform(dy_col_offset)
        .add_uniform(n_begin).add_uniform(n_end).add_uniform(accumulate ? 1u : 0u);
    return std::move(launcher).build(make_uint3(planned.value->threads_x, planned.value->blocks_y, n_slices));
}

luisa::unique_ptr<compute::Command> NativeGemmBwd::build_wgrad(
    const compute::BufferView<float> &dy, const compute::BufferView<float> &x,
    const compute::BufferView<float> &dw, uint32_t m, uint32_t n, uint32_t k,
    uint32_t dy_stride, uint32_t dy_col_offset, uint32_t m_begin, uint32_t m_end,
    bool accumulate, luisa::string *error, uint32_t m_slices) const noexcept {
    if (!_valid) { return fail(error, "native training GEMM is not compiled"); }
    if (n == 0u || k == 0u || m_begin >= m_end || m_end > m || dy_stride < n ||
        m_slices == 0u || m_slices > 65535u) {
        return fail(error, "native BF16 wgrad needs a nonempty M slice and valid N/K/dY stride");
    }
    auto planned = plan_native_gemm_bwd(n, k, wgrad_tile);
    if (!planned.ok()) { return fail(error, luisa::string{planned.status.message}); }
    auto launcher = _wgrad.launcher();
    launcher.add_buffer_by_index(0u, dy, Usage::READ)
        .add_buffer_by_index(1u, x, Usage::READ)
        .add_buffer_by_index(2u, dw, Usage::READ_WRITE)
        .add_uniform(m).add_uniform(n).add_uniform(k)
        .add_uniform(dy_stride).add_uniform(dy_col_offset)
        .add_uniform(m_begin).add_uniform(m_end).add_uniform(accumulate ? 1u : 0u);
    return std::move(launcher).build(make_uint3(planned.value->threads_x, planned.value->blocks_y, m_slices));
}

}// namespace luisa::qwen::train::kernels
