#include "train/kernels/vk_coopmat_gemm_bwd.h"

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/command.h>

#include "inference/common/backend_caps.h"
#include "train/kernels/vk_coopmat_gemm_bwd_kernel.h"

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
[[nodiscard]] luisa::unique_ptr<compute::Command> fail(luisa::string *error,
                                                        luisa::string message) noexcept {
    if (error != nullptr) { *error = std::move(message); }
    return nullptr;
}

}// namespace

Result<VkCoopmatGemmBwdPlan> plan_vk_coopmat_gemm_bwd(
    uint64_t out_m, uint64_t out_n) noexcept {
    VkCoopmatGemmBwdPlan plan;
    if (out_m == 0u || out_n == 0u) { return Result<VkCoopmatGemmBwdPlan>::success(plan); }
    const auto bx = (out_n + 63u) / 64u;
    const auto by = (out_m + 63u) / 64u;
    if (by > 65535u || bx > 65535u || bx > 0x7FFFFFFFull / 128u) {
        return Result<VkCoopmatGemmBwdPlan>::failure(err(
            StatusCode::unsupported, "Vulkan training GEMM grid exceeds the dispatch envelope"));
    }
    plan.blocks_x = static_cast<uint32_t>(bx);
    plan.blocks_y = static_cast<uint32_t>(by);
    plan.threads_x = plan.blocks_x * vk_coopmat_gemm_bwd_block;
    return Result<VkCoopmatGemmBwdPlan>::success(plan);
}

luisa::string vk_coopmat_gemm_bwd_glsl_source(VkCoopmatGemmBwdKind kind) {
    auto source = luisa::string{vk_coopmat_gemm_bwd_glsl_template};
    substitute(source, "@MODE@", static_cast<uint32_t>(kind));
    return source;
}

Status VkCoopmatGemmBwd::create(compute::Device &device) noexcept {
    reset();
    const auto caps = qwen_probe_backend_caps(device);
    if (!caps.vk_coopmat_bf16 || caps.vk_coopmat_bf16_m != 16u ||
        caps.vk_coopmat_bf16_n != 16u || caps.vk_coopmat_bf16_k != 16u) {
        return err(StatusCode::unsupported,
                   "Vulkan training GEMM requires the probed 16x16x16 BF16 cooperative-matrix capability");
    }
    if (caps.max_shared_memory_bytes != 0u &&
        caps.max_shared_memory_bytes < vk_coopmat_gemm_bwd_shared_bytes) {
        return err(StatusCode::unsupported, "Vulkan training GEMM needs 24 KiB shared memory");
    }
    auto *ext = device.extension<NativeShaderExt>();
    if (ext == nullptr) {
        return err(StatusCode::unsupported, "Vulkan NativeShaderExt/GLSL is unavailable");
    }
    _ext = ext;
    Clock clock;
    clock.tic();
    const auto compile_one = [&](VkCoopmatGemmBwdKind kind, NativeShader &out,
                                 luisa::string &error) -> bool {
        auto source = vk_coopmat_gemm_bwd_glsl_source(kind);
        NativeShaderCompileInfo info;
        info.language = NativeShaderLanguage::GLSL;
        info.source = luisa::string_view{source};
        info.source_type = NativeShaderSourceType::SourceCode;
        info.entry_point = luisa::string_view{"main"};
        info.block_size = make_uint3(vk_coopmat_gemm_bwd_block, 1u, 1u);
        info.push_constant_size = scalar_bytes;
        info.optimize = true;
        info.enable_fast_math = false;
        auto result = ext->compile(info);
        if (!result.ok()) {
            error = luisa::string{result.error};
            return false;
        }
        if (result.bindings.size() != binding_count) {
            error = luisa::format("Vulkan training GEMM reflected {} buffers, expected 3",
                                  result.bindings.size());
            return false;
        }
        auto metadata = ext->load(result);
        if (!metadata.valid()) {
            error = "Vulkan training GEMM load() rejected the module";
            return false;
        }
        if (metadata.bindings.size() != binding_count ||
            any(metadata.block_size != make_uint3(vk_coopmat_gemm_bwd_block, 1u, 1u))) {
            error = "Vulkan training GEMM reflection/block-size contract mismatch";
            ext->destroy_shader(metadata.handle);
            return false;
        }
        out = NativeShader{*ext, std::move(metadata)};
        return true;
    };
    luisa::string error;
    if (!compile_one(VkCoopmatGemmBwdKind::forward, _forward, error) ||
        !compile_one(VkCoopmatGemmBwdKind::dgrad, _dgrad, error) ||
        !compile_one(VkCoopmatGemmBwdKind::wgrad, _wgrad, error)) {
        _jit_ms = clock.toc();
        reset();
        return err(StatusCode::internal_error,
                   "Vulkan GLSL cooperative-matrix training GEMM compilation failed",
                   std::move(error));
    }
    _jit_ms = clock.toc();
    _valid = true;
    LUISA_INFO("qwen train Vulkan BF16 cooperative-matrix GEMMs: 64x64x32, 128 threads, "
               "24 KiB shared, cold JIT {:.1f} ms", _jit_ms);
    return Status::success();
}

void VkCoopmatGemmBwd::reset() noexcept {
    _forward.reset();
    _dgrad.reset();
    _wgrad.reset();
    _valid = false;
    _ext = nullptr;
}

luisa::unique_ptr<compute::Command> VkCoopmatGemmBwd::build_forward(
    const compute::BufferView<float> &x, const compute::BufferView<uint32_t> &w,
    const compute::BufferView<float> &y, uint32_t m, uint32_t n, uint32_t k,
    uint32_t y_stride, uint32_t y_col_offset, luisa::string *error) const noexcept {
    if (!_valid) { return fail(error, "Vulkan training GEMM is not compiled"); }
    if (m == 0u || n == 0u || k == 0u || (k & 1u) != 0u || y_stride < n) {
        return fail(error, "Vulkan BF16 forward needs nonzero M/N/K, even K and a valid output stride");
    }
    auto plan = plan_vk_coopmat_gemm_bwd(m, n);
    if (!plan.ok()) { return fail(error, luisa::string{plan.status.message}); }
    auto launcher = _forward.launcher();
    launcher.add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, w, Usage::READ)
        .add_buffer_by_index(2u, y, Usage::READ_WRITE)
        .add_uniform(m).add_uniform(n).add_uniform(k)
        .add_uniform(y_stride).add_uniform(y_col_offset)
        .add_uniform(0u).add_uniform(0u).add_uniform(0u);
    return std::move(launcher).build(make_uint3(plan.value->threads_x, plan.value->blocks_y, 1u));
}

luisa::unique_ptr<compute::Command> VkCoopmatGemmBwd::build_dgrad(
    const compute::BufferView<float> &dy, const compute::BufferView<uint32_t> &w,
    const compute::BufferView<float> &dx, uint32_t m, uint32_t n, uint32_t k,
    uint32_t dy_stride, uint32_t dy_col_offset, bool accumulate,
    luisa::string *error, uint32_t n_begin, uint32_t n_end, uint32_t n_slices) const noexcept {
    if (!_valid) { return fail(error, "Vulkan training GEMM is not compiled"); }
    if (n_end == 0u) { n_end = n; }
    if (m == 0u || n == 0u || k == 0u || (k & 1u) != 0u || dy_stride < n ||
        n_begin >= n_end || n_end > n || n_slices == 0u || n_slices > 65535u) {
        return fail(error, "Vulkan BF16 dgrad needs nonzero M/N/K, even K and a valid dY stride/N slice");
    }
    auto plan = plan_vk_coopmat_gemm_bwd(m, k);
    if (!plan.ok()) { return fail(error, luisa::string{plan.status.message}); }
    auto launcher = _dgrad.launcher();
    launcher.add_buffer_by_index(0u, dy, Usage::READ)
        .add_buffer_by_index(1u, w, Usage::READ)
        .add_buffer_by_index(2u, dx, Usage::READ_WRITE)
        .add_uniform(m).add_uniform(n).add_uniform(k)
        .add_uniform(dy_stride).add_uniform(dy_col_offset)
        .add_uniform(n_begin).add_uniform(n_end).add_uniform(accumulate ? 1u : 0u);
    return std::move(launcher).build(make_uint3(plan.value->threads_x, plan.value->blocks_y, n_slices));
}

luisa::unique_ptr<compute::Command> VkCoopmatGemmBwd::build_wgrad(
    const compute::BufferView<float> &dy, const compute::BufferView<float> &x,
    const compute::BufferView<float> &dw, uint32_t m, uint32_t n, uint32_t k,
    uint32_t dy_stride, uint32_t dy_col_offset, uint32_t m_begin, uint32_t m_end,
    bool accumulate, luisa::string *error, uint32_t m_slices) const noexcept {
    if (!_valid) { return fail(error, "Vulkan training GEMM is not compiled"); }
    if (n == 0u || k == 0u || m_begin >= m_end || m_end > m || dy_stride < n ||
        m_slices == 0u || m_slices > 65535u) {
        return fail(error, "Vulkan BF16 wgrad needs a nonempty M slice and valid N/K/dY stride");
    }
    auto plan = plan_vk_coopmat_gemm_bwd(n, k);
    if (!plan.ok()) { return fail(error, luisa::string{plan.status.message}); }
    auto launcher = _wgrad.launcher();
    launcher.add_buffer_by_index(0u, dy, Usage::READ)
        .add_buffer_by_index(1u, x, Usage::READ)
        .add_buffer_by_index(2u, dw, Usage::READ_WRITE)
        .add_uniform(m).add_uniform(n).add_uniform(k)
        .add_uniform(dy_stride).add_uniform(dy_col_offset)
        .add_uniform(m_begin).add_uniform(m_end).add_uniform(accumulate ? 1u : 0u);
    return std::move(launcher).build(make_uint3(plan.value->threads_x, plan.value->blocks_y, m_slices));
}

}// namespace luisa::qwen::train::kernels
