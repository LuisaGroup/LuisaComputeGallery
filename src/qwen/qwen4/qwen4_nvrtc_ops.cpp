// Qwen4-35B-A3B engine layer -- CUDA native NVRTC operators (Plan 03B).
// See qwen4_nvrtc_ops.h for the contract and qwen4_nvrtc_kernels.h for the
// device code.
//
// Never throws, no RTTI, fail-closed: every ordinary failure is a Status and
// create() never falls back to DSL.

#include "qwen4/qwen4_nvrtc_ops.h"

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/command.h>

#include "qwen4/qwen4_nvrtc_kernels.h"

namespace luisa::qwen4 {

namespace {

using compute::NativeShader;
using compute::NativeShaderCompileInfo;
using compute::NativeShaderExt;
using compute::NativeShaderLanguage;
using compute::NativeShaderSourceType;
using compute::Usage;

// Kernel slots of the qwen4_nvrtc_kernel_table() compile order.
enum KernelSlot : uint32_t {
    kEmbed = 0u,
    kGemv,
    kGemmTiled,
    kGemmTc,
    kMoeFused,
    kHcNorm,
    kHcSilu,
    kHcMix,
    kHcSig2,
    kHcInject,
    kPleGate,
    kPleConv,
    kGdnConv,
    kGdnRing,
    kGdnGates,
    kGdnRecurrent,
    kGdnChunk,
    kGdnOutNorm,
    kQsaPrepare,
    kQsaKvAppend,
    kQsaKvAppendFp8,
    kQsaCompress,
    kQsaTail,
    kQsaScore,
    kQsaTopk,
    kQsaAttn,
    kRouterTopk,
    kGather,
    kSwiglu,
    kScatter,
    kReduceShared,
    kArgmax,
    kSwigluSplit,// appended last: keeps every earlier slot index stable
    kKernelSlotCount
};
static_assert(kKernelSlotCount == 33u, "kernel slot table drifted");

[[nodiscard]] Status err_invalid(luisa::string message, luisa::string detail = {}) noexcept {
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}
[[nodiscard]] Status err_unsupported(luisa::string message, luisa::string detail = {}) noexcept {
    return Status::error(StatusCode::unsupported, std::move(message), std::move(detail));
}
[[nodiscard]] Status err_internal(luisa::string message, luisa::string detail = {}) noexcept {
    return Status::error(StatusCode::internal_error, std::move(message), std::move(detail));
}

[[nodiscard]] Status check_shapes(bool ok, luisa::string_view what) noexcept {
    if (ok) { return Status::success(); }
    return err_invalid(luisa::string{"qwen4 nvrtc shape mismatch: "} + luisa::string{what},
                       luisa::string{what});
}

// Packed codes per uint32 word of a format (2 bf16, 4 fp8/q8_0, 8 w4).
[[nodiscard]] constexpr uint32_t pack_of(Qwen4WeightFormat format) noexcept {
    return format == Qwen4WeightFormat::bf16 ? 2u
           : format == Qwen4WeightFormat::w4_a16 ? 8u
                                                 : 4u;
}

[[nodiscard]] constexpr uint32_t qwen4_kv_dtype_id(luisa::qwen::QwenKvDType dtype) noexcept {
    return dtype == luisa::qwen::QwenKvDType::f32      ? 0u
           : dtype == luisa::qwen::QwenKvDType::bf16 ? 1u
                                                     : 2u;
}

// Soft-validate + build + record. `validate()` runs the exact checks build()
// asserts on, so a binding mistake is a Status instead of a crash.
[[nodiscard]] Status finish_dispatch(compute::CommandList &cmd,
                                     compute::NativeShaderLauncher launcher,
                                     uint3 threads) noexcept {
    if (auto error = launcher.validate(); !error.empty()) {
        return err_internal("qwen4 nvrtc dispatch failed launcher validation",
                            std::move(error));
    }
    cmd << std::move(launcher).build(threads);
    return Status::success();
}

[[nodiscard]] uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

}// namespace

// ===========================================================================
// create
// ===========================================================================
Result<Qwen4NvrtcOps::Ptr> Qwen4NvrtcOps::create(compute::Device &device,
                                                 const Qwen4DslOps::Config &config) noexcept {
    using R = Result<Ptr>;
    // Fail closed FIRST: cuda_nvrtc exists only on the CUDA backend, and it
    // never silently degrades to DSL.
    if (luisa::string_view{device.backend_name()} != "cuda") {
        return R::failure(err_unsupported(
            "Qwen4NvrtcOps requires the CUDA backend (NativeShaderExt CUDA_NVRTC)",
            luisa::string{device.backend_name()}));
    }
    auto *ext = device.extension<NativeShaderExt>();
    if (ext == nullptr) {
        return R::failure(err_unsupported(
            "the CUDA backend exposes no NativeShaderExt; NVRTC native shaders are unavailable"));
    }
    if (config.format == Qwen4WeightFormat::w4_a16 &&
        (config.w4_group == 0u || config.w4_group > 128u ||
         (config.w4_group & (config.w4_group - 1u)) != 0u || config.w4_group % 8u != 0u)) {
        return R::failure(
            err_invalid("w4 group must be a power-of-two multiple of 8 in [8,128]", "w4_group"));
    }
    Ptr ops{new (luisa::allocate_with_allocator<Qwen4NvrtcOps>()) Qwen4NvrtcOps{}};
    ops->_format = config.format;
    ops->_group = config.format == Qwen4WeightFormat::bf16    ? 0u
                  : config.format == Qwen4WeightFormat::fp8_e4m3 ? 64u
                  : config.format == Qwen4WeightFormat::q8_0     ? 32u
                                                                 : config.w4_group;

    luisa::Clock clock;
    clock.tic();
    const auto table = qwen4_nvrtc_kernel_table();
    for (auto i = 0u; i < table.size(); i++) {
        auto &&desc = table[i];
        auto source = qwen4_nvrtc_compose_source(desc.entry);
        NativeShaderCompileInfo info;
        info.language = NativeShaderLanguage::CUDA_NVRTC;
        info.source = luisa::string_view{source};
        info.source_type = NativeShaderSourceType::SourceCode;
        info.entry_point = desc.entry;
        info.block_size = make_uint3(desc.block, 1u, 1u);
        // 0: let the CUDA route reflect the total scalar-parameter bytes.
        info.push_constant_size = 0u;
        info.optimize = true;
        // No fast math: exact IEEE FP32 softmax / L2 norm / GDN recurrence.
        info.enable_fast_math = false;
        auto result = ext->compile(info);
        if (!result.ok()) {
            ops->_jit_ms = clock.toc();
            return R::failure(err_internal(
                luisa::format("CUDA NVRTC compilation of kernel '{}' failed", desc.entry),
                luisa::string{result.error}));
        }
        if (result.bindings.size() != desc.bindings) {
            ops->_jit_ms = clock.toc();
            return R::failure(err_internal(
                luisa::format("kernel '{}' reflected {} buffer bindings, {} expected",
                              desc.entry, result.bindings.size(), desc.bindings)));
        }
        auto metadata = ext->load(result);
        if (!metadata.valid()) {
            ops->_jit_ms = clock.toc();
            return R::failure(err_internal(
                luisa::format("load() rejected the compiled kernel '{}'", desc.entry)));
        }
        if (metadata.bindings.size() != desc.bindings ||
            any(metadata.block_size != make_uint3(desc.block, 1u, 1u))) {
            ext->destroy_shader(metadata.handle);
            ops->_jit_ms = clock.toc();
            return R::failure(err_internal(
                luisa::format("kernel '{}' metadata mismatch after load()", desc.entry)));
        }
        ops->_shaders[i] = NativeShader{*ext, std::move(metadata)};
    }
    ops->_kernel_count = static_cast<uint32_t>(table.size());
    ops->_dummy = device.create_buffer<float>(1u);
    ops->_jit_ms = clock.toc();
    LUISA_INFO("qwen4 nvrtc ops: {} kernels compiled for format {}, cold JIT {:.1f} ms",
               ops->_kernel_count, luisa::string{qwen4_weight_format_name(ops->_format)},
               ops->_jit_ms);
    return R::success(std::move(ops));
}

// ===========================================================================
// embedding / matmul
// ===========================================================================
Status Qwen4NvrtcOps::embed_replicate4(compute::CommandList &cmd,
                                       compute::BufferView<uint32_t> ids,
                                       compute::BufferView<uint32_t> table,
                                       compute::BufferView<float> scales,
                                       compute::BufferView<float> X_out, uint32_t T, uint32_t H,
                                       uint32_t C, uint32_t vocab) noexcept {
    const uint32_t pack = pack_of(_format);
    if (auto s = check_shapes(T > 0u && H > 0u && C > 0u && vocab > 0u && ids.size() >= T &&
                                  X_out.size() >= static_cast<uint64_t>(T) * C * H &&
                                  table.size() >= (static_cast<uint64_t>(vocab) * H + pack - 1u) / pack,
                              "embed_replicate4");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kEmbed].launcher();
    launcher.add_buffer_by_index(0u, ids, Usage::READ)
        .add_buffer_by_index(1u, table, Usage::READ)
        .add_buffer_by_index(2u, scales, Usage::READ)
        .add_buffer_by_index(3u, X_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(H)
        .add_uniform(C)
        .add_uniform(vocab)
        .add_uniform(static_cast<uint32_t>(_format))
        .add_uniform(_group);
    const auto threads = static_cast<uint64_t>(T) * H;
    const auto blocks = (threads + 127u) / 128u;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::packed_gemv(compute::CommandList &cmd, compute::BufferView<float> x,
                                  compute::BufferView<uint32_t> w, compute::BufferView<float> scales,
                                  compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K,
                                  compute::BufferView<float> residual) noexcept {
    const uint32_t pack = pack_of(_format);
    const bool has_res = static_cast<bool>(residual);
    if (auto s = check_shapes(M >= 1u && M <= 8u && N > 0u && K > 0u && K % pack == 0u &&
                                  x.size() >= static_cast<uint64_t>(M) * K &&
                                  w.size() >= static_cast<uint64_t>(N) * K / pack &&
                                  y.size() >= static_cast<uint64_t>(M) * N &&
                                  (!has_res || residual.size() >= static_cast<uint64_t>(M) * N),
                              "packed_gemv");
        !s.ok()) {
        return s;
    }
    if (_format == Qwen4WeightFormat::q8_0 && K % 32u != 0u) {
        return err_invalid("q8_0 gemv requires K % 32 == 0", "K");
    }
    if (_format == Qwen4WeightFormat::w4_a16 && K % _group != 0u) {
        return err_invalid("w4 gemv requires K % group == 0", "K");
    }
    const auto residual_view = has_res ? residual : _dummy.view();
    auto launcher = _shaders[kGemv].launcher();
    launcher.add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, w, Usage::READ)
        .add_buffer_by_index(2u, scales, Usage::READ)
        .add_buffer_by_index(3u, residual_view, Usage::READ)
        .add_buffer_by_index(4u, y, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(N)
        .add_uniform(K)
        .add_uniform(static_cast<uint32_t>(_format))
        .add_uniform(_group)
        .add_uniform(has_res ? 1u : 0u);
    // One warp per output column, 4 warps per 128-thread block.
    const auto blocks = ceil_div_u32(N, 4u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(blocks * 128u, 1u, 1u));
}

Status Qwen4NvrtcOps::packed_gemm(compute::CommandList &cmd, compute::BufferView<float> x,
                                  compute::BufferView<uint32_t> w, compute::BufferView<float> scales,
                                  compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K,
                                  compute::BufferView<float> residual) noexcept {
    const uint32_t pack = pack_of(_format);
    const bool has_res = static_cast<bool>(residual);
    if (auto s = check_shapes(M >= 1u && N > 0u && K > 0u && K % pack == 0u &&
                                  x.size() >= static_cast<uint64_t>(M) * K &&
                                  w.size() >= static_cast<uint64_t>(N) * K / pack &&
                                  y.size() >= static_cast<uint64_t>(M) * N &&
                                  (!has_res || residual.size() >= static_cast<uint64_t>(M) * N),
                              "packed_gemm");
        !s.ok()) {
        return s;
    }
    if (_format == Qwen4WeightFormat::q8_0 && K % 32u != 0u) {
        return err_invalid("q8_0 gemm requires K % 32 == 0", "K");
    }
    if (_format == Qwen4WeightFormat::w4_a16 && K % _group != 0u) {
        return err_invalid("w4 gemm requires K % group == 0", "K");
    }
    const auto residual_view = has_res ? residual : _dummy.view();
    // Tensor-core path: M >= 16, N >= 64, K >= 32 with the 32-wide K tile
    // alignment (K % 32 == 0 implies the plan's K % 16 == 0 gate; every scaled
    // format's group divides the tile boundary handling in the kernel).
    const bool use_tc = M >= 16u && N >= 64u && K >= 32u && (K % 32u == 0u);
    auto launcher = (use_tc ? _shaders[kGemmTc] : _shaders[kGemmTiled]).launcher();
    launcher.add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, w, Usage::READ)
        .add_buffer_by_index(2u, scales, Usage::READ)
        .add_buffer_by_index(3u, residual_view, Usage::READ)
        .add_buffer_by_index(4u, y, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(N)
        .add_uniform(K)
        .add_uniform(static_cast<uint32_t>(_format))
        .add_uniform(_group)
        .add_uniform(has_res ? 1u : 0u);
    if (use_tc) {
        // Block tile 32(M) x 64(N), 256 threads.
        const auto gx = ceil_div_u32(N, 64u);
        const auto gy = ceil_div_u32(M, 32u);
        return finish_dispatch(cmd, std::move(launcher), make_uint3(gx * 256u, gy, 1u));
    }
    const auto threads = static_cast<uint64_t>(M) * N;
    const auto blocks = (threads + 127u) / 128u;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

// ===========================================================================
// hyper-connections
// ===========================================================================
Status Qwen4NvrtcOps::hc_branch_rmsnorm(compute::CommandList &cmd, compute::BufferView<float> X,
                                        compute::BufferView<float> w,
                                        compute::BufferView<float> norm_out, uint32_t T,
                                        uint32_t C, uint32_t H, float eps,
                                        Qwen4NormConvention conv) noexcept {
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u &&
                                  X.size() >= static_cast<uint64_t>(T) * C * H &&
                                  w.size() >= static_cast<uint64_t>(C) * H &&
                                  norm_out.size() >= static_cast<uint64_t>(T) * C * H,
                              "hc_branch_rmsnorm");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kHcNorm].launcher();
    launcher.add_buffer_by_index(0u, X, Usage::READ)
        .add_buffer_by_index(1u, w, Usage::READ)
        .add_buffer_by_index(2u, norm_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(C)
        .add_uniform(H)
        .add_uniform(eps)
        .add_uniform(conv == Qwen4NormConvention::one_plus_w ? 1u : 0u);
    const auto blocks = ceil_div_u32(T * C, 4u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(blocks * 128u, 1u, 1u));
}

Status Qwen4NvrtcOps::hc_silu_scale(compute::CommandList &cmd, compute::BufferView<float> down_out,
                                    compute::BufferView<float> r_out, uint32_t T, uint32_t B,
                                    uint32_t C) noexcept {
    if (auto s = check_shapes(T > 0u && B > 0u && C > 0u &&
                                  down_out.size() >= static_cast<uint64_t>(T) * B &&
                                  r_out.size() >= static_cast<uint64_t>(T) * B,
                              "hc_silu_scale");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kHcSilu].launcher();
    launcher.add_buffer_by_index(0u, down_out, Usage::READ)
        .add_buffer_by_index(1u, r_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(B)
        .add_uniform(1.0f / static_cast<float>(C));
    const auto threads = static_cast<uint64_t>(T) * B;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u,
                                      1u));
}

Status Qwen4NvrtcOps::hc_gate_mix_avg(compute::CommandList &cmd, compute::BufferView<float> norm_X,
                                      compute::BufferView<float> up_out,
                                      compute::BufferView<float> block_in, uint32_t T, uint32_t C,
                                      uint32_t H) noexcept {
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u &&
                                  norm_X.size() >= static_cast<uint64_t>(T) * C * H &&
                                  up_out.size() >= static_cast<uint64_t>(T) * C * H &&
                                  block_in.size() >= static_cast<uint64_t>(T) * H,
                              "hc_gate_mix_avg");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kHcMix].launcher();
    launcher.add_buffer_by_index(0u, norm_X, Usage::READ)
        .add_buffer_by_index(1u, up_out, Usage::READ)
        .add_buffer_by_index(2u, block_in, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(C)
        .add_uniform(H);
    const auto threads = static_cast<uint64_t>(T) * H;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u,
                                      1u));
}

Status Qwen4NvrtcOps::hc_scale_sigmoid2(compute::CommandList &cmd,
                                        compute::BufferView<float> inject_out,
                                        compute::BufferView<float> inj_out, uint32_t T,
                                        uint32_t C) noexcept {
    if (auto s = check_shapes(T > 0u && C > 0u &&
                                  inject_out.size() >= static_cast<uint64_t>(T) * C &&
                                  inj_out.size() >= static_cast<uint64_t>(T) * C,
                              "hc_scale_sigmoid2");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kHcSig2].launcher();
    launcher.add_buffer_by_index(0u, inject_out, Usage::READ)
        .add_buffer_by_index(1u, inj_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(C)
        .add_uniform(1.0f / static_cast<float>(C));
    const auto threads = static_cast<uint64_t>(T) * C;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u,
                                      1u));
}

Status Qwen4NvrtcOps::hc_post_inject(compute::CommandList &cmd, compute::BufferView<float> X_inout,
                                     compute::BufferView<float> y, compute::BufferView<float> inj,
                                     uint32_t T, uint32_t C, uint32_t H) noexcept {
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u &&
                                  X_inout.size() >= static_cast<uint64_t>(T) * C * H &&
                                  y.size() >= static_cast<uint64_t>(T) * H &&
                                  inj.size() >= static_cast<uint64_t>(T) * C,
                              "hc_post_inject");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kHcInject].launcher();
    launcher.add_buffer_by_index(0u, X_inout, Usage::READ_WRITE)
        .add_buffer_by_index(1u, y, Usage::READ)
        .add_buffer_by_index(2u, inj, Usage::READ)
        .add_uniform(T)
        .add_uniform(C)
        .add_uniform(H);
    const auto threads = static_cast<uint64_t>(T) * H;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u,
                                      1u));
}

// ===========================================================================
// PLE
// ===========================================================================
Status Qwen4NvrtcOps::ple_kv_norm_gate(compute::CommandList &cmd, compute::BufferView<float> X,
                                       compute::BufferView<float> K, compute::BufferView<float> V,
                                       compute::BufferView<float> w_k,
                                       compute::BufferView<float> w_q, compute::BufferView<float> gv,
                                       uint32_t T, uint32_t C, uint32_t H, float eps,
                                       Qwen4NormConvention conv) noexcept {
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u &&
                                  X.size() >= static_cast<uint64_t>(T) * C * H &&
                                  K.size() >= static_cast<uint64_t>(T) * C * H &&
                                  V.size() >= static_cast<uint64_t>(T) * H && w_k.size() >= H &&
                                  w_q.size() >= H && gv.size() >= static_cast<uint64_t>(T) * C * H,
                              "ple_kv_norm_gate");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kPleGate].launcher();
    launcher.add_buffer_by_index(0u, X, Usage::READ)
        .add_buffer_by_index(1u, K, Usage::READ)
        .add_buffer_by_index(2u, V, Usage::READ)
        .add_buffer_by_index(3u, w_k, Usage::READ)
        .add_buffer_by_index(4u, w_q, Usage::READ)
        .add_buffer_by_index(5u, gv, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(C)
        .add_uniform(H)
        .add_uniform(eps)
        .add_uniform(conv == Qwen4NormConvention::one_plus_w ? 1u : 0u);
    const auto blocks = ceil_div_u32(T * C, 4u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(blocks * 128u, 1u, 1u));
}

Status Qwen4NvrtcOps::ple_dilated_conv4_silu_add(
    compute::CommandList &cmd, compute::BufferView<float> gv, compute::BufferView<float> norm_conv_w,
    compute::BufferView<float> conv_w, compute::BufferView<float> history_in,
    compute::BufferView<float> X_inout, compute::BufferView<float> history_out, uint32_t T,
    uint32_t C, uint32_t H, uint32_t kernel, uint32_t dilation, float eps,
    Qwen4NormConvention conv) noexcept {
    const uint64_t sw = static_cast<uint64_t>(C) * H;
    const uint64_t hist = static_cast<uint64_t>(kernel - 1u) * dilation;
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u && kernel >= 2u && kernel <= 4u &&
                                  dilation >= 1u && gv.size() >= static_cast<uint64_t>(T) * sw &&
                                  norm_conv_w.size() >= sw && conv_w.size() >= sw * kernel &&
                                  history_in.size() >= hist * sw &&
                                  X_inout.size() >= static_cast<uint64_t>(T) * sw &&
                                  history_out.size() >= hist * sw,
                              "ple_dilated_conv4_silu_add");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kPleConv].launcher();
    launcher.add_buffer_by_index(0u, gv, Usage::READ)
        .add_buffer_by_index(1u, norm_conv_w, Usage::READ)
        .add_buffer_by_index(2u, conv_w, Usage::READ)
        .add_buffer_by_index(3u, history_in, Usage::READ)
        .add_buffer_by_index(4u, X_inout, Usage::READ_WRITE)
        .add_buffer_by_index(5u, history_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(C)
        .add_uniform(H)
        .add_uniform(kernel)
        .add_uniform(dilation)
        .add_uniform(eps)
        .add_uniform(conv == Qwen4NormConvention::one_plus_w ? 1u : 0u);
    const auto blocks = ceil_div_u32(T * C, 4u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(blocks * 128u, 1u, 1u));
}

// ===========================================================================
// GDN
// ===========================================================================
Status Qwen4NvrtcOps::gdn_conv4_silu_l2norm(compute::CommandList &cmd,
                                            compute::BufferView<float> qkv_in,
                                            compute::BufferView<float> conv_w,
                                            compute::BufferView<float> history_in,
                                            compute::BufferView<float> q_out,
                                            compute::BufferView<float> k_out,
                                            compute::BufferView<float> v_out, uint32_t T,
                                            uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim,
                                            uint32_t kernel, float eps) noexcept {
    const uint64_t q_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t qkv = 2u * q_dim + static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(T > 0u && qk_heads > 0u && v_heads > 0u && head_dim > 0u &&
                                  head_dim % 32u == 0u && head_dim <= 128u && kernel >= 2u &&
                                  kernel <= 8u && qkv_in.size() >= static_cast<uint64_t>(T) * qkv &&
                                  conv_w.size() >= qkv * kernel &&
                                  history_in.size() >= (kernel - 1u) * qkv &&
                                  q_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  k_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  v_out.size() >= static_cast<uint64_t>(T) * v_heads * head_dim,
                              "gdn_conv4_silu_l2norm");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kGdnConv].launcher();
    launcher.add_buffer_by_index(0u, qkv_in, Usage::READ)
        .add_buffer_by_index(1u, conv_w, Usage::READ)
        .add_buffer_by_index(2u, history_in, Usage::READ)
        .add_buffer_by_index(3u, q_out, Usage::READ_WRITE)
        .add_buffer_by_index(4u, k_out, Usage::READ_WRITE)
        .add_buffer_by_index(5u, v_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(qk_heads)
        .add_uniform(v_heads)
        .add_uniform(head_dim)
        .add_uniform(kernel)
        .add_uniform(eps);
    const auto warps = static_cast<uint64_t>(T) * (qk_heads + v_heads);
    const auto blocks = (warps + 3u) / 4u;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::gdn_conv_ring_update(compute::CommandList &cmd,
                                           compute::BufferView<float> qkv_in,
                                           compute::BufferView<float> history_in,
                                           compute::BufferView<float> history_out, uint32_t T,
                                           uint32_t qkv_dim, uint32_t kernel) noexcept {
    if (auto s = check_shapes(T > 0u && qkv_dim > 0u && kernel >= 2u &&
                                  qkv_in.size() >= static_cast<uint64_t>(T) * qkv_dim &&
                                  history_in.size() >= (kernel - 1u) * qkv_dim &&
                                  history_out.size() >= (kernel - 1u) * qkv_dim,
                              "gdn_conv_ring_update");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kGdnRing].launcher();
    launcher.add_buffer_by_index(0u, qkv_in, Usage::READ)
        .add_buffer_by_index(1u, history_in, Usage::READ)
        .add_buffer_by_index(2u, history_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(qkv_dim)
        .add_uniform(kernel);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(32u, 1u, 1u));
}

Status Qwen4NvrtcOps::gdn_gates(compute::CommandList &cmd, compute::BufferView<float> a,
                                compute::BufferView<float> b, compute::BufferView<float> a_log,
                                compute::BufferView<float> dt_bias, compute::BufferView<float> beta_out,
                                compute::BufferView<float> g_out, uint32_t T,
                                uint32_t v_heads) noexcept {
    if (auto s = check_shapes(T > 0u && v_heads > 0u &&
                                  a.size() >= static_cast<uint64_t>(T) * v_heads &&
                                  b.size() >= static_cast<uint64_t>(T) * v_heads &&
                                  a_log.size() >= v_heads && dt_bias.size() >= v_heads &&
                                  beta_out.size() >= static_cast<uint64_t>(T) * v_heads &&
                                  g_out.size() >= static_cast<uint64_t>(T) * v_heads,
                              "gdn_gates");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kGdnGates].launcher();
    launcher.add_buffer_by_index(0u, a, Usage::READ)
        .add_buffer_by_index(1u, b, Usage::READ)
        .add_buffer_by_index(2u, a_log, Usage::READ)
        .add_buffer_by_index(3u, dt_bias, Usage::READ)
        .add_buffer_by_index(4u, beta_out, Usage::READ_WRITE)
        .add_buffer_by_index(5u, g_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(v_heads);
    const auto threads = static_cast<uint64_t>(T) * v_heads;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u,
                                      1u));
}

Status Qwen4NvrtcOps::gdn_recurrent(compute::CommandList &cmd, compute::BufferView<float> q,
                                    compute::BufferView<float> k, compute::BufferView<float> v,
                                    compute::BufferView<float> beta, compute::BufferView<float> g,
                                    compute::BufferView<float> state, compute::BufferView<float> out,
                                    uint32_t T, uint32_t qk_heads, uint32_t v_heads,
                                    uint32_t head_dim) noexcept {
    const uint64_t qk_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(qk_heads > 0u && v_heads > 0u && v_heads % qk_heads == 0u &&
                                  head_dim > 0u && head_dim % 32u == 0u && head_dim <= 128u &&
                                  (T == 0u || (q.size() >= static_cast<uint64_t>(T) * qk_dim &&
                                               k.size() >= static_cast<uint64_t>(T) * qk_dim &&
                                               v.size() >= static_cast<uint64_t>(T) * v_dim &&
                                               beta.size() >= static_cast<uint64_t>(T) * v_heads &&
                                               g.size() >= static_cast<uint64_t>(T) * v_heads &&
                                               out.size() >= static_cast<uint64_t>(T) * v_dim)) &&
                                  state.size() >= static_cast<uint64_t>(v_heads) * head_dim * head_dim,
                              "gdn_recurrent");
        !s.ok()) {
        return s;
    }
    if (T == 0u) { return Status::success(); }
    auto launcher = _shaders[kGdnRecurrent].launcher();
    launcher.add_buffer_by_index(0u, q, Usage::READ)
        .add_buffer_by_index(1u, k, Usage::READ)
        .add_buffer_by_index(2u, v, Usage::READ)
        .add_buffer_by_index(3u, beta, Usage::READ)
        .add_buffer_by_index(4u, g, Usage::READ)
        .add_buffer_by_index(5u, state, Usage::READ_WRITE)
        .add_buffer_by_index(6u, out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(qk_heads)
        .add_uniform(v_heads)
        .add_uniform(head_dim);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(v_heads * 128u, 1u, 1u));
}

Status Qwen4NvrtcOps::gdn_chunk64_wy_ut(compute::CommandList &cmd, compute::BufferView<float> q,
                                        compute::BufferView<float> k, compute::BufferView<float> v,
                                        compute::BufferView<float> beta, compute::BufferView<float> g,
                                        compute::BufferView<float> state,
                                        compute::BufferView<float> w_scratch,
                                        compute::BufferView<float> v_new_scratch,
                                        compute::BufferView<float> out, uint32_t T,
                                        uint32_t qk_heads, uint32_t v_heads,
                                        uint32_t head_dim) noexcept {
    const uint64_t qk_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(qk_heads > 0u && v_heads > 0u && v_heads % qk_heads == 0u &&
                                  head_dim > 0u && head_dim <= 128u && T > 0u &&
                                  q.size() >= static_cast<uint64_t>(T) * qk_dim &&
                                  k.size() >= static_cast<uint64_t>(T) * qk_dim &&
                                  v.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  beta.size() >= static_cast<uint64_t>(T) * v_heads &&
                                  g.size() >= static_cast<uint64_t>(T) * v_heads &&
                                  out.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  w_scratch.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  v_new_scratch.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  state.size() >= static_cast<uint64_t>(v_heads) * head_dim * head_dim,
                              "gdn_chunk64_wy_ut");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kGdnChunk].launcher();
    launcher.add_buffer_by_index(0u, q, Usage::READ)
        .add_buffer_by_index(1u, k, Usage::READ)
        .add_buffer_by_index(2u, v, Usage::READ)
        .add_buffer_by_index(3u, beta, Usage::READ)
        .add_buffer_by_index(4u, g, Usage::READ)
        .add_buffer_by_index(5u, state, Usage::READ_WRITE)
        .add_buffer_by_index(6u, w_scratch, Usage::READ_WRITE)
        .add_buffer_by_index(7u, v_new_scratch, Usage::READ_WRITE)
        .add_buffer_by_index(8u, out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(qk_heads)
        .add_uniform(v_heads)
        .add_uniform(head_dim);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(v_heads * 128u, 1u, 1u));
}

Status Qwen4NvrtcOps::gdn_sigmoid_gated_rmsnorm(compute::CommandList &cmd,
                                                compute::BufferView<float> x,
                                                compute::BufferView<float> z,
                                                compute::BufferView<float> w,
                                                compute::BufferView<float> out, uint32_t T,
                                                uint32_t v_heads, uint32_t head_dim,
                                                float eps) noexcept {
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(T > 0u && v_heads > 0u && head_dim > 0u &&
                                  x.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  z.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  w.size() >= head_dim && out.size() >= static_cast<uint64_t>(T) * v_dim,
                              "gdn_sigmoid_gated_rmsnorm");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kGdnOutNorm].launcher();
    launcher.add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, z, Usage::READ)
        .add_buffer_by_index(2u, w, Usage::READ)
        .add_buffer_by_index(3u, out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(v_heads)
        .add_uniform(head_dim)
        .add_uniform(eps);
    const auto blocks = ceil_div_u32(T * v_heads, 4u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(blocks * 128u, 1u, 1u));
}

// ===========================================================================
// QSA
// ===========================================================================
Status Qwen4NvrtcOps::qsa_prepare_qkv_idx(compute::CommandList &cmd,
                                          compute::BufferView<float> q_gate,
                                          compute::BufferView<float> k_in,
                                          compute::BufferView<float> idx_qk,
                                          compute::BufferView<float> q_norm_w,
                                          compute::BufferView<float> k_norm_w,
                                          compute::BufferView<float> idx_q_norm_w,
                                          compute::BufferView<float> q_out,
                                          compute::BufferView<float> gate_out,
                                          compute::BufferView<float> k_out,
                                          compute::BufferView<float> idx_q_out,
                                          compute::BufferView<float> idx_raw_k_out, uint32_t T,
                                          uint32_t pos0, uint32_t q_heads, uint32_t kv_heads,
                                          uint32_t head_dim, uint32_t idx_q_heads,
                                          uint32_t idx_head_dim, uint32_t rope_dims,
                                          float rope_theta, float eps,
                                          Qwen4NormConvention conv) noexcept {
    const uint64_t q_dim = static_cast<uint64_t>(q_heads) * head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(kv_heads) * head_dim;
    const uint64_t idx_dim = static_cast<uint64_t>(idx_q_heads + 1u) * idx_head_dim;
    if (auto s = check_shapes(T > 0u && q_heads > 0u && kv_heads > 0u && head_dim > 0u &&
                                  idx_q_heads > 0u && idx_head_dim > 0u && rope_dims > 0u &&
                                  rope_dims % 2u == 0u && rope_dims <= head_dim &&
                                  rope_dims <= idx_head_dim &&
                                  q_gate.size() >= static_cast<uint64_t>(T) * 2u * q_dim &&
                                  k_in.size() >= static_cast<uint64_t>(T) * kv_dim &&
                                  idx_qk.size() >= static_cast<uint64_t>(T) * idx_dim &&
                                  q_norm_w.size() >= head_dim && k_norm_w.size() >= head_dim &&
                                  idx_q_norm_w.size() >= idx_head_dim &&
                                  q_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  gate_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  k_out.size() >= static_cast<uint64_t>(T) * kv_dim &&
                                  idx_q_out.size() >= static_cast<uint64_t>(T) * idx_q_heads * idx_head_dim &&
                                  idx_raw_k_out.size() >= static_cast<uint64_t>(T) * idx_head_dim,
                              "qsa_prepare_qkv_idx");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kQsaPrepare].launcher();
    launcher.add_buffer_by_index(0u, q_gate, Usage::READ)
        .add_buffer_by_index(1u, k_in, Usage::READ)
        .add_buffer_by_index(2u, idx_qk, Usage::READ)
        .add_buffer_by_index(3u, q_norm_w, Usage::READ)
        .add_buffer_by_index(4u, k_norm_w, Usage::READ)
        .add_buffer_by_index(5u, idx_q_norm_w, Usage::READ)
        .add_buffer_by_index(6u, q_out, Usage::READ_WRITE)
        .add_buffer_by_index(7u, gate_out, Usage::READ_WRITE)
        .add_buffer_by_index(8u, k_out, Usage::READ_WRITE)
        .add_buffer_by_index(9u, idx_q_out, Usage::READ_WRITE)
        .add_buffer_by_index(10u, idx_raw_k_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(pos0)
        .add_uniform(q_heads)
        .add_uniform(kv_heads)
        .add_uniform(head_dim)
        .add_uniform(idx_q_heads)
        .add_uniform(idx_head_dim)
        .add_uniform(rope_dims)
        .add_uniform(rope_theta)
        .add_uniform(eps)
        .add_uniform(conv == Qwen4NormConvention::one_plus_w ? 1u : 0u);
    const auto warps = static_cast<uint64_t>(T) * (q_heads + kv_heads + idx_q_heads + 1u);
    const auto blocks = (warps + 3u) / 4u;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::qsa_kv_append(compute::CommandList &cmd, compute::BufferView<float> k_in,
                                    compute::BufferView<float> v_in, Qwen4QsaCache &cache,
                                    uint32_t qsa_layer, uint32_t pos0, uint32_t T) noexcept {
    const auto &g = cache.geometry();
    const uint64_t kv_dim = static_cast<uint64_t>(g.qsa_kv_heads) * g.qsa_head_dim;
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() &&
                                  pos0 + T <= cache.max_context() &&
                                  k_in.size() >= static_cast<uint64_t>(T) * kv_dim &&
                                  v_in.size() >= static_cast<uint64_t>(T) * kv_dim,
                              "qsa_kv_append");
        !s.ok()) {
        return s;
    }
    if (cache.kv_dtype() == luisa::qwen::QwenKvDType::fp8_e4m3) {
        // One CTA per (touched 64-block, kv_head).
        const auto touched = (pos0 % 64u + T + 63u) / 64u;
        auto launcher = _shaders[kQsaKvAppendFp8].launcher();
        launcher.add_buffer_by_index(0u, k_in, Usage::READ)
            .add_buffer_by_index(1u, v_in, Usage::READ)
            .add_buffer_by_index(2u, cache.k_view(qsa_layer), Usage::READ_WRITE)
            .add_buffer_by_index(3u, cache.v_view(qsa_layer), Usage::READ_WRITE)
            .add_buffer_by_index(4u, cache.k_scale_view(qsa_layer), Usage::READ_WRITE)
            .add_buffer_by_index(5u, cache.v_scale_view(qsa_layer), Usage::READ_WRITE)
            .add_uniform(T)
            .add_uniform(g.qsa_kv_heads)
            .add_uniform(g.qsa_head_dim)
            .add_uniform(pos0)
            .add_uniform(cache.max_context());
        return finish_dispatch(cmd, std::move(launcher),
                               make_uint3(touched * g.qsa_kv_heads * 128u, 1u, 1u));
    }
    const uint32_t dtype_id = qwen4_kv_dtype_id(cache.kv_dtype());
    const uint32_t epw = dtype_id == 0u ? 1u : 2u;
    if (g.qsa_head_dim % epw != 0u) {
        return err_invalid("qsa_kv_append head_dim not word-aligned", "head_dim");
    }
    auto launcher = _shaders[kQsaKvAppend].launcher();
    launcher.add_buffer_by_index(0u, k_in, Usage::READ)
        .add_buffer_by_index(1u, v_in, Usage::READ)
        .add_buffer_by_index(2u, cache.k_view(qsa_layer), Usage::READ_WRITE)
        .add_buffer_by_index(3u, cache.v_view(qsa_layer), Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(g.qsa_kv_heads)
        .add_uniform(g.qsa_head_dim)
        .add_uniform(pos0)
        .add_uniform(cache.max_context())
        .add_uniform(dtype_id);
    const auto threads = static_cast<uint64_t>(T) * g.qsa_kv_heads * (g.qsa_head_dim / epw);
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u,
                                      1u));
}

Status Qwen4NvrtcOps::qsa_idx_compress_groups(compute::CommandList &cmd,
                                              compute::BufferView<float> idx_raw_k,
                                              Qwen4QsaCache &cache, uint32_t qsa_layer,
                                              compute::BufferView<float> idx_k_norm_w, uint32_t T,
                                              uint32_t rope_dims, float rope_theta, float eps,
                                              Qwen4NormConvention conv) noexcept {
    const uint32_t block_size = cache.block_size();
    const uint32_t idx_dim = cache.idx_head_dim();
    const uint32_t tail_len = cache.tail_len();
    const uint32_t group_start = cache.group_start_pos();
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() && idx_dim <= 256u &&
                                  idx_raw_k.size() >= static_cast<uint64_t>(T) * idx_dim &&
                                  idx_k_norm_w.size() >= idx_dim && rope_dims > 0u &&
                                  rope_dims % 2u == 0u && rope_dims <= idx_dim,
                              "qsa_idx_compress_groups");
        !s.ok()) {
        return s;
    }
    const uint32_t num_groups = (tail_len + T) / block_size;
    if (group_start / block_size + num_groups > cache.max_blocks()) {
        return err_invalid("qsa_idx_compress_groups exceeds max_blocks", "compressed_k");
    }
    if (num_groups > 0u) {
        auto launcher = _shaders[kQsaCompress].launcher();
        launcher.add_buffer_by_index(0u, idx_raw_k, Usage::READ)
            .add_buffer_by_index(1u, cache.raw_k_tail_view(qsa_layer), Usage::READ)
            .add_buffer_by_index(2u, idx_k_norm_w, Usage::READ)
            .add_buffer_by_index(3u, cache.compressed_k_view(qsa_layer), Usage::READ_WRITE)
            .add_uniform(T)
            .add_uniform(tail_len)
            .add_uniform(group_start)
            .add_uniform(block_size)
            .add_uniform(idx_dim)
            .add_uniform(rope_dims)
            .add_uniform(rope_theta)
            .add_uniform(eps)
            .add_uniform(conv == Qwen4NormConvention::one_plus_w ? 1u : 0u);
        if (auto s = finish_dispatch(cmd, std::move(launcher), make_uint3(num_groups * 128u, 1u, 1u));
            !s.ok()) {
            return s;
        }
    }
    // The tail rewrite is ordered AFTER the compress reads of the old tail.
    auto launcher = _shaders[kQsaTail].launcher();
    launcher.add_buffer_by_index(0u, idx_raw_k, Usage::READ)
        .add_buffer_by_index(1u, cache.raw_k_tail_view(qsa_layer), Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(tail_len)
        .add_uniform(block_size)
        .add_uniform(idx_dim);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(32u, 1u, 1u));
}

Status Qwen4NvrtcOps::qsa_idx_score_and_topk(compute::CommandList &cmd,
                                             compute::BufferView<float> idx_q,
                                             compute::BufferView<float> compressed_k,
                                             compute::BufferView<float> scores_scratch,
                                             compute::BufferView<int> selected_indices, uint32_t T,
                                             uint32_t pos0, uint32_t num_blocks,
                                             uint32_t block_size, uint32_t top_k_blocks,
                                             uint32_t idx_q_heads, uint32_t idx_head_dim,
                                             uint32_t row_stride) noexcept {
    const uint64_t max_selected = static_cast<uint64_t>(top_k_blocks) * block_size + block_size;
    const uint32_t blocks_per_query =
        T > 0u ? static_cast<uint32_t>((static_cast<uint64_t>(pos0) + T - 1u) / block_size + 1u)
               : 0u;
    if (auto s = check_shapes(T > 0u && block_size > 0u && top_k_blocks > 0u &&
                                  top_k_blocks <= 512u && idx_q_heads > 0u && idx_q_heads <= 4u &&
                                  idx_head_dim > 0u &&
                                  idx_q.size() >=
                                      static_cast<uint64_t>(T) * idx_q_heads * idx_head_dim &&
                                  compressed_k.size() >=
                                      static_cast<uint64_t>(num_blocks) * idx_head_dim &&
                                  scores_scratch.size() >=
                                      static_cast<uint64_t>(T) * blocks_per_query &&
                                  row_stride == max_selected + 1u &&
                                  selected_indices.size() >= static_cast<uint64_t>(T) * row_stride,
                              "qsa_idx_score_and_topk");
        !s.ok()) {
        return s;
    }
    if (static_cast<uint64_t>(pos0) + T >
        static_cast<uint64_t>(num_blocks) * block_size + block_size) {
        return err_invalid("qsa_idx_score_and_topk positions exceed the compressed cache",
                           "num_blocks");
    }
    {
        auto launcher = _shaders[kQsaScore].launcher();
        launcher.add_buffer_by_index(0u, idx_q, Usage::READ)
            .add_buffer_by_index(1u, compressed_k, Usage::READ)
            .add_buffer_by_index(2u, scores_scratch, Usage::READ_WRITE)
            .add_uniform(T)
            .add_uniform(pos0)
            .add_uniform(block_size)
            .add_uniform(idx_q_heads)
            .add_uniform(idx_head_dim)
            .add_uniform(blocks_per_query)
            .add_uniform(blocks_per_query);
        const auto warps = static_cast<uint64_t>(T) * blocks_per_query;
        const auto blocks = (warps + 3u) / 4u;
        if (auto s = finish_dispatch(cmd, std::move(launcher),
                                     make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
            !s.ok()) {
            return s;
        }
    }
    {
        auto launcher = _shaders[kQsaTopk].launcher();
        launcher.add_buffer_by_index(0u, scores_scratch, Usage::READ_WRITE)
            .add_buffer_by_index(1u, selected_indices, Usage::READ_WRITE)
            .add_uniform(T)
            .add_uniform(pos0)
            .add_uniform(block_size)
            .add_uniform(top_k_blocks)
            .add_uniform(blocks_per_query)
            .add_uniform(static_cast<uint32_t>(max_selected));
        if (auto s = finish_dispatch(cmd, std::move(launcher), make_uint3(T * 128u, 1u, 1u));
            !s.ok()) {
            return s;
        }
    }
    return Status::success();
}

Status Qwen4NvrtcOps::qsa_sparse_attn(compute::CommandList &cmd, compute::BufferView<float> q,
                                      compute::BufferView<float> gate, Qwen4QsaCache &cache,
                                      uint32_t qsa_layer, compute::BufferView<int> selected_indices,
                                      compute::BufferView<float> out, uint32_t T, uint32_t q_heads,
                                      uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected,
                                      uint32_t row_stride) noexcept {
    const uint64_t q_dim = static_cast<uint64_t>(q_heads) * head_dim;
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() && q_heads > 0u &&
                                  kv_heads > 0u && q_heads % kv_heads == 0u && head_dim > 0u &&
                                  head_dim % 32u == 0u && head_dim <= 256u &&
                                  row_stride == static_cast<uint64_t>(max_selected) + 1u &&
                                  q.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  gate.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  out.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  selected_indices.size() >= static_cast<uint64_t>(T) * row_stride,
                              "qsa_sparse_attn");
        !s.ok()) {
        return s;
    }
    const uint32_t dtype_id = qwen4_kv_dtype_id(cache.kv_dtype());
    const auto k_scale = dtype_id == 2u ? cache.k_scale_view(qsa_layer) : cache.k_view(qsa_layer);
    const auto v_scale = dtype_id == 2u ? cache.v_scale_view(qsa_layer) : cache.v_view(qsa_layer);
    auto launcher = _shaders[kQsaAttn].launcher();
    launcher.add_buffer_by_index(0u, q, Usage::READ)
        .add_buffer_by_index(1u, gate, Usage::READ)
        .add_buffer_by_index(2u, cache.k_view(qsa_layer), Usage::READ)
        .add_buffer_by_index(3u, cache.v_view(qsa_layer), Usage::READ)
        .add_buffer_by_index(4u, k_scale, Usage::READ)
        .add_buffer_by_index(5u, v_scale, Usage::READ)
        .add_buffer_by_index(6u, selected_indices, Usage::READ)
        .add_buffer_by_index(7u, out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(q_heads)
        .add_uniform(kv_heads)
        .add_uniform(head_dim)
        .add_uniform(cache.max_context())
        .add_uniform(dtype_id)
        .add_uniform(max_selected)
        .add_uniform(row_stride);
    const auto warps = static_cast<uint64_t>(T) * q_heads;
    const auto blocks = (warps + 3u) / 4u;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

// ===========================================================================
// MoE / sampling
// ===========================================================================
Status Qwen4NvrtcOps::moe_router_topk(compute::CommandList &cmd, compute::BufferView<float> logits,
                                      compute::BufferView<uint32_t> indices,
                                      compute::BufferView<float> weights, uint32_t T, uint32_t E,
                                      uint32_t top_k) noexcept {
    if (auto s = check_shapes(T > 0u && E > 0u && E <= 1024u && top_k > 0u && top_k <= 32u &&
                                  top_k <= E && logits.size() >= static_cast<uint64_t>(T) * E &&
                                  indices.size() >= static_cast<uint64_t>(T) * top_k &&
                                  weights.size() >= static_cast<uint64_t>(T) * top_k,
                              "moe_router_topk");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kRouterTopk].launcher();
    launcher.add_buffer_by_index(0u, logits, Usage::READ)
        .add_buffer_by_index(1u, indices, Usage::READ_WRITE)
        .add_buffer_by_index(2u, weights, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(E)
        .add_uniform(top_k);
    const auto blocks = ceil_div_u32(T, 4u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(blocks * 128u, 1u, 1u));
}

Status Qwen4NvrtcOps::moe_gather_tokens(compute::CommandList &cmd, compute::BufferView<float> x,
                                        compute::BufferView<uint32_t> token_perm,
                                        compute::BufferView<float> x_grouped, uint32_t assignments,
                                        uint32_t H) noexcept {
    if (auto s = check_shapes(assignments > 0u && H > 0u && token_perm.size() >= assignments &&
                                  x_grouped.size() >= static_cast<uint64_t>(assignments) * H,
                              "moe_gather_tokens");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kGather].launcher();
    launcher.add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, token_perm, Usage::READ)
        .add_buffer_by_index(2u, x_grouped, Usage::READ_WRITE)
        .add_uniform(assignments)
        .add_uniform(H);
    const auto threads = static_cast<uint64_t>(assignments) * H;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u,
                                      1u));
}

Status Qwen4NvrtcOps::swiglu(compute::CommandList &cmd, compute::BufferView<float> gate_up,
                             compute::BufferView<float> out, uint32_t M, uint32_t I) noexcept {
    if (auto s = check_shapes(M > 0u && I > 0u &&
                                  gate_up.size() >= static_cast<uint64_t>(M) * 2u * I &&
                                  out.size() >= static_cast<uint64_t>(M) * I,
                              "swiglu");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kSwiglu].launcher();
    launcher.add_buffer_by_index(0u, gate_up, Usage::READ)
        .add_buffer_by_index(1u, out, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(I);
    const auto threads = static_cast<uint64_t>(M) * I;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u,
                                      1u));
}

Status Qwen4NvrtcOps::swiglu_split(compute::CommandList &cmd, compute::BufferView<float> gate,
                                   compute::BufferView<float> up, compute::BufferView<float> out,
                                   uint32_t M, uint32_t I) noexcept {
    if (auto s = check_shapes(M > 0u && I > 0u &&
                                  gate.size() >= static_cast<uint64_t>(M) * I &&
                                  up.size() >= static_cast<uint64_t>(M) * I &&
                                  out.size() >= static_cast<uint64_t>(M) * I,
                              "swiglu_split");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kSwigluSplit].launcher();
    launcher.add_buffer_by_index(0u, gate, Usage::READ)
        .add_buffer_by_index(1u, up, Usage::READ)
        .add_buffer_by_index(2u, out, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(I);
    const auto threads = static_cast<uint64_t>(M) * I;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u,
                                      1u));
}

Status Qwen4NvrtcOps::moe_scatter_to_slots(compute::CommandList &cmd,
                                           compute::BufferView<float> y_grouped,
                                           compute::BufferView<uint32_t> token_ids,
                                           compute::BufferView<uint32_t> slot_ids,
                                           compute::BufferView<float> slot_outs,
                                           uint32_t assignments, uint32_t H,
                                           uint32_t top_k) noexcept {
    if (auto s = check_shapes(assignments > 0u && H > 0u && top_k > 0u &&
                                  y_grouped.size() >= static_cast<uint64_t>(assignments) * H &&
                                  token_ids.size() >= assignments && slot_ids.size() >= assignments,
                              "moe_scatter_to_slots");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kScatter].launcher();
    launcher.add_buffer_by_index(0u, y_grouped, Usage::READ)
        .add_buffer_by_index(1u, token_ids, Usage::READ)
        .add_buffer_by_index(2u, slot_ids, Usage::READ)
        .add_buffer_by_index(3u, slot_outs, Usage::READ_WRITE)
        .add_uniform(assignments)
        .add_uniform(H)
        .add_uniform(top_k);
    const auto threads = static_cast<uint64_t>(assignments) * H;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u,
                                      1u));
}

Status Qwen4NvrtcOps::moe_reduce_add_shared(compute::CommandList &cmd,
                                            compute::BufferView<float> slot_outs,
                                            compute::BufferView<float> weights,
                                            compute::BufferView<float> shared_out,
                                            compute::BufferView<float> shared_gate_logit,
                                            compute::BufferView<float> out, uint32_t T, uint32_t K,
                                            uint32_t H) noexcept {
    if (auto s = check_shapes(T > 0u && K > 0u && H > 0u &&
                                  slot_outs.size() >= static_cast<uint64_t>(T) * K * H &&
                                  weights.size() >= static_cast<uint64_t>(T) * K &&
                                  shared_out.size() >= static_cast<uint64_t>(T) * H &&
                                  shared_gate_logit.size() >= T &&
                                  out.size() >= static_cast<uint64_t>(T) * H,
                              "moe_reduce_add_shared");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kReduceShared].launcher();
    launcher.add_buffer_by_index(0u, slot_outs, Usage::READ)
        .add_buffer_by_index(1u, weights, Usage::READ)
        .add_buffer_by_index(2u, shared_out, Usage::READ)
        .add_buffer_by_index(3u, shared_gate_logit, Usage::READ)
        .add_buffer_by_index(4u, out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(K)
        .add_uniform(H);
    const auto threads = static_cast<uint64_t>(T) * H;
    return finish_dispatch(cmd, std::move(launcher),
                           make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u,
                                      1u));
}

Status Qwen4NvrtcOps::argmax_f32(compute::CommandList &cmd, compute::BufferView<float> logits,
                                 compute::BufferView<uint32_t> indices, uint32_t M,
                                 uint32_t vocab) noexcept {
    if (auto s = check_shapes(M > 0u && vocab > 0u &&
                                  logits.size() >= static_cast<uint64_t>(M) * vocab &&
                                  indices.size() >= M,
                              "argmax_f32");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kArgmax].launcher();
    launcher.add_buffer_by_index(0u, logits, Usage::READ)
        .add_buffer_by_index(1u, indices, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(vocab);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(M * 128u, 1u, 1u));
}

// ===========================================================================
// fused MoE expert
// ===========================================================================
bool Qwen4NvrtcOps::moe_expert_fused_eligible(uint32_t M, uint32_t I) const noexcept {
    const uint32_t pack = pack_of(_format);
    return M >= 1u && M <= 4u && I > 0u && I <= 512u && (I % pack) == 0u &&
           (_format != Qwen4WeightFormat::q8_0 || I % 32u == 0u) &&
           (_format != Qwen4WeightFormat::w4_a16 || I % _group == 0u);
}

Status Qwen4NvrtcOps::moe_expert_swiglu_down_fused(compute::CommandList &cmd,
                                                   compute::BufferView<float> x,
                                                   compute::BufferView<uint32_t> w_gate_up,
                                                   compute::BufferView<float> s_gate_up,
                                                   compute::BufferView<uint32_t> w_down,
                                                   compute::BufferView<float> s_down,
                                                   compute::BufferView<float> y, uint32_t M,
                                                   uint32_t H, uint32_t I) noexcept {
    const uint32_t pack = pack_of(_format);
    if (!moe_expert_fused_eligible(M, I)) {
        return err_invalid("moe_expert_swiglu_down_fused requires M in [1,4] and I <= 512 aligned",
                           "M/I");
    }
    if (auto s = check_shapes(H > 0u && H % pack == 0u &&
                                  (_format != Qwen4WeightFormat::q8_0 || H % 32u == 0u) &&
                                  (_format != Qwen4WeightFormat::w4_a16 || H % _group == 0u) &&
                                  x.size() >= static_cast<uint64_t>(M) * H &&
                                  w_gate_up.size() >= static_cast<uint64_t>(2u * I) * H / pack &&
                                  w_down.size() >= static_cast<uint64_t>(H) * I / pack &&
                                  y.size() >= static_cast<uint64_t>(M) * H,
                              "moe_expert_swiglu_down_fused");
        !s.ok()) {
        return s;
    }
    auto launcher = _shaders[kMoeFused].launcher();
    launcher.add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, w_gate_up, Usage::READ)
        .add_buffer_by_index(2u, s_gate_up, Usage::READ)
        .add_buffer_by_index(3u, w_down, Usage::READ)
        .add_buffer_by_index(4u, s_down, Usage::READ)
        .add_buffer_by_index(5u, y, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(H)
        .add_uniform(I)
        .add_uniform(static_cast<uint32_t>(_format))
        .add_uniform(_group);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(256u, 1u, 1u));
}

Status Qwen4NvrtcOps::moe_expert_forward(compute::CommandList &cmd, compute::BufferView<float> x,
                                         compute::BufferView<uint32_t> w_gate_up,
                                         compute::BufferView<float> s_gate_up,
                                         compute::BufferView<uint32_t> w_down,
                                         compute::BufferView<float> s_down,
                                         compute::BufferView<float> gate_up_scratch,
                                         compute::BufferView<float> act_scratch,
                                         compute::BufferView<float> y, uint32_t M, uint32_t H,
                                         uint32_t I) noexcept {
    // The fused single-CTA expert kernel eliminates 2 launch boundaries and
    // keeps the intermediate in shared memory, which wins for small launch-
    // bound shapes (H <= 256). At canonical widths (H = 2048, 6 MiB/expert),
    // one CTA occupies only 1 SM of an 80-SM GPU (~80x slower than the
    // multi-CTA packed_gemv -> swiglu -> packed_gemv NVRTC chain, as measured
    // by benchmark_qwen4), so route large-H experts to the multi-CTA chain
    // until Track C2 (multi-CTA grouped megakernel) lands.
    if (moe_expert_fused_eligible(M, I) && H <= 256u) {
        return moe_expert_swiglu_down_fused(cmd, x, w_gate_up, s_gate_up, w_down, s_down, y, M, H,
                                            I);
    }
    // Clean 3-step chain through the same primitives the DSL mode uses.
    if (auto s = check_shapes(M > 0u && I > 0u &&
                                  gate_up_scratch.size() >= static_cast<uint64_t>(M) * 2u * I &&
                                  act_scratch.size() >= static_cast<uint64_t>(M) * I,
                              "moe_expert_forward scratch");
        !s.ok()) {
        return s;
    }
    const bool small_m = M <= 8u;
    if (small_m) {
        if (auto s = packed_gemv(cmd, x, w_gate_up, s_gate_up, gate_up_scratch, M, 2u * I, H);
            !s.ok()) {
            return s;
        }
    } else {
        if (auto s = packed_gemm(cmd, x, w_gate_up, s_gate_up, gate_up_scratch, M, 2u * I, H);
            !s.ok()) {
            return s;
        }
    }
    if (auto s = swiglu(cmd, gate_up_scratch, act_scratch, M, I); !s.ok()) { return s; }
    if (small_m) {
        return packed_gemv(cmd, act_scratch, w_down, s_down, y, M, H, I);
    }
    return packed_gemm(cmd, act_scratch, w_down, s_down, y, M, H, I);
}

}// namespace luisa::qwen4
