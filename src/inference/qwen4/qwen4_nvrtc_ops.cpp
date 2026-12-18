// Qwen4-35B-A3B engine layer -- CUDA native NVRTC operators (Plan 03B).
// See qwen4_nvrtc_ops.h for the contract and qwen4_nvrtc_kernels.h for the
// device code.
//
// Never throws, no RTTI, fail-closed: every ordinary failure is a Status and
// create() never falls back to DSL.

#include "inference/qwen4/qwen4_nvrtc_ops.h"

#include <algorithm>
#include <limits>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/command.h>

#include "inference/qwen4/qwen4_ngram.h" // qwen4_ple_gamma_stride (shared with the PLE kernels)
#include "inference/qwen4/qwen4_nvrtc_kernels.h"

namespace luisa::qwen4
{

namespace
{

using compute::NativeShader;
using compute::NativeShaderCompileInfo;
using compute::NativeShaderExt;
using compute::NativeShaderLanguage;
using compute::NativeShaderSourceType;
using compute::Usage;

// Kernel slots of the qwen4_nvrtc_kernel_table() compile order.
enum KernelSlot : uint32_t
{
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
    kSwigluSplit, // appended after argmax: keeps every earlier slot index stable
    kMtpFcCombine,
    kMtpFlatNorm,
    // PR-3B (appended; keeps every earlier slot index stable).
    kArgmaxChecked,
    kLmHeadArgmaxPartial,
    kLmHeadArgmaxFinish,
    // PR-4A (appended).
    kGdnConvRingGatesFused,
    // PR-4B (appended).
    kMoeReduceInjectFused,
    kGemvHcInject,
    kGemmHcInjectTiled,
    // PR-5A (appended).
    kHcDownSilu,
    kHcUpMixInject,
    kHcNormDownSilu,
    // PR-5B (appended).
    kQsaPrepareAppend,
    kQsaPrepareAppendFp8,
    kQsaScoreTail,
    kQsaAttnSplitPartial,
    kQsaAttnSplitMerge,
    // PR-6A (appended).
    kMoeGroupedGateUp,
    kMoeGroupedDown,
    // PR-6B (appended).
    kSharedGateUpSwiglu,
    kSharedDownAndGate,
    // PR-3A (appended): TGSM-cached scalar GEMV and float4/uint4 GEMV.
    kGemvCached,
    kGemvVec,
    kKernelSlotCount
};
static_assert(kKernelSlotCount == 56u, "kernel slot table drifted");

[[nodiscard]] Status err_invalid(luisa::string message, luisa::string detail = {}) noexcept
{
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}
[[nodiscard]] Status err_unsupported(luisa::string message, luisa::string detail = {}) noexcept
{
    return Status::error(StatusCode::unsupported, std::move(message), std::move(detail));
}
[[nodiscard]] Status err_internal(luisa::string message, luisa::string detail = {}) noexcept
{
    return Status::error(StatusCode::internal_error, std::move(message), std::move(detail));
}

[[nodiscard]] Status check_shapes(bool ok, luisa::string_view what) noexcept
{
    if (ok) { return Status::success(); }
    return err_invalid(luisa::string{ "qwen4 nvrtc shape mismatch: " } + luisa::string{ what }, luisa::string{ what });
}

// Packed codes per uint32 word of a format (2 bf16, 4 fp8/q8_0, 8 w4).
[[nodiscard]] constexpr uint32_t pack_of(Qwen4WeightFormat format) noexcept
{
    return format == Qwen4WeightFormat::bf16 ? 2u : format == Qwen4WeightFormat::w4_a16 ? 8u :
                                                                                          4u;
}

[[nodiscard]] constexpr uint32_t qwen4_kv_dtype_id(luisa::qwen::QwenKvDType dtype) noexcept
{
    return dtype == luisa::qwen::QwenKvDType::f32 ? 0u : dtype == luisa::qwen::QwenKvDType::bf16 ? 1u :
                                                                                                   2u;
}

// Soft-validate + build + record. `validate()` runs the exact checks build()
// asserts on, so a binding mistake is a Status instead of a crash.
[[nodiscard]] Status finish_dispatch(compute::CommandList& cmd, compute::NativeShaderLauncher launcher, uint3 threads) noexcept
{
    if (auto error = launcher.validate(); !error.empty())
    {
        return err_internal("qwen4 nvrtc dispatch failed launcher validation", std::move(error));
    }
    cmd << std::move(launcher).build(threads);
    return Status::success();
}

[[nodiscard]] uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept
{
    return (a + b - 1u) / b;
}

// Checked 64-bit warp launch plan flattened into the 65,535-groups-per-
// dimension envelope: one 32-lane warp per work item, 4 warps per 128-thread
// block. `threads_x` is the x total-thread count (groups_x * 128) and
// `threads_y` the y group count (block y size is 1). Kernels recover the
// linear warp as ((blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x +
// threadIdx.x) >> 5. Overflow of either dimension is a fail-closed Status.
struct NvrtcLaunch2D {
    uint32_t groups_x{0};
    uint32_t groups_y{0};
    [[nodiscard]] uint32_t threads_x() const noexcept { return groups_x * 128u; }
};
[[nodiscard]] Result<NvrtcLaunch2D> plan_nvrtc_warp_launch(uint64_t warp_count) noexcept
{
    // 2^27 warps = 2^32 threads; keeping the total thread count in u32 makes
    // the 2D linear-thread formula exact without overflow. Real GEMV column
    // counts (vocab ~ 2.5e5) are far below this cap.
    constexpr uint64_t kMaxWarps = 1ull << 27u;
    if (warp_count == 0u || warp_count >= kMaxWarps)
    {
        return Result<NvrtcLaunch2D>::failure(
            err_invalid("qwen4 nvrtc warp count is outside the supported 32-bit thread envelope", "warps"));
    }
    const uint64_t blocks = (warp_count + 3u) / 4u;
    constexpr uint64_t kMaxGroups = 65535u;
    const uint64_t gx = std::min(blocks, kMaxGroups);
    const uint64_t gy = (blocks + gx - 1u) / gx;
    if (gy > kMaxGroups || gx > std::numeric_limits<uint32_t>::max() ||
        gy > std::numeric_limits<uint32_t>::max() || gx * 128u > std::numeric_limits<uint32_t>::max())
    {
        return Result<NvrtcLaunch2D>::failure(
            err_invalid("qwen4 nvrtc dispatch exceeds the 65535-groups-per-dimension envelope", "warps"));
    }
    return Result<NvrtcLaunch2D>::success(
        NvrtcLaunch2D{static_cast<uint32_t>(gx), static_cast<uint32_t>(gy)});
}

}// namespace

// ===========================================================================
// create
// ===========================================================================
Result<Qwen4NvrtcOps::Ptr> Qwen4NvrtcOps::create(compute::Device& device, const Qwen4DslOps::Config& config) noexcept
{
    using R = Result<Ptr>;
    // Fail closed FIRST: cuda_nvrtc exists only on the CUDA backend, and it
    // never silently degrades to DSL.
    if (luisa::string_view{ device.backend_name() } != "cuda")
    {
        return R::failure(err_unsupported(
            "Qwen4NvrtcOps requires the CUDA backend (NativeShaderExt CUDA_NVRTC)",
            luisa::string{ device.backend_name() }
        ));
    }
    auto *ext = device.extension<NativeShaderExt>();
    if (ext == nullptr)
    {
        return R::failure(err_unsupported(
            "the CUDA backend exposes no NativeShaderExt; NVRTC native shaders are unavailable"
        ));
    }
    if (config.format == Qwen4WeightFormat::w4_a16 &&
        (config.w4_group == 0u || config.w4_group > 128u ||
         (config.w4_group & (config.w4_group - 1u)) != 0u || config.w4_group % 8u != 0u))
    {
        return R::failure(
            err_invalid("w4 group must be a power-of-two multiple of 8 in [8,128]", "w4_group")
        );
    }
    Ptr ops{new (luisa::allocate_with_allocator<Qwen4NvrtcOps>()) Qwen4NvrtcOps{}};
    ops->_format = config.format;
    ops->_group  = config.format == Qwen4WeightFormat::bf16 ? 0u : config.format == Qwen4WeightFormat::fp8_e4m3 ? 64u :
                                                               config.format == Qwen4WeightFormat::q8_0         ? 32u :
                                                                                                                  config.w4_group;

    luisa::Clock clock;
    clock.tic();
    const auto table = qwen4_nvrtc_kernel_table();
    // Fail closed on enum/table drift BEFORE compiling or allocating anything:
    // the KernelSlot enum drives every dispatch site, so the table must carry
    // exactly one descriptor per slot.
    if (table.size() != static_cast<size_t>(kKernelSlotCount)) [[unlikely]]
    {
        ops->_jit_ms = clock.toc();
        return R::failure(err_internal(
            luisa::format("qwen4 nvrtc kernel table has {} entries, {} slots expected",
                          table.size(), static_cast<size_t>(kKernelSlotCount)),
            "qwen4_nvrtc_kernel_table"
        ));
    }
    ops->_shaders.reserve(table.size());
    for (auto i = 0u; i < table.size(); i++)
    {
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
        if (!result.ok())
        {
            ops->_jit_ms = clock.toc();
            return R::failure(err_internal(
                luisa::format("CUDA NVRTC compilation of kernel '{}' failed", desc.entry),
                luisa::string{ result.error }
            ));
        }
        if (result.bindings.size() != desc.bindings)
        {
            ops->_jit_ms = clock.toc();
            return R::failure(err_internal(
                luisa::format("kernel '{}' reflected {} buffer bindings, {} expected", desc.entry, result.bindings.size(), desc.bindings)
            ));
        }
        auto metadata = ext->load(result);
        if (!metadata.valid())
        {
            ops->_jit_ms = clock.toc();
            return R::failure(err_internal(
                luisa::format("load() rejected the compiled kernel '{}'", desc.entry)
            ));
        }
        if (metadata.bindings.size() != desc.bindings ||
            any(metadata.block_size != make_uint3(desc.block, 1u, 1u)))
        {
            ext->destroy_shader(metadata.handle);
            ops->_jit_ms = clock.toc();
            return R::failure(err_internal(
                luisa::format("kernel '{}' metadata mismatch after load()", desc.entry)
            ));
        }
        ops->_shaders.emplace_back(*ext, std::move(metadata));
    }
    ops->_kernel_count = static_cast<uint32_t>(ops->_shaders.size());
    ops->_dummy = device.create_buffer<float>(1u);
    ops->_dummy_u32 = device.create_buffer<uint32_t>(1u);
    ops->_jit_ms = clock.toc();
    LUISA_INFO("qwen4 nvrtc ops: {} kernels compiled for format {}, cold JIT {:.1f} ms", ops->_kernel_count, luisa::string{ qwen4_weight_format_name(ops->_format) }, ops->_jit_ms);
    return R::success(std::move(ops));
}

// ===========================================================================
// embedding / matmul
// ===========================================================================
Status Qwen4NvrtcOps::embed_replicate4(compute::CommandList& cmd, compute::BufferView<uint32_t> ids, compute::BufferView<uint32_t> table, compute::BufferView<float> scales, compute::BufferView<float> X_out, uint32_t T, uint32_t H, uint32_t C, uint32_t vocab) noexcept
{
    const uint32_t pack = pack_of(_format);
    if (auto s = check_shapes(T > 0u && H > 0u && C > 0u && vocab > 0u && ids.size() >= T && X_out.size() >= static_cast<uint64_t>(T) * C * H && table.size() >= (static_cast<uint64_t>(vocab) * H + pack - 1u) / pack, "embed_replicate4");
        !s.ok())
    {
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
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::packed_gemv(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K, compute::BufferView<float> residual) noexcept
{
    const uint32_t pack = pack_of(_format);
    const bool has_res = static_cast<bool>(residual);
    if (auto s = check_shapes(M >= 1u && M <= 8u && N > 0u && K > 0u && K % pack == 0u && x.size() >= static_cast<uint64_t>(M) * K && w.size() >= static_cast<uint64_t>(N) * K / pack && y.size() >= static_cast<uint64_t>(M) * N && (!has_res || residual.size() >= static_cast<uint64_t>(M) * N), "packed_gemv");
        !s.ok())
    {
        return s;
    }
    auto gemv_plan = qwen4_plan_packed_gemv(_format, _group, K, x.offset_bytes(), w.offset_bytes());
    if (!gemv_plan.ok())
    {
        return err_invalid(luisa::string{gemv_plan.status.message}, gemv_plan.status.detail);
    }
    const auto &gp = *gemv_plan.value;
    auto grid = plan_nvrtc_warp_launch(N);
    if (!grid.ok()) { return grid.status; }
    const auto &g = *grid.value;
    const auto residual_view = has_res ? residual : _dummy.view();
    // Legacy kernel unless the 4 KiB TGSM scale cache fits (gpr <= 256) or the
    // aligned float4/uint4 specialization is eligible (scaled format, 16-byte
    // x/w view offsets, words % 4 == 0). All three preserve the exact legacy
    // FP32 accumulation / warp-reduction order.
    const auto slot = gp.vectorized ? kGemvVec : (gp.scale_cache ? kGemvCached : kGemv);
    auto launcher = _shaders[slot].launcher();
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
        .add_uniform(gp.group_shift)
        .add_uniform(has_res ? 1u : 0u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(g.threads_x(), g.groups_y, 1u));
}

Status Qwen4NvrtcOps::packed_gemm(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K, compute::BufferView<float> residual) noexcept
{
    const uint32_t pack = pack_of(_format);
    const bool has_res = static_cast<bool>(residual);
    if (auto s = check_shapes(M >= 1u && N > 0u && K > 0u && K % pack == 0u && x.size() >= static_cast<uint64_t>(M) * K && w.size() >= static_cast<uint64_t>(N) * K / pack && y.size() >= static_cast<uint64_t>(M) * N && (!has_res || residual.size() >= static_cast<uint64_t>(M) * N), "packed_gemm");
        !s.ok())
    {
        return s;
    }
    if (_format == Qwen4WeightFormat::q8_0 && K % 32u != 0u)
    {
        return err_invalid("q8_0 gemm requires K % 32 == 0", "K");
    }
    if (_format == Qwen4WeightFormat::w4_a16 && K % _group != 0u)
    {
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
    if (use_tc)
    {
        // Block tile 32(M) x 64(N), 256 threads.
        const auto gx = ceil_div_u32(N, 64u);
        const auto gy = ceil_div_u32(M, 32u);
        return finish_dispatch(cmd, std::move(launcher), make_uint3(gx * 256u, gy, 1u));
    }
    const auto threads = static_cast<uint64_t>(M) * N;
    const auto blocks = (threads + 127u) / 128u;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::packed_gemv_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> block_out, uint32_t M, uint32_t N, uint32_t K, uint32_t C, bool write_block_out) noexcept
{
    const uint32_t pack = pack_of(_format);
    if (auto s = check_shapes(M >= 1u && M <= 8u && N > 0u && K > 0u && C > 0u && K % pack == 0u &&
                              x.size() >= static_cast<uint64_t>(M) * K &&
                              w.size() >= static_cast<uint64_t>(N) * K / pack &&
                              inj.size() >= static_cast<uint64_t>(M) * C &&
                              X_inout.size() >= static_cast<uint64_t>(M) * C * N &&
                              (!write_block_out || block_out.size() >= static_cast<uint64_t>(M) * N),
                              "packed_gemv_hc_inject");
        !s.ok())
    {
        return s;
    }
    if (_format == Qwen4WeightFormat::q8_0 && K % 32u != 0u)
    {
        return err_invalid("q8_0 gemv requires K % 32 == 0", "K");
    }
    if (_format == Qwen4WeightFormat::w4_a16 && K % _group != 0u)
    {
        return err_invalid("w4 gemv requires K % group == 0", "K");
    }
    auto shift = qwen4_gemv_group_shift_host(_format, _group);
    if (!shift.ok())
    {
        return err_invalid(luisa::string{shift.status.message}, shift.status.detail);
    }
    auto grid = plan_nvrtc_warp_launch(N);
    if (!grid.ok()) { return grid.status; }
    const auto &g = *grid.value;
    const auto block_out_view = write_block_out ? block_out : _dummy.view();
    auto launcher = _shaders[kGemvHcInject].launcher();
    launcher.add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, w, Usage::READ)
        .add_buffer_by_index(2u, scales, Usage::READ)
        .add_buffer_by_index(3u, inj, Usage::READ)
        .add_buffer_by_index(4u, X_inout, Usage::READ_WRITE)
        .add_buffer_by_index(5u, block_out_view, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(N)
        .add_uniform(K)
        .add_uniform(static_cast<uint32_t>(_format))
        .add_uniform(_group)
        .add_uniform(*shift.value)
        .add_uniform(C)
        .add_uniform(write_block_out ? 1u : 0u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(g.threads_x(), g.groups_y, 1u));
}

Status Qwen4NvrtcOps::packed_gemm_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> block_out, uint32_t M, uint32_t N, uint32_t K, uint32_t C, bool write_block_out) noexcept
{
    const uint32_t pack = pack_of(_format);
    if (auto s = check_shapes(M >= 1u && N > 0u && K > 0u && C > 0u && K % pack == 0u &&
                              x.size() >= static_cast<uint64_t>(M) * K &&
                              w.size() >= static_cast<uint64_t>(N) * K / pack &&
                              inj.size() >= static_cast<uint64_t>(M) * C &&
                              X_inout.size() >= static_cast<uint64_t>(M) * C * N &&
                              (!write_block_out || block_out.size() >= static_cast<uint64_t>(M) * N),
                              "packed_gemm_hc_inject");
        !s.ok())
    {
        return s;
    }
    if (_format == Qwen4WeightFormat::q8_0 && K % 32u != 0u)
    {
        return err_invalid("q8_0 gemm requires K % 32 == 0", "K");
    }
    if (_format == Qwen4WeightFormat::w4_a16 && K % _group != 0u)
    {
        return err_invalid("w4 gemm requires K % group == 0", "K");
    }
    // Unlike packed_gemm, there is no tensor-core variant with an epilogue:
    // every M >= 1 takes the tiled per-(m,n) kernel, whose accumulation order
    // matches gemm_tiled (already the M < 16 reference path).
    const auto block_out_view = write_block_out ? block_out : _dummy.view();
    auto launcher = _shaders[kGemmHcInjectTiled].launcher();
    launcher.add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, w, Usage::READ)
        .add_buffer_by_index(2u, scales, Usage::READ)
        .add_buffer_by_index(3u, inj, Usage::READ)
        .add_buffer_by_index(4u, X_inout, Usage::READ_WRITE)
        .add_buffer_by_index(5u, block_out_view, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(N)
        .add_uniform(K)
        .add_uniform(static_cast<uint32_t>(_format))
        .add_uniform(_group)
        .add_uniform(C)
        .add_uniform(write_block_out ? 1u : 0u);
    const auto threads = static_cast<uint64_t>(M) * N;
    const auto blocks = (threads + 127u) / 128u;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

// ===========================================================================
// hyper-connections
// ===========================================================================
Status Qwen4NvrtcOps::hc_branch_rmsnorm(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w, compute::BufferView<float> norm_out, uint32_t T, uint32_t C, uint32_t H, float eps, Qwen4NormConvention conv) noexcept
{
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u && X.size() >= static_cast<uint64_t>(T) * C * H && w.size() >= static_cast<uint64_t>(C) * H && norm_out.size() >= static_cast<uint64_t>(T) * C * H, "hc_branch_rmsnorm");
        !s.ok())
    {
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

Status Qwen4NvrtcOps::hc_silu_scale(compute::CommandList& cmd, compute::BufferView<float> down_out, compute::BufferView<float> r_out, uint32_t T, uint32_t B, uint32_t C) noexcept
{
    if (auto s = check_shapes(T > 0u && B > 0u && C > 0u && down_out.size() >= static_cast<uint64_t>(T) * B && r_out.size() >= static_cast<uint64_t>(T) * B, "hc_silu_scale");
        !s.ok())
    {
        return s;
    }
    auto launcher = _shaders[kHcSilu].launcher();
    launcher.add_buffer_by_index(0u, down_out, Usage::READ)
        .add_buffer_by_index(1u, r_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(B)
        .add_uniform(1.0f / static_cast<float>(C));
    const auto threads = static_cast<uint64_t>(T) * B;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::hc_gate_mix_avg(compute::CommandList& cmd, compute::BufferView<float> norm_X, compute::BufferView<float> up_out, compute::BufferView<float> block_in, uint32_t T, uint32_t C, uint32_t H) noexcept
{
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u && norm_X.size() >= static_cast<uint64_t>(T) * C * H && up_out.size() >= static_cast<uint64_t>(T) * C * H && block_in.size() >= static_cast<uint64_t>(T) * H, "hc_gate_mix_avg");
        !s.ok())
    {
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
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::hc_scale_sigmoid2(compute::CommandList& cmd, compute::BufferView<float> inject_out, compute::BufferView<float> inj_out, uint32_t T, uint32_t C) noexcept
{
    if (auto s = check_shapes(T > 0u && C > 0u && inject_out.size() >= static_cast<uint64_t>(T) * C && inj_out.size() >= static_cast<uint64_t>(T) * C, "hc_scale_sigmoid2");
        !s.ok())
    {
        return s;
    }
    auto launcher = _shaders[kHcSig2].launcher();
    launcher.add_buffer_by_index(0u, inject_out, Usage::READ)
        .add_buffer_by_index(1u, inj_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(C)
        .add_uniform(1.0f / static_cast<float>(C));
    const auto threads = static_cast<uint64_t>(T) * C;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::hc_post_inject(compute::CommandList& cmd, compute::BufferView<float> X_inout, compute::BufferView<float> y, compute::BufferView<float> inj, uint32_t T, uint32_t C, uint32_t H) noexcept
{
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u && X_inout.size() >= static_cast<uint64_t>(T) * C * H && y.size() >= static_cast<uint64_t>(T) * H && inj.size() >= static_cast<uint64_t>(T) * C, "hc_post_inject");
        !s.ok())
    {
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
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

// PR-5A fused pre-mix operators.
Status Qwen4NvrtcOps::hc_down_silu(compute::CommandList& cmd, compute::BufferView<float> norm_X, compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down, compute::BufferView<float> r_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B) noexcept
{
    const uint32_t pack = pack_of(_format);
    const uint64_t sw = static_cast<uint64_t>(C) * H;
    const uint64_t gpr = (sw + _group - 1u) / _group;
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u && B > 0u && sw > 0u && sw % pack == 0u &&
                              norm_X.size() >= static_cast<uint64_t>(T) * sw &&
                              w_down.size() >= static_cast<uint64_t>(B) * sw / pack &&
                              r_out.size() >= static_cast<uint64_t>(T) * B &&
                              (_format == Qwen4WeightFormat::bf16 || scales_down.size() >= static_cast<uint64_t>(B) * gpr),
                              "hc_down_silu");
        !s.ok())
    {
        return s;
    }
    if (_format == Qwen4WeightFormat::q8_0 && sw % 32u != 0u)
    {
        return err_invalid("q8_0 hc_down_silu requires C*H % 32 == 0", "K");
    }
    if (_format == Qwen4WeightFormat::w4_a16 && sw % _group != 0u)
    {
        return err_invalid("w4 hc_down_silu requires C*H % group == 0", "K");
    }
    const auto scales_view = _format == Qwen4WeightFormat::bf16 ? _dummy.view() : scales_down;
    auto launcher = _shaders[kHcDownSilu].launcher();
    launcher.add_buffer_by_index(0u, norm_X, Usage::READ)
        .add_buffer_by_index(1u, w_down, Usage::READ)
        .add_buffer_by_index(2u, scales_view, Usage::READ)
        .add_buffer_by_index(3u, r_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(C)
        .add_uniform(H)
        .add_uniform(B)
        .add_uniform(static_cast<uint32_t>(_format))
        .add_uniform(_group);
    const auto blocks = ceil_div_u32(static_cast<uint32_t>(static_cast<uint64_t>(T) * B), 4u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(blocks * 128u, 1u, 1u));
}

Status Qwen4NvrtcOps::hc_up_mix_inject(compute::CommandList& cmd, compute::BufferView<float> r, compute::BufferView<float> norm_X, compute::BufferView<uint32_t> w_up, compute::BufferView<float> scales_up, compute::BufferView<uint32_t> w_inject, compute::BufferView<float> scales_inject, compute::BufferView<float> block_in, compute::BufferView<float> inj_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B) noexcept
{
    const uint32_t pack = pack_of(_format);
    const uint64_t sw = static_cast<uint64_t>(C) * H;
    const uint64_t gpr_sw = (sw + _group - 1u) / _group;
    const uint64_t gpr_b = (B + _group - 1u) / _group;
    const bool has_inject = static_cast<bool>(w_inject);
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u && B > 0u && sw > 0u &&
                              B % pack == 0u && sw % pack == 0u &&
                              r.size() >= static_cast<uint64_t>(T) * B &&
                              norm_X.size() >= static_cast<uint64_t>(T) * sw &&
                              w_up.size() >= sw * B / pack &&
                              block_in.size() >= static_cast<uint64_t>(T) * H &&
                              (_format == Qwen4WeightFormat::bf16 ||
                               (scales_up.size() >= sw * gpr_b &&
                                (!has_inject || scales_inject.size() >= C * gpr_sw))) &&
                              (!has_inject ||
                               (w_inject.size() >= C * sw / pack &&
                                inj_out.size() >= static_cast<uint64_t>(T) * C)),
                              "hc_up_mix_inject");
        !s.ok())
    {
        return s;
    }
    if (_format == Qwen4WeightFormat::q8_0 && (B % 32u != 0u || sw % 32u != 0u))
    {
        return err_invalid("q8_0 hc_up_mix_inject requires B % 32 == 0 and C*H % 32 == 0", "K");
    }
    if (_format == Qwen4WeightFormat::w4_a16 && (B % _group != 0u || sw % _group != 0u))
    {
        return err_invalid("w4 hc_up_mix_inject requires B % group == 0 and C*H % group == 0", "K");
    }
    const auto w_inj_view = has_inject ? w_inject : _dummy.view().as<uint32_t>();
    const auto scales_up_view = _format == Qwen4WeightFormat::bf16 ? _dummy.view() : scales_up;
    const auto scales_inj_view = (_format == Qwen4WeightFormat::bf16 || !has_inject) ? _dummy.view() : scales_inject;
    const auto inj_out_view = has_inject ? inj_out : _dummy.view();
    auto launcher = _shaders[kHcUpMixInject].launcher();
    launcher.add_buffer_by_index(0u, r, Usage::READ)
        .add_buffer_by_index(1u, norm_X, Usage::READ)
        .add_buffer_by_index(2u, w_up, Usage::READ)
        .add_buffer_by_index(3u, scales_up_view, Usage::READ)
        .add_buffer_by_index(4u, w_inj_view, Usage::READ)
        .add_buffer_by_index(5u, scales_inj_view, Usage::READ)
        .add_buffer_by_index(6u, block_in, Usage::READ_WRITE)
        .add_buffer_by_index(7u, inj_out_view, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(C)
        .add_uniform(H)
        .add_uniform(B)
        .add_uniform(static_cast<uint32_t>(_format))
        .add_uniform(_group)
        .add_uniform(has_inject ? 1u : 0u);
    const uint64_t warps = static_cast<uint64_t>(T) * H +
                           (has_inject ? static_cast<uint64_t>(T) * C : 0ull);
    const auto blocks = static_cast<uint32_t>((warps + 3u) / 4u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(blocks * 128u, 1u, 1u));
}

Status Qwen4NvrtcOps::hc_norm_down_silu(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w_norm, compute::BufferView<float> norm_X_out, compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down, compute::BufferView<float> r_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B, float eps, Qwen4NormConvention conv) noexcept
{
    const uint32_t pack = pack_of(_format);
    const uint64_t sw = static_cast<uint64_t>(C) * H;
    const uint64_t gpr = (sw + _group - 1u) / _group;
    if (auto s = check_shapes(T > 0u && C > 0u && C <= 4u && H > 0u && B > 0u && sw > 0u &&
                              H % pack == 0u && sw % pack == 0u &&
                              X.size() >= static_cast<uint64_t>(T) * sw &&
                              w_norm.size() >= sw &&
                              norm_X_out.size() >= static_cast<uint64_t>(T) * sw &&
                              w_down.size() >= static_cast<uint64_t>(B) * sw / pack &&
                              r_out.size() >= static_cast<uint64_t>(T) * B &&
                              (_format == Qwen4WeightFormat::bf16 || scales_down.size() >= static_cast<uint64_t>(B) * gpr),
                              "hc_norm_down_silu");
        !s.ok())
    {
        return s;
    }
    if (_format == Qwen4WeightFormat::q8_0 && sw % 32u != 0u)
    {
        return err_invalid("q8_0 hc_norm_down_silu requires C*H % 32 == 0", "K");
    }
    if (_format == Qwen4WeightFormat::w4_a16 && sw % _group != 0u)
    {
        return err_invalid("w4 hc_norm_down_silu requires C*H % group == 0", "K");
    }
    const auto scales_view = _format == Qwen4WeightFormat::bf16 ? _dummy.view() : scales_down;
    auto launcher = _shaders[kHcNormDownSilu].launcher();
    launcher.add_buffer_by_index(0u, X, Usage::READ)
        .add_buffer_by_index(1u, w_norm, Usage::READ)
        .add_buffer_by_index(2u, norm_X_out, Usage::READ_WRITE)
        .add_buffer_by_index(3u, w_down, Usage::READ)
        .add_buffer_by_index(4u, scales_view, Usage::READ)
        .add_buffer_by_index(5u, r_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(C)
        .add_uniform(H)
        .add_uniform(B)
        .add_uniform(static_cast<uint32_t>(_format))
        .add_uniform(_group)
        .add_uniform(eps)
        .add_uniform(conv == Qwen4NormConvention::one_plus_w ? 1u : 0u);
    const uint64_t b_tiles = (static_cast<uint64_t>(B) + 3u) / 4u;
    const uint64_t ctas = static_cast<uint64_t>(T) * (b_tiles + 1u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(ctas * 128u), 1u, 1u));
}

// ===========================================================================
// MTP FC input prep (Plan 04)
// ===========================================================================
Status Qwen4NvrtcOps::mtp_fc_combine(compute::CommandList& cmd, compute::BufferView<float> h_proj, compute::BufferView<float> e_proj, compute::BufferView<float> out, uint32_t T, uint32_t C, uint32_t H) noexcept
{
    const uint64_t sw = static_cast<uint64_t>(C) * H;
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u && h_proj.size() >= static_cast<uint64_t>(T) * sw && e_proj.size() >= static_cast<uint64_t>(T) * H && out.size() >= static_cast<uint64_t>(T) * sw, "mtp_fc_combine");
        !s.ok())
    {
        return s;
    }
    auto launcher = _shaders[kMtpFcCombine].launcher();
    launcher.add_buffer_by_index(0u, h_proj, Usage::READ)
        .add_buffer_by_index(1u, e_proj, Usage::READ)
        .add_buffer_by_index(2u, out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(C)
        .add_uniform(H);
    const auto threads = static_cast<uint64_t>(T) * sw;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::mtp_hidden_rmsnorm_flat(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w, compute::BufferView<float> norm_out, uint32_t T, uint32_t width, float eps, Qwen4NormConvention conv) noexcept
{
    if (auto s = check_shapes(T > 0u && width > 0u && X.size() >= static_cast<uint64_t>(T) * width && w.size() >= width && norm_out.size() >= static_cast<uint64_t>(T) * width, "mtp_hidden_rmsnorm_flat");
        !s.ok())
    {
        return s;
    }
    auto launcher = _shaders[kMtpFlatNorm].launcher();
    launcher.add_buffer_by_index(0u, X, Usage::READ)
        .add_buffer_by_index(1u, w, Usage::READ)
        .add_buffer_by_index(2u, norm_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(width)
        .add_uniform(eps)
        .add_uniform(conv == Qwen4NormConvention::one_plus_w ? 1u : 0u);
    // One warp per row, 4 warps per 128-thread block.
    const auto blocks = ceil_div_u32(T, 4u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(blocks * 128u, 1u, 1u));
}

// ===========================================================================
// PLE
// ===========================================================================
Status Qwen4NvrtcOps::ple_kv_norm_gate(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> K, compute::BufferView<float> V, compute::BufferView<float> w_k, compute::BufferView<float> w_q, compute::BufferView<float> gv, uint32_t T, uint32_t C, uint32_t H, float eps, Qwen4NormConvention conv) noexcept
{
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u && X.size() >= static_cast<uint64_t>(T) * C * H && K.size() >= static_cast<uint64_t>(T) * C * H && V.size() >= static_cast<uint64_t>(T) * H && gv.size() >= static_cast<uint64_t>(T) * C * H, "ple_kv_norm_gate");
        !s.ok())
    {
        return s;
    }
    // Per-stream gammas ([C*H], the real checkpoint) or one shared [H] gamma
    // (legacy canonical manifest): the same derivation as the DSL backend.
    const auto stride_r = qwen4_ple_gamma_stride(C, H, w_k.size(), w_q.size());
    if (!stride_r.ok()) { return stride_r.status; }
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
        .add_uniform(conv == Qwen4NormConvention::one_plus_w ? 1u : 0u)
        .add_uniform(*stride_r.value);
    const auto blocks = ceil_div_u32(T * C, 4u);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(blocks * 128u, 1u, 1u));
}

Status Qwen4NvrtcOps::ple_dilated_conv4_silu_add(
    compute::CommandList &cmd, compute::BufferView<float> gv, compute::BufferView<float> norm_conv_w,
    compute::BufferView<float> conv_w, compute::BufferView<float> history_in,
    compute::BufferView<float> X_inout, compute::BufferView<float> history_out, uint32_t T,
    uint32_t C, uint32_t H, uint32_t kernel, uint32_t dilation, float eps,
    Qwen4NormConvention conv
) noexcept
{
    const uint64_t sw = static_cast<uint64_t>(C) * H;
    const uint64_t hist = static_cast<uint64_t>(kernel - 1u) * dilation;
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u && kernel >= 2u && kernel <= 4u && dilation >= 1u && gv.size() >= static_cast<uint64_t>(T) * sw && norm_conv_w.size() >= sw && conv_w.size() >= sw * kernel && history_in.size() >= hist * sw && X_inout.size() >= static_cast<uint64_t>(T) * sw && history_out.size() >= hist * sw, "ple_dilated_conv4_silu_add");
        !s.ok())
    {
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
Status Qwen4NvrtcOps::gdn_conv4_silu_l2norm(compute::CommandList& cmd, compute::BufferView<float> qkv_in, compute::BufferView<float> conv_w, compute::BufferView<float> history_in, compute::BufferView<float> q_out, compute::BufferView<float> k_out, compute::BufferView<float> v_out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim, uint32_t kernel, float eps) noexcept
{
    const uint64_t q_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t qkv = 2u * q_dim + static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(T > 0u && qk_heads > 0u && v_heads > 0u && head_dim > 0u && head_dim % 32u == 0u && head_dim <= 128u && kernel >= 2u && kernel <= 8u && qkv_in.size() >= static_cast<uint64_t>(T) * qkv && conv_w.size() >= qkv * kernel && history_in.size() >= (kernel - 1u) * qkv && q_out.size() >= static_cast<uint64_t>(T) * q_dim && k_out.size() >= static_cast<uint64_t>(T) * q_dim && v_out.size() >= static_cast<uint64_t>(T) * v_heads * head_dim, "gdn_conv4_silu_l2norm");
        !s.ok())
    {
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
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::gdn_conv_ring_update(compute::CommandList& cmd, compute::BufferView<float> qkv_in, compute::BufferView<float> history_in, compute::BufferView<float> history_out, uint32_t T, uint32_t qkv_dim, uint32_t kernel) noexcept
{
    if (auto s = check_shapes(T > 0u && qkv_dim > 0u && kernel >= 2u && qkv_in.size() >= static_cast<uint64_t>(T) * qkv_dim && history_in.size() >= (kernel - 1u) * qkv_dim && history_out.size() >= (kernel - 1u) * qkv_dim, "gdn_conv_ring_update");
        !s.ok())
    {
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

Status Qwen4NvrtcOps::gdn_gates(compute::CommandList& cmd, compute::BufferView<float> a, compute::BufferView<float> b, compute::BufferView<float> a_log, compute::BufferView<float> dt_bias, compute::BufferView<float> beta_out, compute::BufferView<float> g_out, uint32_t T, uint32_t v_heads) noexcept
{
    if (auto s = check_shapes(T > 0u && v_heads > 0u && a.size() >= static_cast<uint64_t>(T) * v_heads && b.size() >= static_cast<uint64_t>(T) * v_heads && a_log.size() >= v_heads && dt_bias.size() >= v_heads && beta_out.size() >= static_cast<uint64_t>(T) * v_heads && g_out.size() >= static_cast<uint64_t>(T) * v_heads, "gdn_gates");
        !s.ok())
    {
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
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::gdn_conv_ring_gates_fused(compute::CommandList& cmd, compute::BufferView<float> qkv_in, compute::BufferView<float> conv_w, compute::BufferView<float> a, compute::BufferView<float> b, compute::BufferView<float> a_log, compute::BufferView<float> dt_bias, compute::BufferView<float> history_in, compute::BufferView<float> history_out, compute::BufferView<float> q_out, compute::BufferView<float> k_out, compute::BufferView<float> v_out, compute::BufferView<float> beta_out, compute::BufferView<float> g_out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim, uint32_t kernel, float eps, bool in_place_history) noexcept
{
    const uint64_t q_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t qkv = 2u * q_dim + static_cast<uint64_t>(v_heads) * head_dim;
    const uint64_t hist = kernel - 1u;
    if (auto s = check_shapes(T > 0u && qk_heads > 0u && v_heads > 0u && head_dim > 0u &&
                              (head_dim % 32u) == 0u && head_dim <= 128u && kernel > 0u && kernel <= 8u &&
                              qkv_in.size() >= static_cast<uint64_t>(T) * qkv &&
                              conv_w.size() >= qkv * kernel &&
                              a.size() >= static_cast<uint64_t>(T) * v_heads &&
                              b.size() >= static_cast<uint64_t>(T) * v_heads &&
                              a_log.size() >= v_heads && dt_bias.size() >= v_heads &&
                              history_in.size() >= hist * qkv && history_out.size() >= hist * qkv &&
                              q_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                              k_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                              v_out.size() >= static_cast<uint64_t>(T) * v_heads * head_dim &&
                              beta_out.size() >= static_cast<uint64_t>(T) * v_heads &&
                              g_out.size() >= static_cast<uint64_t>(T) * v_heads, "gdn_conv_ring_gates_fused");
        !s.ok())
    {
        return s;
    }
    if (in_place_history && T != 1u)
    {
        return err_invalid("gdn_conv_ring_gates_fused in-place history requires T == 1", "in_place_history");
    }
    auto launcher = _shaders[kGdnConvRingGatesFused].launcher();
    launcher.add_buffer_by_index(0u, qkv_in, Usage::READ)
        .add_buffer_by_index(1u, conv_w, Usage::READ)
        .add_buffer_by_index(2u, a, Usage::READ)
        .add_buffer_by_index(3u, b, Usage::READ)
        .add_buffer_by_index(4u, a_log, Usage::READ)
        .add_buffer_by_index(5u, dt_bias, Usage::READ)
        .add_buffer_by_index(6u, history_in, Usage::READ)
        .add_buffer_by_index(7u, history_out, Usage::READ_WRITE)
        .add_buffer_by_index(8u, q_out, Usage::READ_WRITE)
        .add_buffer_by_index(9u, k_out, Usage::READ_WRITE)
        .add_buffer_by_index(10u, v_out, Usage::READ_WRITE)
        .add_buffer_by_index(11u, beta_out, Usage::READ_WRITE)
        .add_buffer_by_index(12u, g_out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(qk_heads)
        .add_uniform(v_heads)
        .add_uniform(head_dim)
        .add_uniform(kernel)
        .add_uniform(eps)
        .add_uniform(in_place_history ? 1u : 0u);
    const auto items = static_cast<uint64_t>(T) * (qk_heads + 2u * v_heads);
    const auto blocks = (items + 3u) / 4u;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::gdn_recurrent(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g, compute::BufferView<float> state, compute::BufferView<float> out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim) noexcept
{
    const uint64_t qk_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(qk_heads > 0u && v_heads > 0u && v_heads % qk_heads == 0u && head_dim > 0u && head_dim % 32u == 0u && head_dim <= 128u && (T == 0u || (q.size() >= static_cast<uint64_t>(T) * qk_dim && k.size() >= static_cast<uint64_t>(T) * qk_dim && v.size() >= static_cast<uint64_t>(T) * v_dim && beta.size() >= static_cast<uint64_t>(T) * v_heads && g.size() >= static_cast<uint64_t>(T) * v_heads && out.size() >= static_cast<uint64_t>(T) * v_dim)) && state.size() >= static_cast<uint64_t>(v_heads) * head_dim * head_dim, "gdn_recurrent");
        !s.ok())
    {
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

Status Qwen4NvrtcOps::gdn_chunk64_wy_ut(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g, compute::BufferView<float> state, compute::BufferView<float> w_scratch, compute::BufferView<float> v_new_scratch, compute::BufferView<float> out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim) noexcept
{
    const uint64_t qk_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(qk_heads > 0u && v_heads > 0u && v_heads % qk_heads == 0u && head_dim > 0u && head_dim <= 128u && T > 0u && q.size() >= static_cast<uint64_t>(T) * qk_dim && k.size() >= static_cast<uint64_t>(T) * qk_dim && v.size() >= static_cast<uint64_t>(T) * v_dim && beta.size() >= static_cast<uint64_t>(T) * v_heads && g.size() >= static_cast<uint64_t>(T) * v_heads && out.size() >= static_cast<uint64_t>(T) * v_dim && w_scratch.size() >= static_cast<uint64_t>(T) * v_dim && v_new_scratch.size() >= static_cast<uint64_t>(T) * v_dim && state.size() >= static_cast<uint64_t>(v_heads) * head_dim * head_dim, "gdn_chunk64_wy_ut");
        !s.ok())
    {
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

Status Qwen4NvrtcOps::gdn_sigmoid_gated_rmsnorm(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<float> z, compute::BufferView<float> w, compute::BufferView<float> out, uint32_t T, uint32_t v_heads, uint32_t head_dim, float eps) noexcept
{
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(T > 0u && v_heads > 0u && head_dim > 0u && x.size() >= static_cast<uint64_t>(T) * v_dim && z.size() >= static_cast<uint64_t>(T) * v_dim && w.size() >= head_dim && out.size() >= static_cast<uint64_t>(T) * v_dim, "gdn_sigmoid_gated_rmsnorm");
        !s.ok())
    {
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
Status Qwen4NvrtcOps::qsa_prepare_qkv_idx(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> k_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, uint32_t T, uint32_t pos0, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept
{
    const uint64_t q_dim = static_cast<uint64_t>(q_heads) * head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(kv_heads) * head_dim;
    const uint64_t idx_dim = static_cast<uint64_t>(idx_q_heads + 1u) * idx_head_dim;
    if (auto s = check_shapes(T > 0u && q_heads > 0u && kv_heads > 0u && head_dim > 0u && idx_q_heads > 0u && idx_head_dim > 0u && rope_dims > 0u && rope_dims % 2u == 0u && rope_dims <= head_dim && rope_dims <= idx_head_dim && q_gate.size() >= static_cast<uint64_t>(T) * 2u * q_dim && k_in.size() >= static_cast<uint64_t>(T) * kv_dim && idx_qk.size() >= static_cast<uint64_t>(T) * idx_dim && q_norm_w.size() >= head_dim && k_norm_w.size() >= head_dim && idx_q_norm_w.size() >= idx_head_dim && q_out.size() >= static_cast<uint64_t>(T) * q_dim && gate_out.size() >= static_cast<uint64_t>(T) * q_dim && k_out.size() >= static_cast<uint64_t>(T) * kv_dim && idx_q_out.size() >= static_cast<uint64_t>(T) * idx_q_heads * idx_head_dim && idx_raw_k_out.size() >= static_cast<uint64_t>(T) * idx_head_dim, "qsa_prepare_qkv_idx");
        !s.ok())
    {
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
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::qsa_kv_append(compute::CommandList& cmd, compute::BufferView<float> k_in, compute::BufferView<float> v_in, Qwen4QsaCache& cache, uint32_t qsa_layer, uint32_t pos0, uint32_t T) noexcept
{
    const auto &g = cache.geometry();
    const uint64_t kv_dim = static_cast<uint64_t>(g.qsa_kv_heads) * g.qsa_head_dim;
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() && pos0 + T <= cache.max_context() && k_in.size() >= static_cast<uint64_t>(T) * kv_dim && v_in.size() >= static_cast<uint64_t>(T) * kv_dim, "qsa_kv_append");
        !s.ok())
    {
        return s;
    }
    if (cache.kv_dtype() == luisa::qwen::QwenKvDType::fp8_e4m3)
    {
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
        return finish_dispatch(cmd, std::move(launcher), make_uint3(touched * g.qsa_kv_heads * 128u, 1u, 1u));
    }
    const uint32_t dtype_id = qwen4_kv_dtype_id(cache.kv_dtype());
    const uint32_t epw = dtype_id == 0u ? 1u : 2u;
    if (g.qsa_head_dim % epw != 0u)
    {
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
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::qsa_idx_compress_groups(compute::CommandList& cmd, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, uint32_t T, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept
{
    const uint32_t block_size = cache.block_size();
    const uint32_t idx_dim = cache.idx_head_dim();
    const uint32_t tail_len = cache.tail_len();
    const uint32_t group_start = cache.group_start_pos();
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() && idx_dim <= 256u && idx_raw_k.size() >= static_cast<uint64_t>(T) * idx_dim && idx_k_norm_w.size() >= idx_dim && rope_dims > 0u && rope_dims % 2u == 0u && rope_dims <= idx_dim, "qsa_idx_compress_groups");
        !s.ok())
    {
        return s;
    }
    const uint32_t num_groups = (tail_len + T) / block_size;
    if (group_start / block_size + num_groups > cache.max_blocks())
    {
        return err_invalid("qsa_idx_compress_groups exceeds max_blocks", "compressed_k");
    }
    if (num_groups > 0u)
    {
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
            !s.ok())
        {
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

Status Qwen4NvrtcOps::qsa_idx_score_and_topk(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> compressed_k, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, uint32_t T, uint32_t pos0, uint32_t num_blocks, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t row_stride) noexcept
{
    const uint64_t max_selected = static_cast<uint64_t>(top_k_blocks) * block_size + block_size;
    const uint32_t blocks_per_query =
        T > 0u ? static_cast<uint32_t>((static_cast<uint64_t>(pos0) + T - 1u) / block_size + 1u) : 0u;
    if (auto s = check_shapes(T > 0u && block_size > 0u && top_k_blocks > 0u && top_k_blocks <= 512u && idx_q_heads > 0u && idx_q_heads <= 4u && idx_head_dim > 0u && idx_q.size() >= static_cast<uint64_t>(T) * idx_q_heads * idx_head_dim && compressed_k.size() >= static_cast<uint64_t>(num_blocks) * idx_head_dim && scores_scratch.size() >= static_cast<uint64_t>(T) * blocks_per_query && row_stride == max_selected + 1u && selected_indices.size() >= static_cast<uint64_t>(T) * row_stride, "qsa_idx_score_and_topk");
        !s.ok())
    {
        return s;
    }
    if (static_cast<uint64_t>(pos0) + T >
        static_cast<uint64_t>(num_blocks) * block_size + block_size)
    {
        return err_invalid("qsa_idx_score_and_topk positions exceed the compressed cache", "num_blocks");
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
        if (auto s = finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
            !s.ok())
        {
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
            !s.ok())
        {
            return s;
        }
    }
    return Status::success();
}

Status Qwen4NvrtcOps::qsa_sparse_attn(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> gate, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<int> selected_indices, compute::BufferView<float> out, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected, uint32_t row_stride) noexcept
{
    const uint64_t q_dim = static_cast<uint64_t>(q_heads) * head_dim;
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() && q_heads > 0u && kv_heads > 0u && q_heads % kv_heads == 0u && head_dim > 0u && head_dim % 32u == 0u && head_dim <= 256u && row_stride == static_cast<uint64_t>(max_selected) + 1u && q.size() >= static_cast<uint64_t>(T) * q_dim && gate.size() >= static_cast<uint64_t>(T) * q_dim && out.size() >= static_cast<uint64_t>(T) * q_dim && selected_indices.size() >= static_cast<uint64_t>(T) * row_stride, "qsa_sparse_attn");
        !s.ok())
    {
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
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::qsa_prepare_append(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> v_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, Qwen4QsaCache& cache, uint32_t qsa_layer, uint32_t pos0, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept
{
    const uint64_t q_dim = static_cast<uint64_t>(q_heads) * head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(kv_heads) * head_dim;
    const uint64_t idx_dim = static_cast<uint64_t>(idx_q_heads + 1u) * idx_head_dim;
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() && pos0 + T <= cache.max_context() &&
                              q_heads > 0u && kv_heads > 0u && head_dim > 0u && head_dim % 32u == 0u && head_dim <= 256u &&
                              idx_q_heads > 0u && idx_head_dim > 0u && rope_dims > 0u && rope_dims % 2u == 0u &&
                              rope_dims <= head_dim && rope_dims <= idx_head_dim &&
                              q_gate.size() >= static_cast<uint64_t>(T) * 2u * q_dim &&
                              k_in.size() >= static_cast<uint64_t>(T) * kv_dim &&
                              v_in.size() >= static_cast<uint64_t>(T) * kv_dim &&
                              idx_qk.size() >= static_cast<uint64_t>(T) * idx_dim &&
                              q_norm_w.size() >= head_dim && k_norm_w.size() >= head_dim &&
                              idx_q_norm_w.size() >= idx_head_dim &&
                              q_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                              gate_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                              idx_q_out.size() >= static_cast<uint64_t>(T) * idx_q_heads * idx_head_dim &&
                              idx_raw_k_out.size() >= static_cast<uint64_t>(T) * idx_head_dim,
                              "qsa_prepare_append");
        !s.ok())
    {
        return s;
    }
    if (cache.kv_dtype() == luisa::qwen::QwenKvDType::fp8_e4m3)
    {
        const uint32_t touched = (pos0 % 64u + T + 63u) / 64u;
        const uint64_t pslots = q_heads + idx_q_heads + 1u;
        const uint64_t prep_warps = static_cast<uint64_t>(T) * pslots;
        const uint64_t prep_ctas = (prep_warps + 3u) / 4u;
        const uint64_t ctas = static_cast<uint64_t>(touched) * kv_heads + prep_ctas;
        auto launcher = _shaders[kQsaPrepareAppendFp8].launcher();
        launcher.add_buffer_by_index(0u, q_gate, Usage::READ)
            .add_buffer_by_index(1u, k_in, Usage::READ)
            .add_buffer_by_index(2u, v_in, Usage::READ)
            .add_buffer_by_index(3u, idx_qk, Usage::READ)
            .add_buffer_by_index(4u, q_norm_w, Usage::READ)
            .add_buffer_by_index(5u, k_norm_w, Usage::READ)
            .add_buffer_by_index(6u, idx_q_norm_w, Usage::READ)
            .add_buffer_by_index(7u, q_out, Usage::READ_WRITE)
            .add_buffer_by_index(8u, gate_out, Usage::READ_WRITE)
            .add_buffer_by_index(9u, idx_q_out, Usage::READ_WRITE)
            .add_buffer_by_index(10u, idx_raw_k_out, Usage::READ_WRITE)
            .add_buffer_by_index(11u, cache.k_view(qsa_layer), Usage::READ_WRITE)
            .add_buffer_by_index(12u, cache.v_view(qsa_layer), Usage::READ_WRITE)
            .add_buffer_by_index(13u, cache.k_scale_view(qsa_layer), Usage::READ_WRITE)
            .add_buffer_by_index(14u, cache.v_scale_view(qsa_layer), Usage::READ_WRITE)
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
            .add_uniform(conv == Qwen4NormConvention::one_plus_w ? 1u : 0u)
            .add_uniform(cache.max_context());
        return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(ctas * 128u), 1u, 1u));
    }
    const uint32_t dtype_id = qwen4_kv_dtype_id(cache.kv_dtype());
    if (dtype_id == 1u && (head_dim % 2u) != 0u)
    {
        return err_invalid("qsa_prepare_append bf16 cache requires head_dim % 2 == 0", "head_dim");
    }
    auto launcher = _shaders[kQsaPrepareAppend].launcher();
    launcher.add_buffer_by_index(0u, q_gate, Usage::READ)
        .add_buffer_by_index(1u, k_in, Usage::READ)
        .add_buffer_by_index(2u, v_in, Usage::READ)
        .add_buffer_by_index(3u, idx_qk, Usage::READ)
        .add_buffer_by_index(4u, q_norm_w, Usage::READ)
        .add_buffer_by_index(5u, k_norm_w, Usage::READ)
        .add_buffer_by_index(6u, idx_q_norm_w, Usage::READ)
        .add_buffer_by_index(7u, q_out, Usage::READ_WRITE)
        .add_buffer_by_index(8u, gate_out, Usage::READ_WRITE)
        .add_buffer_by_index(9u, idx_q_out, Usage::READ_WRITE)
        .add_buffer_by_index(10u, idx_raw_k_out, Usage::READ_WRITE)
        .add_buffer_by_index(11u, cache.k_view(qsa_layer), Usage::READ_WRITE)
        .add_buffer_by_index(12u, cache.v_view(qsa_layer), Usage::READ_WRITE)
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
        .add_uniform(conv == Qwen4NormConvention::one_plus_w ? 1u : 0u)
        .add_uniform(cache.max_context())
        .add_uniform(dtype_id);
    const uint64_t warps = static_cast<uint64_t>(T) * (q_heads + kv_heads + idx_q_heads + 1u);
    const uint64_t blocks = (warps + 3u) / 4u;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::qsa_idx_ingest_select(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, uint32_t T, uint32_t pos0, uint32_t num_blocks, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv, uint32_t row_stride) noexcept
{
    const uint32_t idx_dim = cache.idx_head_dim();
    const uint32_t tail_len = cache.tail_len();
    const uint32_t group_start = cache.group_start_pos();
    const uint64_t max_selected = static_cast<uint64_t>(top_k_blocks) * block_size + block_size;
    const uint32_t blocks_per_query =
        T > 0u ? static_cast<uint32_t>((static_cast<uint64_t>(pos0) + T - 1u) / block_size + 1u) : 0u;
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() && idx_dim > 0u && idx_dim <= 256u &&
                              block_size > 0u && top_k_blocks > 0u && top_k_blocks <= 512u &&
                              idx_q_heads > 0u && idx_q_heads <= 4u && idx_head_dim > 0u &&
                              idx_raw_k.size() >= static_cast<uint64_t>(T) * idx_dim &&
                              idx_k_norm_w.size() >= idx_dim && rope_dims > 0u && rope_dims % 2u == 0u &&
                              rope_dims <= idx_dim &&
                              idx_q.size() >= static_cast<uint64_t>(T) * idx_q_heads * idx_head_dim &&
                              cache.compressed_k_view(qsa_layer).size() >= static_cast<uint64_t>(num_blocks) * idx_dim &&
                              scores_scratch.size() >= static_cast<uint64_t>(T) * blocks_per_query &&
                              row_stride == max_selected + 1u &&
                              selected_indices.size() >= static_cast<uint64_t>(T) * row_stride,
                              "qsa_idx_ingest_select");
        !s.ok())
    {
        return s;
    }
    const uint32_t num_groups = (tail_len + T) / block_size;
    if (group_start / block_size + num_groups > cache.max_blocks())
    {
        return err_invalid("qsa_idx_ingest_select exceeds max_blocks", "compressed_k");
    }
    if (static_cast<uint64_t>(pos0) + T > static_cast<uint64_t>(num_blocks) * block_size + block_size)
    {
        return err_invalid("qsa_idx_ingest_select positions exceed the compressed cache", "num_blocks");
    }
    if (num_groups > 0u)
    {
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
            !s.ok())
        {
            return s;
        }
    }
    {
        const auto tail_view = idx_raw_k.size() >= static_cast<uint64_t>(T) * idx_dim
                                   ? idx_raw_k.subview(0, static_cast<size_t>(T) * idx_dim)
                                   : idx_raw_k;
        auto launcher = _shaders[kQsaScoreTail].launcher();
        launcher.add_buffer_by_index(0u, idx_q, Usage::READ)
            .add_buffer_by_index(1u, cache.compressed_k_view(qsa_layer), Usage::READ)
            .add_buffer_by_index(2u, scores_scratch, Usage::READ_WRITE)
            .add_buffer_by_index(3u, tail_view, Usage::READ)
            .add_buffer_by_index(4u, cache.raw_k_tail_view(qsa_layer), Usage::READ_WRITE)
            .add_uniform(T)
            .add_uniform(pos0)
            .add_uniform(block_size)
            .add_uniform(idx_q_heads)
            .add_uniform(idx_head_dim)
            .add_uniform(blocks_per_query)
            .add_uniform(blocks_per_query)
            .add_uniform(tail_len);
        const uint64_t warps = static_cast<uint64_t>(T) * blocks_per_query + 1u;
        const uint64_t blocks = (warps + 3u) / 4u;
        if (auto s = finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
            !s.ok())
        {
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
        if (auto s = finish_dispatch(cmd, std::move(launcher), make_uint3(T * 128u, 1u, 1u)); !s.ok())
        {
            return s;
        }
    }
    return Status::success();
}

Status Qwen4NvrtcOps::qsa_sparse_attn_split(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> gate, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<int> selected_indices, compute::BufferView<float> partial_m, compute::BufferView<float> partial_l, compute::BufferView<float> partial_acc, compute::BufferView<float> out, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected, uint32_t row_stride, uint32_t chunk_keys) noexcept
{
    const uint64_t q_dim = static_cast<uint64_t>(q_heads) * head_dim;
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() && q_heads > 0u && kv_heads > 0u &&
                              q_heads % kv_heads == 0u && head_dim > 0u && head_dim % 32u == 0u &&
                              head_dim <= 256u && chunk_keys > 0u &&
                              row_stride == static_cast<uint64_t>(max_selected) + 1u &&
                              q.size() >= static_cast<uint64_t>(T) * q_dim &&
                              gate.size() >= static_cast<uint64_t>(T) * q_dim &&
                              out.size() >= static_cast<uint64_t>(T) * q_dim &&
                              selected_indices.size() >= static_cast<uint64_t>(T) * row_stride,
                              "qsa_sparse_attn_split");
        !s.ok())
    {
        return s;
    }
    const uint32_t chunks = (max_selected + chunk_keys - 1u) / chunk_keys;
    const uint64_t rows = static_cast<uint64_t>(T) * q_heads;
    if (auto s = check_shapes(partial_m.size() >= rows * chunks && partial_l.size() >= rows * chunks &&
                              partial_acc.size() >= rows * chunks * head_dim, "qsa_sparse_attn_split");
        !s.ok())
    {
        return s;
    }
    const uint32_t dtype_id = qwen4_kv_dtype_id(cache.kv_dtype());
    const auto k_scale = dtype_id == 2u ? cache.k_scale_view(qsa_layer) : cache.k_view(qsa_layer);
    const auto v_scale = dtype_id == 2u ? cache.v_scale_view(qsa_layer) : cache.v_view(qsa_layer);
    {
        auto launcher = _shaders[kQsaAttnSplitPartial].launcher();
        launcher.add_buffer_by_index(0u, q, Usage::READ)
            .add_buffer_by_index(1u, cache.k_view(qsa_layer), Usage::READ)
            .add_buffer_by_index(2u, cache.v_view(qsa_layer), Usage::READ)
            .add_buffer_by_index(3u, k_scale, Usage::READ)
            .add_buffer_by_index(4u, v_scale, Usage::READ)
            .add_buffer_by_index(5u, selected_indices, Usage::READ)
            .add_buffer_by_index(6u, partial_m, Usage::READ_WRITE)
            .add_buffer_by_index(7u, partial_l, Usage::READ_WRITE)
            .add_buffer_by_index(8u, partial_acc, Usage::READ_WRITE)
            .add_uniform(T)
            .add_uniform(q_heads)
            .add_uniform(kv_heads)
            .add_uniform(head_dim)
            .add_uniform(cache.max_context())
            .add_uniform(dtype_id)
            .add_uniform(max_selected)
            .add_uniform(row_stride)
            .add_uniform(chunk_keys)
            .add_uniform(chunks);
        const uint64_t warps = rows * chunks;
        const uint64_t blocks = (warps + 3u) / 4u;
        if (auto s = finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
            !s.ok())
        {
            return s;
        }
    }
    {
        auto launcher = _shaders[kQsaAttnSplitMerge].launcher();
        launcher.add_buffer_by_index(0u, partial_m, Usage::READ)
            .add_buffer_by_index(1u, partial_l, Usage::READ)
            .add_buffer_by_index(2u, partial_acc, Usage::READ)
            .add_buffer_by_index(3u, gate, Usage::READ)
            .add_buffer_by_index(4u, out, Usage::READ_WRITE)
            .add_uniform(T)
            .add_uniform(q_heads)
            .add_uniform(head_dim)
            .add_uniform(chunks);
        const uint64_t blocks = (rows + 3u) / 4u;
        if (auto s = finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
            !s.ok())
        {
            return s;
        }
    }
    return Status::success();
}

// ===========================================================================
// MoE / sampling
// ===========================================================================
Status Qwen4NvrtcOps::moe_router_topk(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, compute::BufferView<float> weights, uint32_t T, uint32_t E, uint32_t top_k) noexcept
{
    if (auto s = check_shapes(T > 0u && E > 0u && E <= 1024u && top_k > 0u && top_k <= 32u && top_k <= E && logits.size() >= static_cast<uint64_t>(T) * E && indices.size() >= static_cast<uint64_t>(T) * top_k && weights.size() >= static_cast<uint64_t>(T) * top_k, "moe_router_topk");
        !s.ok())
    {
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

Status Qwen4NvrtcOps::moe_gather_tokens(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> token_perm, compute::BufferView<float> x_grouped, uint32_t assignments, uint32_t H) noexcept
{
    if (auto s = check_shapes(assignments > 0u && H > 0u && token_perm.size() >= assignments && x_grouped.size() >= static_cast<uint64_t>(assignments) * H, "moe_gather_tokens");
        !s.ok())
    {
        return s;
    }
    auto launcher = _shaders[kGather].launcher();
    launcher.add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, token_perm, Usage::READ)
        .add_buffer_by_index(2u, x_grouped, Usage::READ_WRITE)
        .add_uniform(assignments)
        .add_uniform(H);
    const auto threads = static_cast<uint64_t>(assignments) * H;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::swiglu(compute::CommandList& cmd, compute::BufferView<float> gate_up, compute::BufferView<float> out, uint32_t M, uint32_t I) noexcept
{
    if (auto s = check_shapes(M > 0u && I > 0u && gate_up.size() >= static_cast<uint64_t>(M) * 2u * I && out.size() >= static_cast<uint64_t>(M) * I, "swiglu");
        !s.ok())
    {
        return s;
    }
    auto launcher = _shaders[kSwiglu].launcher();
    launcher.add_buffer_by_index(0u, gate_up, Usage::READ)
        .add_buffer_by_index(1u, out, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(I);
    const auto threads = static_cast<uint64_t>(M) * I;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::swiglu_split(compute::CommandList& cmd, compute::BufferView<float> gate, compute::BufferView<float> up, compute::BufferView<float> out, uint32_t M, uint32_t I) noexcept
{
    if (auto s = check_shapes(M > 0u && I > 0u && gate.size() >= static_cast<uint64_t>(M) * I && up.size() >= static_cast<uint64_t>(M) * I && out.size() >= static_cast<uint64_t>(M) * I, "swiglu_split");
        !s.ok())
    {
        return s;
    }
    auto launcher = _shaders[kSwigluSplit].launcher();
    launcher.add_buffer_by_index(0u, gate, Usage::READ)
        .add_buffer_by_index(1u, up, Usage::READ)
        .add_buffer_by_index(2u, out, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(I);
    const auto threads = static_cast<uint64_t>(M) * I;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::moe_scatter_to_slots(compute::CommandList& cmd, compute::BufferView<float> y_grouped, compute::BufferView<uint32_t> token_ids, compute::BufferView<uint32_t> slot_ids, compute::BufferView<float> slot_outs, uint32_t assignments, uint32_t H, uint32_t top_k) noexcept
{
    if (auto s = check_shapes(assignments > 0u && H > 0u && top_k > 0u && y_grouped.size() >= static_cast<uint64_t>(assignments) * H && token_ids.size() >= assignments && slot_ids.size() >= assignments, "moe_scatter_to_slots");
        !s.ok())
    {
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
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::moe_reduce_add_shared(compute::CommandList& cmd, compute::BufferView<float> slot_outs, compute::BufferView<float> weights, compute::BufferView<float> shared_out, compute::BufferView<float> shared_gate_logit, compute::BufferView<float> out, uint32_t T, uint32_t K, uint32_t H) noexcept
{
    if (auto s = check_shapes(T > 0u && K > 0u && H > 0u && slot_outs.size() >= static_cast<uint64_t>(T) * K * H && weights.size() >= static_cast<uint64_t>(T) * K && shared_out.size() >= static_cast<uint64_t>(T) * H && shared_gate_logit.size() >= T && out.size() >= static_cast<uint64_t>(T) * H, "moe_reduce_add_shared");
        !s.ok())
    {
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
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::moe_reduce_inject_fused(compute::CommandList& cmd, compute::BufferView<float> slot_outs, compute::BufferView<float> weights, compute::BufferView<float> shared_out, compute::BufferView<float> shared_gate_logit, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> out, uint32_t T, uint32_t K, uint32_t H, uint32_t C) noexcept
{
    if (auto s = check_shapes(T > 0u && K > 0u && H > 0u && C > 0u &&
                              slot_outs.size() >= static_cast<uint64_t>(T) * K * H &&
                              weights.size() >= static_cast<uint64_t>(T) * K &&
                              shared_out.size() >= static_cast<uint64_t>(T) * H &&
                              shared_gate_logit.size() >= T &&
                              inj.size() >= static_cast<uint64_t>(T) * C &&
                              X_inout.size() >= static_cast<uint64_t>(T) * C * H &&
                              out.size() >= static_cast<uint64_t>(T) * H, "moe_reduce_inject_fused");
        !s.ok())
    {
        return s;
    }
    auto launcher = _shaders[kMoeReduceInjectFused].launcher();
    launcher.add_buffer_by_index(0u, slot_outs, Usage::READ)
        .add_buffer_by_index(1u, weights, Usage::READ)
        .add_buffer_by_index(2u, shared_out, Usage::READ)
        .add_buffer_by_index(3u, shared_gate_logit, Usage::READ)
        .add_buffer_by_index(4u, inj, Usage::READ)
        .add_buffer_by_index(5u, X_inout, Usage::READ_WRITE)
        .add_buffer_by_index(6u, out, Usage::READ_WRITE)
        .add_uniform(T)
        .add_uniform(K)
        .add_uniform(H)
        .add_uniform(C);
    const auto threads = static_cast<uint64_t>(T) * H;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(((threads + 127u) / 128u) * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::argmax_f32(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, uint32_t M, uint32_t vocab) noexcept
{
    if (auto s = check_shapes(M > 0u && vocab > 0u && logits.size() >= static_cast<uint64_t>(M) * vocab && indices.size() >= M, "argmax_f32");
        !s.ok())
    {
        return s;
    }
    auto launcher = _shaders[kArgmax].launcher();
    launcher.add_buffer_by_index(0u, logits, Usage::READ)
        .add_buffer_by_index(1u, indices, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(vocab);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(M * 128u, 1u, 1u));
}

Status Qwen4NvrtcOps::argmax_checked_f32(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, compute::BufferView<uint32_t> nan_flags, uint32_t M, uint32_t vocab) noexcept
{
    if (auto s = check_shapes(M > 0u && vocab > 0u && logits.size() >= static_cast<uint64_t>(M) * vocab &&
                              indices.size() >= M && nan_flags.size() >= M, "argmax_checked_f32");
        !s.ok())
    {
        return s;
    }
    auto launcher = _shaders[kArgmaxChecked].launcher();
    launcher.add_buffer_by_index(0u, logits, Usage::READ)
        .add_buffer_by_index(1u, indices, Usage::READ_WRITE)
        .add_buffer_by_index(2u, nan_flags, Usage::READ_WRITE)
        .add_uniform(M)
        .add_uniform(vocab);
    return finish_dispatch(cmd, std::move(launcher), make_uint3(M * 128u, 1u, 1u));
}

Status Qwen4NvrtcOps::lm_head_argmax_fused(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> logits_out, compute::BufferView<float> cand_values, compute::BufferView<uint32_t> cand_indices, compute::BufferView<uint32_t> cand_nan, compute::BufferView<uint32_t> indices, compute::BufferView<uint32_t> nan_flags, uint32_t M, uint32_t N, uint32_t K, uint32_t tile_n, bool write_logits) noexcept
{
    const uint32_t pack = pack_of(_format);
    if (tile_n == 0u || tile_n > 128u) { return err_invalid("lm_head_argmax_fused tile_n outside [1,128]", "tile_n"); }
    if (M == 0u || N == 0u || K == 0u || K % pack != 0u)
    {
        return err_invalid("qwen4 lm_head_argmax_fused shape mismatch", "shape");
    }
    if (_format == Qwen4WeightFormat::q8_0 && K % 32u != 0u)
    {
        return err_invalid("q8_0 lm_head_argmax_fused requires K % 32 == 0", "K");
    }
    if (_format == Qwen4WeightFormat::w4_a16 && K % _group != 0u)
    {
        return err_invalid("w4 lm_head_argmax_fused requires K % group == 0", "K");
    }
    const uint64_t tiles64 = (static_cast<uint64_t>(N) + tile_n - 1u) / tile_n;
    if (tiles64 == 0u || tiles64 > 0xFFFFFFFFull) { return err_invalid("lm_head_argmax_fused tile count overflow", "tiles"); }
    const uint32_t tiles = static_cast<uint32_t>(tiles64);
    if (x.size() < static_cast<uint64_t>(M) * K || w.size() < static_cast<uint64_t>(N) * K / pack ||
        cand_values.size() < static_cast<uint64_t>(M) * tiles ||
        cand_indices.size() < static_cast<uint64_t>(M) * tiles ||
        cand_nan.size() < static_cast<uint64_t>(M) * tiles || indices.size() < M || nan_flags.size() < M ||
        (write_logits && logits_out.size() < static_cast<uint64_t>(M) * N))
    {
        return err_invalid("qwen4 lm_head_argmax_fused buffer too small", "size");
    }
    const auto logits_view = write_logits ? logits_out : _dummy.view();
    {
        auto launcher = _shaders[kLmHeadArgmaxPartial].launcher();
        launcher.add_buffer_by_index(0u, x, Usage::READ)
            .add_buffer_by_index(1u, w, Usage::READ)
            .add_buffer_by_index(2u, scales, Usage::READ)
            .add_buffer_by_index(3u, logits_view, Usage::READ_WRITE)
            .add_buffer_by_index(4u, cand_values, Usage::READ_WRITE)
            .add_buffer_by_index(5u, cand_indices, Usage::READ_WRITE)
            .add_buffer_by_index(6u, cand_nan, Usage::READ_WRITE)
            .add_uniform(M)
            .add_uniform(N)
            .add_uniform(K)
            .add_uniform(static_cast<uint32_t>(_format))
            .add_uniform(_group)
            .add_uniform(tile_n)
            .add_uniform(tiles)
            .add_uniform(write_logits ? 1u : 0u);
        if (auto s = finish_dispatch(cmd, std::move(launcher), make_uint3(M * tiles * 128u, 1u, 1u)); !s.ok()) { return s; }
    }
    {
        auto launcher = _shaders[kLmHeadArgmaxFinish].launcher();
        launcher.add_buffer_by_index(0u, cand_values, Usage::READ)
            .add_buffer_by_index(1u, cand_indices, Usage::READ)
            .add_buffer_by_index(2u, cand_nan, Usage::READ)
            .add_buffer_by_index(3u, indices, Usage::READ_WRITE)
            .add_buffer_by_index(4u, nan_flags, Usage::READ_WRITE)
            .add_uniform(M)
            .add_uniform(tiles);
        return finish_dispatch(cmd, std::move(launcher), make_uint3(M * 32u, 1u, 1u));
    }
}

// ===========================================================================
// fused MoE expert
// ===========================================================================
bool Qwen4NvrtcOps::moe_expert_fused_eligible(uint32_t M, uint32_t I) const noexcept
{
    const uint32_t pack = pack_of(_format);
    return M >= 1u && M <= 4u && I > 0u && I <= 512u && (I % pack) == 0u &&
           (_format != Qwen4WeightFormat::q8_0 || I % 32u == 0u) &&
           (_format != Qwen4WeightFormat::w4_a16 || I % _group == 0u);
}

Status Qwen4NvrtcOps::moe_expert_swiglu_down_fused(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w_gate_up, compute::BufferView<float> s_gate_up, compute::BufferView<uint32_t> w_down, compute::BufferView<float> s_down, compute::BufferView<float> y, uint32_t M, uint32_t H, uint32_t I) noexcept
{
    const uint32_t pack = pack_of(_format);
    if (!moe_expert_fused_eligible(M, I))
    {
        return err_invalid("moe_expert_swiglu_down_fused requires M in [1,4] and I <= 512 aligned", "M/I");
    }
    if (auto s = check_shapes(H > 0u && H % pack == 0u && (_format != Qwen4WeightFormat::q8_0 || H % 32u == 0u) && (_format != Qwen4WeightFormat::w4_a16 || H % _group == 0u) && x.size() >= static_cast<uint64_t>(M) * H && w_gate_up.size() >= static_cast<uint64_t>(2u * I) * H / pack && w_down.size() >= static_cast<uint64_t>(H) * I / pack && y.size() >= static_cast<uint64_t>(M) * H, "moe_expert_swiglu_down_fused");
        !s.ok())
    {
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

Status Qwen4NvrtcOps::moe_expert_forward(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w_gate_up, compute::BufferView<float> s_gate_up, compute::BufferView<uint32_t> w_down, compute::BufferView<float> s_down, compute::BufferView<float> gate_up_scratch, compute::BufferView<float> act_scratch, compute::BufferView<float> y, uint32_t M, uint32_t H, uint32_t I) noexcept
{
    // The fused single-CTA expert kernel eliminates 2 launch boundaries and
    // keeps the intermediate in shared memory, which wins for small launch-
    // bound shapes (H <= 256). At canonical widths (H = 2048, 6 MiB/expert),
    // one CTA occupies only 1 SM of an 80-SM GPU (~80x slower than the
    // multi-CTA packed_gemv -> swiglu -> packed_gemv NVRTC chain, as measured
    // by benchmark_qwen4), so route large-H experts to the multi-CTA chain
    // until Track C2 (multi-CTA grouped megakernel) lands.
    if (moe_expert_fused_eligible(M, I) && H <= 256u)
    {
        return moe_expert_swiglu_down_fused(cmd, x, w_gate_up, s_gate_up, w_down, s_down, y, M, H, I);
    }
    // Clean 3-step chain through the same primitives the DSL mode uses.
    if (auto s = check_shapes(M > 0u && I > 0u && gate_up_scratch.size() >= static_cast<uint64_t>(M) * 2u * I && act_scratch.size() >= static_cast<uint64_t>(M) * I, "moe_expert_forward scratch");
        !s.ok())
    {
        return s;
    }
    const bool small_m = M <= 8u;
    if (small_m)
    {
        if (auto s = packed_gemv(cmd, x, w_gate_up, s_gate_up, gate_up_scratch, M, 2u * I, H);
            !s.ok())
        {
            return s;
        }
    }
    else
    {
        if (auto s = packed_gemm(cmd, x, w_gate_up, s_gate_up, gate_up_scratch, M, 2u * I, H);
            !s.ok())
        {
            return s;
        }
    }
    if (auto s = swiglu(cmd, gate_up_scratch, act_scratch, M, I); !s.ok()) { return s; }
    if (small_m)
    {
        return packed_gemv(cmd, act_scratch, w_down, s_down, y, M, H, I);
    }
    return packed_gemm(cmd, act_scratch, w_down, s_down, y, M, H, I);
}

// ===========================================================================
// PR-6A: two-kernel grouped routed MoE
// ===========================================================================
namespace
{
[[nodiscard]] Status validate_grouped_moe(
    Qwen4WeightFormat format, uint32_t group, uint32_t T, uint32_t K, uint32_t H, uint32_t I,
    uint32_t E, uint32_t wave_count, const char* what
) noexcept
{
    const uint32_t pack = pack_of(format);
    if (T == 0u || K == 0u || H == 0u || I == 0u || E == 0u || E > 4096u)
    {
        return err_invalid(luisa::string{"grouped moe invalid geometry: "} + what, what);
    }
    if (H % pack != 0u || I % pack != 0u)
    {
        return err_invalid(luisa::string{"grouped moe requires H and I pack-aligned: "} + what, what);
    }
    if (format == Qwen4WeightFormat::q8_0 && (H % 32u != 0u || I % 32u != 0u))
    {
        return err_invalid(luisa::string{"grouped moe q8_0 requires H % 32 == 0 and I % 32 == 0: "} + what, what);
    }
    if (format == Qwen4WeightFormat::w4_a16 && (H % group != 0u || I % group != 0u))
    {
        return err_invalid(luisa::string{"grouped moe w4 requires H % group == 0 and I % group == 0: "} + what, what);
    }
    if (wave_count > 1024u)
    {
        return err_invalid(luisa::string{"grouped moe wave_count exceeds 1024: "} + what, what);
    }
    return Status::success();
}
}// namespace

Status Qwen4NvrtcOps::moe_grouped_gate_up_swiglu(
    compute::CommandList& cmd, const compute::BindlessArray& directory,
    compute::BufferView<uint64_t> dir_addrs, compute::BufferView<float> x,
    compute::BufferView<uint32_t> router_indices, compute::BufferView<float> act,
    compute::BufferView<uint32_t> wave_ids, uint32_t T, uint32_t K, uint32_t H, uint32_t I,
    uint32_t E, uint32_t slot_base, uint32_t gate_up_word_offset,
    uint32_t scales_gate_up_word_offset, uint32_t down_word_offset,
    uint32_t scales_down_word_offset, uint32_t wave_count) noexcept
{
    (void)down_word_offset;
    (void)scales_down_word_offset;
    (void)directory; // bound for ABI parity with the DSL twin; the CUDA kernel uses dir_addrs
    if (!static_cast<bool>(dir_addrs) || dir_addrs.size() < static_cast<uint64_t>(slot_base) + E)
    {
        return err_invalid("grouped moe gate_up requires the expert directory address table", "dir_addrs");
    }
    if (auto s = validate_grouped_moe(_format, _group, T, K, H, I, E, wave_count, "moe_grouped_gate_up_swiglu"); !s.ok())
    {
        return s;
    }
    const uint64_t pack = pack_of(_format);
    if (x.size() < static_cast<uint64_t>(T) * H ||
        router_indices.size() < static_cast<uint64_t>(T) * K ||
        act.size() < static_cast<uint64_t>(T) * K * I ||
        (wave_count != 0u && wave_ids.size() < wave_count))
    {
        return err_invalid("grouped moe gate_up shape mismatch", "shapes");
    }
    const auto row_words = static_cast<uint32_t>(H / pack);
    const auto gpr = _format == Qwen4WeightFormat::bf16 ? 0u : static_cast<uint32_t>((H + _group - 1u) / _group);
    const auto wave_view = wave_count != 0u ? wave_ids : _dummy_u32.view();
    auto launcher = _shaders[kMoeGroupedGateUp].launcher();
    launcher.add_buffer_by_index(0u, dir_addrs, Usage::READ)
        .add_buffer_by_index(1u, x, Usage::READ)
        .add_buffer_by_index(2u, router_indices, Usage::READ)
        .add_buffer_by_index(3u, act, Usage::READ_WRITE)
        .add_buffer_by_index(4u, wave_view, Usage::READ)
        .add_uniform(T).add_uniform(K).add_uniform(H).add_uniform(I)
        .add_uniform(E).add_uniform(slot_base).add_uniform(static_cast<uint32_t>(_format))
        .add_uniform(_group).add_uniform(gate_up_word_offset)
        .add_uniform(scales_gate_up_word_offset).add_uniform(row_words)
        .add_uniform(gpr).add_uniform(wave_count);
    const auto warps = static_cast<uint64_t>(T) * K * I;
    const auto blocks = (warps + 3u) / 4u;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::moe_grouped_down_slot(
    compute::CommandList& cmd, const compute::BindlessArray& directory,
    compute::BufferView<uint64_t> dir_addrs, compute::BufferView<float> act,
    compute::BufferView<uint32_t> router_indices, compute::BufferView<float> slot_outs,
    compute::BufferView<uint32_t> wave_ids, uint32_t T, uint32_t K, uint32_t H, uint32_t I,
    uint32_t E, uint32_t slot_base, uint32_t gate_up_word_offset,
    uint32_t scales_gate_up_word_offset, uint32_t down_word_offset,
    uint32_t scales_down_word_offset, uint32_t wave_count) noexcept
{
    (void)gate_up_word_offset;
    (void)scales_gate_up_word_offset;
    (void)directory;
    if (!static_cast<bool>(dir_addrs) || dir_addrs.size() < static_cast<uint64_t>(slot_base) + E)
    {
        return err_invalid("grouped moe down requires the expert directory address table", "dir_addrs");
    }
    if (auto s = validate_grouped_moe(_format, _group, T, K, H, I, E, wave_count, "moe_grouped_down_slot"); !s.ok())
    {
        return s;
    }
    const uint64_t pack = pack_of(_format);
    if (act.size() < static_cast<uint64_t>(T) * K * I ||
        router_indices.size() < static_cast<uint64_t>(T) * K ||
        slot_outs.size() < static_cast<uint64_t>(T) * K * H ||
        (wave_count != 0u && wave_ids.size() < wave_count))
    {
        return err_invalid("grouped moe down shape mismatch", "shapes");
    }
    const auto row_words = static_cast<uint32_t>(I / pack);
    const auto gpr = _format == Qwen4WeightFormat::bf16 ? 0u : static_cast<uint32_t>((I + _group - 1u) / _group);
    const auto wave_view = wave_count != 0u ? wave_ids : _dummy_u32.view();
    auto launcher = _shaders[kMoeGroupedDown].launcher();
    launcher.add_buffer_by_index(0u, dir_addrs, Usage::READ)
        .add_buffer_by_index(1u, act, Usage::READ)
        .add_buffer_by_index(2u, router_indices, Usage::READ)
        .add_buffer_by_index(3u, slot_outs, Usage::READ_WRITE)
        .add_buffer_by_index(4u, wave_view, Usage::READ)
        .add_uniform(T).add_uniform(K).add_uniform(H).add_uniform(I)
        .add_uniform(E).add_uniform(slot_base).add_uniform(static_cast<uint32_t>(_format))
        .add_uniform(_group).add_uniform(down_word_offset)
        .add_uniform(scales_down_word_offset).add_uniform(row_words)
        .add_uniform(gpr).add_uniform(wave_count);
    const auto warps = static_cast<uint64_t>(T) * K * H;
    const auto blocks = (warps + 3u) / 4u;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

// ===========================================================================
// PR-6B: shared expert fusion
// ===========================================================================
Status Qwen4NvrtcOps::shared_gate_up_swiglu(
    compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w_gate,
    compute::BufferView<float> scales_gate, compute::BufferView<uint32_t> w_up,
    compute::BufferView<float> scales_up, compute::BufferView<float> act, uint32_t T, uint32_t H,
    uint32_t Is) noexcept
{
    if (auto s = validate_grouped_moe(_format, _group, T, 1u, H, Is, 1u, 0u, "shared_gate_up_swiglu"); !s.ok())
    {
        return s;
    }
    const uint64_t pack = pack_of(_format);
    const uint64_t words = H / pack;
    const uint64_t gpr = (_format == Qwen4WeightFormat::bf16) ? 0u : (H + _group - 1u) / _group;
    const bool has_scales = _format != Qwen4WeightFormat::bf16;
    if (x.size() < static_cast<uint64_t>(T) * H || act.size() < static_cast<uint64_t>(T) * Is ||
        w_gate.size() < static_cast<uint64_t>(Is) * words ||
        w_up.size() < static_cast<uint64_t>(Is) * words ||
        (has_scales && (scales_gate.size() < static_cast<uint64_t>(Is) * gpr ||
                        scales_up.size() < static_cast<uint64_t>(Is) * gpr)))
    {
        return err_invalid("shared gate_up_swiglu shape mismatch", "shapes");
    }
    const auto sg = has_scales ? scales_gate : _dummy.view();
    const auto su = has_scales ? scales_up : _dummy.view();
    auto launcher = _shaders[kSharedGateUpSwiglu].launcher();
    launcher.add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, w_gate, Usage::READ)
        .add_buffer_by_index(2u, sg, Usage::READ)
        .add_buffer_by_index(3u, w_up, Usage::READ)
        .add_buffer_by_index(4u, su, Usage::READ)
        .add_buffer_by_index(5u, act, Usage::READ_WRITE)
        .add_uniform(T).add_uniform(H).add_uniform(Is)
        .add_uniform(static_cast<uint32_t>(_format)).add_uniform(_group);
    const uint64_t m_tiles = (static_cast<uint64_t>(T) + 7u) / 8u;
    const auto warps = m_tiles * Is;
    const auto blocks = (warps + 3u) / 4u;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

Status Qwen4NvrtcOps::shared_down_and_gate(
    compute::CommandList& cmd, compute::BufferView<float> act, compute::BufferView<uint32_t> w_down,
    compute::BufferView<float> scales_down, compute::BufferView<float> x,
    compute::BufferView<uint32_t> w_gate_w, compute::BufferView<float> scales_gate_w,
    compute::BufferView<float> shared_out, compute::BufferView<float> gate_logit, uint32_t T,
    uint32_t H, uint32_t Is) noexcept
{
    if (auto s = validate_grouped_moe(_format, _group, T, 1u, H, Is, 1u, 0u, "shared_down_and_gate"); !s.ok())
    {
        return s;
    }
    const uint64_t pack = pack_of(_format);
    const bool has_scales = _format != Qwen4WeightFormat::bf16;
    const uint64_t gpr_i = (_format == Qwen4WeightFormat::bf16) ? 0u : (Is + _group - 1u) / _group;
    const uint64_t gpr_h = (_format == Qwen4WeightFormat::bf16) ? 0u : (H + _group - 1u) / _group;
    if (act.size() < static_cast<uint64_t>(T) * Is || x.size() < static_cast<uint64_t>(T) * H ||
        w_down.size() < static_cast<uint64_t>(H) * (Is / pack) ||
        w_gate_w.size() < static_cast<uint64_t>(H) / pack ||
        shared_out.size() < static_cast<uint64_t>(T) * H || gate_logit.size() < T ||
        (has_scales && (scales_down.size() < static_cast<uint64_t>(H) * gpr_i ||
                        scales_gate_w.size() < gpr_h)))
    {
        return err_invalid("shared_down_and_gate shape mismatch", "shapes");
    }
    const auto sd = has_scales ? scales_down : _dummy.view();
    const auto sgw = has_scales ? scales_gate_w : _dummy.view();
    auto launcher = _shaders[kSharedDownAndGate].launcher();
    launcher.add_buffer_by_index(0u, act, Usage::READ)
        .add_buffer_by_index(1u, w_down, Usage::READ)
        .add_buffer_by_index(2u, sd, Usage::READ)
        .add_buffer_by_index(3u, x, Usage::READ)
        .add_buffer_by_index(4u, w_gate_w, Usage::READ)
        .add_buffer_by_index(5u, sgw, Usage::READ)
        .add_buffer_by_index(6u, shared_out, Usage::READ_WRITE)
        .add_buffer_by_index(7u, gate_logit, Usage::READ_WRITE)
        .add_uniform(T).add_uniform(H).add_uniform(Is)
        .add_uniform(static_cast<uint32_t>(_format)).add_uniform(_group);
    const uint64_t m_tiles = (static_cast<uint64_t>(T) + 7u) / 8u;
    const auto warps = m_tiles * H + m_tiles;
    const auto blocks = (warps + 3u) / 4u;
    return finish_dispatch(cmd, std::move(launcher), make_uint3(static_cast<uint32_t>(blocks * 128u), 1u, 1u));
}

}// namespace luisa::qwen4
