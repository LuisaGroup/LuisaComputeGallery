#pragma once
// Qwen3.5-4B shared engine layer -- device weight upload (storage ABI).
//
// Storage contract (see .kimix_cache/qwen_implementation_contract.md):
// - Dense F32 tensors (norms, conv, ssm_a/dt, any F32-stored tensor) upload
//   as Buffer<float>, one element per value.
// - BF16 matrices upload as Buffer<uint32_t>: two BF16 code units per
//   little-endian word, LOW element first. This is a raw copy of the GGUF
//   BF16 payload bytes (the GGUF stores exactly this layout on LE hosts).
// - FP8 matrices upload as Buffer<uint32_t>: four true E4M3 codes per
//   little-endian word, LOW element first, plus a Buffer<float> of FP32
//   scales, one per contiguous group of 64 K elements per output row
//   (scale = max_abs / 448; dequantized weight = fp8(code) * scale).
//   FP8 conversion happens at load time from the BF16/F32 source and is
//   REPORTED via a diagnostic -- it is never silent, and Q8_0 is never
//   reinterpreted as FP8.
// - Q8_0 sources are rejected by the uploader (explicit dequantize +
//   re-quantize tooling is a separate, reporting step; double quantization
//   must be visible). The GGUF reader exposes read_tensor_q8_0_f32 for that.
//
// Memory (opt_plan/10):
// - Every tensor lives in ONE page-multiple device slab arena
//   (qwen/device_arena.h), so the 426-676 driver resources of the naive path
//   become a handful of slabs. `QwenDeviceTensor` therefore holds
//   `compute::BufferView<T>`: a kernel argument declared `Buffer<T>` accepts a
//   view unchanged, and a view is what an arena can hand out.
// - Every host->device byte travels through the DStorageExt pipeline
//   (qwen/ds_upload.h): Path A copies the GGUF payload straight into the arena
//   slice (zero host staging), Path B moves converted/quantized payloads out of
//   dstorage host memory. There is NO second transport and no enable/disable
//   flag; a missing extension is a recoverable `unsupported` failure.
// - `wait_ready()` is the single visibility barrier against the compute stream
//   (the dstorage stream is a different queue). `upload()` calls it unless the
//   caller asks for the pipelined form.
//
// Host-side packers (pack_bf16_tensor / quantize_fp8_rows) are exposed for
// tests and offline conversion; they operate on caller-provided spans.

#include <cstdint>
#include <utility>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "qwen/common.h"
#include "qwen/device_arena.h"
#include "qwen/ds_upload.h"
#include "qwen/gguf.h"
#include "qwen/host_arena.h"
#include "qwen/model.h"

namespace luisa::qwen {

// One uploaded tensor. Exactly one of the storage forms is populated:
// - f32_dense: `f32` holds element_count floats.
// - bf16_packed: `packed` holds ceil(element_count/2) uint32 words.
// - fp8_packed: `packed` holds ceil(element_count/4) uint32 words and
//   `scales` holds N * ceil(K/64) floats (row-major over [K, N] matrices).
struct QwenDeviceTensor {
    QwenTensorRole role{QwenTensorRole::token_embd};
    uint64_t layer{UINT64_MAX};
    luisa::string name;
    WeightStorage storage{WeightStorage::f32_dense};
    luisa::vector<uint64_t> dims;// ne order, as in the GGUF
    uint64_t element_count{0};
    // Views into the weight arena (or into a one-tensor arena when
    // `QwenWeightUploadOptions::gather` is off).
    compute::BufferView<float> f32;
    compute::BufferView<uint32_t> packed;
    compute::BufferView<float> scales;
    // FP8 only: groups per output row (ceil(K/64)); 0 otherwise.
    uint64_t groups_per_row{0};
};

// Transport knobs of the upload. Deliberately no enable/disable switch: the
// dstorage pipeline is the only transport (opt_plan/10 section 3b).
struct QwenUploadOptions {
    // Wait for the dstorage stream before upload() returns (the default; every
    // existing call site assumes the weights are ready when upload returns).
    bool wait{true};
    // Use a `.dsgk` GDeflate sidecar when one is present next to the GGUF.
    bool sidecar{true};
    // Direct-path chunk (clamped to the backend caps by the pipeline).
    uint64_t ds_chunk_bytes{64ull << 20u};
    // In-flight watermark of the queue-status throttle.
    uint64_t ds_inflight_bytes{512ull << 20u};
    // DStoragePriority (0 low .. 3 realtime).
    uint32_t ds_priority{2u};
};

struct QwenWeightUploadOptions {
    // Select the FP8 E4M3 variant for eligible BF16/F32 matrices. Sensitive
    // tensors stay dense F32 in both variants.
    bool fp8{false};
    // Host staging chunk size in bytes (bounded streaming). Clamped to
    // [64 KiB, 64 MiB]; rounded down to a multiple of 16.
    uint64_t chunk_bytes{4ull * 1024ull * 1024ull};
    // Device arena slab cap; 0 = derived from the backend limits.
    uint64_t slab_bytes{0};
    // true (default): every tensor is carved out of one shared arena.
    // false: one arena per tensor (an A/B switch for the layout, NOT a
    // transport fallback -- the bytes still travel through dstorage).
    bool gather{true};
    QwenUploadOptions upload{};
};

// Reusable host staging: sized ONCE from `chunk_bytes` before the tensor loop and
// rewritten for every tensor/chunk (rule R1/R2 of qwen/host_arena.h). Path A
// never touches it, so a pure raw-copy load performs zero staging allocation.
struct QwenUploadStaging {
    QwenStagingBlob f32_view;// float staging (decoded values / scales)
    QwenStagingBlob u32_view;// packed uint32 words
    QwenStagingBlob u16_view;// raw BF16 code units
    QwenStagingBlob bytes;   // raw bytes (fetch buffer)
    uint64_t chunk_bytes{0};
    bool configured{false};
    uint64_t allocations{0};

    // Idempotent; allocates the four blobs the first time a converted tensor
    // needs them.
    void configure(uint64_t chunk) noexcept;
};

struct QwenWeightUploadReport {
    uint64_t tensor_count{0};
    uint64_t f32_count{0};
    uint64_t bf16_count{0};
    uint64_t fp8_count{0};
    uint64_t device_bytes{0};
    // Device arena accounting (opt_plan/10 section 3.3/3.6).
    uint64_t arena_bytes{0};
    uint64_t arena_slabs{0};
    uint64_t padding_bytes{0};
    uint64_t slack_bytes{0};
    // Host staging actually allocated by the upload (0 for a pure Path A load).
    uint64_t host_staging_bytes{0};
    uint64_t host_staging_allocations{0};
    // Which path each byte took (opt_plan/10 section 4.1).
    QwenUploadPaths paths{};
    // Non-fatal diagnostics, e.g. "fp8_quantized" for every matrix converted
    // from BF16/F32 to E4M3 at load time (the conversion is never silent).
    luisa::vector<Diagnostic> diagnostics;
};

class QwenDeviceWeights {
public:
    QwenDeviceWeights() noexcept = default;
    QwenDeviceWeights(QwenDeviceWeights &&) noexcept = default;
    QwenDeviceWeights &operator=(QwenDeviceWeights &&) noexcept = default;
    QwenDeviceWeights(const QwenDeviceWeights &) = delete;
    QwenDeviceWeights &operator=(const QwenDeviceWeights &) = delete;

    // Upload every tensor of the validated model.
    // On failure any slabs created so far are released with the partial result;
    // the Status explains the first failure.
    [[nodiscard]] static Result<QwenDeviceWeights> upload(
        compute::Device &device, compute::Stream &stream,
        const GgufReader &reader, const Qwen35Model &model,
        const QwenWeightUploadOptions &options,
        QwenWeightUploadReport *report = nullptr);

    // Upload the canonical blk.32.* NextN draft tensors after the complete
    // MTP eligibility probe has validated the combined GGUF. The ordinary
    // upload above still reads only the 426 trunk tensors from the model.
    [[nodiscard]] static Result<QwenDeviceWeights> upload_nextn(
        compute::Device &device, compute::Stream &stream,
        const GgufReader &reader, const QwenWeightUploadOptions &options,
        QwenWeightUploadReport *report = nullptr);

    // Upload an EXPLICIT tensor list through the arena + dstorage pipeline. The
    // model-level `upload()` above is a thin wrapper over it; tools and
    // `test_qwen_weights_device` use this form so a three-tensor synthetic GGUF can
    // exercise the whole transport without a validated Qwen35Model.
    [[nodiscard]] static Result<QwenDeviceWeights> upload_tensors(
        compute::Device &device, compute::Stream &stream, const GgufReader &reader,
        luisa::span<const QwenTensorRef> refs, const QwenWeightUploadOptions &options,
        QwenWeightUploadReport *report = nullptr) {
        return upload_refs(device, stream, reader, refs, options, report);
    }

    // Inject already-owned device tensors for deterministic operator/executor
    // tests and offline tools. Consumers (engine/draft create) still validate
    // every name, shape, storage kind and buffer extent; no checkpoint is
    // fabricated or reported by this helper.
    [[nodiscard]] static QwenDeviceWeights from_device_tensors(
        luisa::vector<QwenDeviceTensor> tensors) noexcept {
        QwenDeviceWeights weights;
        weights._tensors = std::move(tensors);
        return weights;
    }

    // The single visibility barrier between the dstorage stream and the compute
    // stream: drains asynchronous errors (recoverable Status), synchronizes the
    // upload stream, seals the arena. Idempotent; `upload(...,{.wait=false})`
    // leaves it to the caller.
    [[nodiscard]] Status wait_ready();
    [[nodiscard]] bool ready() const noexcept { return _ready; }

    [[nodiscard]] luisa::span<const QwenDeviceTensor> tensors() const noexcept { return _tensors; }
    [[nodiscard]] const QwenDeviceTensor *find(luisa::string_view name) const noexcept;
    [[nodiscard]] const QwenDeviceTensor *find(QwenTensorRole role,
                                               uint64_t layer = UINT64_MAX) const noexcept;
    // The first (gathering) arena; empty when `gather` was off.
    [[nodiscard]] const QwenDeviceArena *arena() const noexcept {
        return _arenas.empty() ? nullptr : &_arenas.front();
    }
    [[nodiscard]] const QwenDStoragePipeline *pipeline() const noexcept { return _pipeline.get(); }

private:
    [[nodiscard]] static Result<QwenDeviceWeights> upload_refs(
        compute::Device &device, compute::Stream &stream, const GgufReader &reader,
        luisa::span<const QwenTensorRef> refs, const QwenWeightUploadOptions &options,
        QwenWeightUploadReport *report);

    // Declaration order == reverse destruction order. The upload pipeline is
    // declared FIRST so it is destroyed LAST: a direct-storage queue must not be
    // torn down before the buffers it may still reference (the same ordering the
    // dstorage smoke demo uses implicitly).
    QwenDStoragePipelinePtr _pipeline;
    // Then the slabs, then the views that borrow them (R5 of qwen/host_arena.h).
    luisa::vector<QwenDeviceArena> _arenas;
    luisa::vector<QwenDeviceTensor> _tensors;
    // NOT ready by default: a freshly uploaded weight set has to cross the
    // dstorage -> compute visibility barrier once (wait_ready()).
    bool _ready{false};
};

// ---------------------------------------------------------------------------
// Host-side packers (also used by the uploader; exposed for tests/tools).
// ---------------------------------------------------------------------------
// Pack a BF16 GGUF payload (raw bytes, 2 per element) into the uint32 pair
// ABI. `bytes.size()` must be exactly 2*element_count; `packed_out.size()`
// must be ceil(element_count/2). On little-endian hosts this is a raw copy;
// the implementation is endian-explicit regardless.
[[nodiscard]] Status pack_bf16_tensor(luisa::span<const std::byte> bytes,
                                      uint64_t element_count,
                                      luisa::span<uint32_t> packed_out) noexcept;

// Quantize one matrix row of K FP32 values to E4M3 with per-group-of-64
// scales. codes_out.size() == K, scales_out.size() == ceil(K/64).
// Zero groups get scale 0 (all codes 0); finite values saturate at +/-448
// after scaling; NaN/inf inputs are rejected (recoverable).
[[nodiscard]] Status quantize_fp8_row(luisa::span<const float> values,
                                      luisa::span<uint8_t> codes_out,
                                      luisa::span<float> scales_out) noexcept;

// Quantize a whole [K, N] matrix (row-major, row stride K) to the packed
// FP8 ABI. packed_out.size() == ceil(K*N/4), scales_out.size() ==
// N * ceil(K/64). Rows are quantized independently.
[[nodiscard]] Status quantize_fp8_matrix(luisa::span<const float> values,
                                         uint64_t k, uint64_t n,
                                         luisa::span<uint32_t> packed_out,
                                         luisa::span<float> scales_out) noexcept;

// Dequantize the packed FP8 ABI back to FP32 (host reference for tests).
[[nodiscard]] Status dequantize_fp8_matrix(luisa::span<const uint32_t> packed,
                                           luisa::span<const float> scales,
                                           uint64_t k, uint64_t n,
                                           luisa::span<float> out) noexcept;

}// namespace luisa::qwen
