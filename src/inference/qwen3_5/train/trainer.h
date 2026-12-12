#pragma once
// Qwen3.5 portable forward/backward trainer with activation checkpointing,
// gradient accumulation, deterministic tied-embedding reduction and profiling.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>

#include <luisa/core/concepts.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/qwen3_5/model.h"
#include "inference/qwen3_5/weights.h"
#include "train/lr_scheduler.h"
#include "train/param_registry.h"
#include "train/profile.h"
#include "train/training_config.h"

namespace luisa::qwen::train {

struct TokenBatch {
    luisa::vector<int32_t> input_ids;
    luisa::vector<int32_t> labels;
    luisa::vector<int32_t> position_ids;
    luisa::vector<int32_t> doc_ids;
    // Flattened sequence-boundary offsets. Packed and padded batches start with
    // 0 and end at batch_size * seq_len; padding spans are explicit boundaries.
    // Empty preserves the M2 default for callers that do not provide boundaries.
    luisa::vector<int32_t> cu_seqlens;
    uint32_t batch_size{1u};
    uint32_t seq_len{0u};
};

class DataLoader;
struct DatasetCursor;

class Trainer : concepts::Noncopyable {
public:
    ~Trainer() noexcept;
    // Pair allocation and deletion through Luisa's allocator in every calling
    // translation unit (EASTL/global-new allocator configs may differ).
    static void *operator new(size_t) noexcept {
        return luisa::allocate_with_allocator<Trainer>();
    }
    static void operator delete(void *ptr) noexcept {
        luisa::deallocate_with_allocator(static_cast<Trainer *>(ptr));
    }
    static void operator delete(void *ptr, size_t) noexcept {
        luisa::deallocate_with_allocator(static_cast<Trainer *>(ptr));
    }

    [[nodiscard]] static Result<luisa::unique_ptr<Trainer>> create(
        compute::Device &device, compute::Stream &stream, const Qwen35Model &model,
        QwenDeviceWeights &weights, const TrainingConfig &cfg);
    [[nodiscard]] static Result<luisa::unique_ptr<Trainer>> create(
        compute::Device &device, compute::Stream &stream, const Qwen35Geometry &geometry,
        QwenDeviceWeights &weights, const TrainingConfig &cfg);

    [[nodiscard]] Status zero_grad();
    [[nodiscard]] Status forward_only(const TokenBatch &batch, float *loss_out);
    [[nodiscard]] Status forward_backward(const TokenBatch &micro_batch,
                                          float grad_scale = 1.0f,
                                          bool accumulate_grads = true,
                                          float *loss_out = nullptr);
    [[nodiscard]] Status optimizer_step(TrainProgress *out = nullptr);
    [[nodiscard]] Status train_step(const TokenBatch &batch, TrainProgress *out = nullptr);

    // Defined by the M3 data-pipeline milestone.
    [[nodiscard]] Status fit(DataLoader &train_loader, uint32_t epochs = 1,
                             std::function<void(const TrainProgress &)> cb = nullptr);

    // Checkpoints are committed atomically through a sibling .tmp directory.
    // Saving is valid only at an optimizer-step boundary; loading restores the
    // scheduler and gradients as well as every master/compute/optimizer buffer.
    [[nodiscard]] Status save_checkpoint(const luisa::filesystem::path &dir,
                                         const DatasetCursor *cursor = nullptr,
                                         float last_loss = 0.0f) const;
    [[nodiscard]] Status load_checkpoint(const luisa::filesystem::path &dir,
                                         DatasetCursor *cursor_out = nullptr,
                                         float *last_loss_out = nullptr);

    [[nodiscard]] ParameterRegistry &parameters() noexcept;
    [[nodiscard]] const ParameterRegistry &parameters() const noexcept;
    [[nodiscard]] const TrainingConfig &config() const noexcept;
    [[nodiscard]] const Qwen35Geometry &geometry() const noexcept;
    [[nodiscard]] LrScheduler &scheduler() noexcept;
    [[nodiscard]] uint64_t global_step() const noexcept;
    void set_global_step(uint64_t step) noexcept;

#if QWEN_TRAIN_ENABLE_PROFILE
    [[nodiscard]] ProfileContext &profiler() noexcept;
#endif

private:
    struct Impl;
    Trainer() noexcept = default;

    luisa::unique_ptr<Impl> _impl;
    QWEN_PROF_DECLARE_CTX(_prof);
};

}// namespace luisa::qwen::train
