#pragma once
// Atomic, streamed Qwen training checkpoints. Device buffers are touched only
// after every manifest shard has passed its exact-size and FNV-1a-64 check.

#include <cstddef>
#include <cstdint>

#include <luisa/core/stl/filesystem.h>
#include <luisa/runtime/stream.h>

#include "train/dataset.h"
#include "train/trainer.h"

namespace luisa::qwen::train {

inline constexpr uint64_t kCheckpointChunkBytes = 16ull * 1024ull * 1024ull;
inline constexpr uint64_t kCheckpointShardBytes = 2ull * 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ull;
inline constexpr uint64_t kFnv1a64Prime = 1099511628211ull;

[[nodiscard]] uint64_t fnv1a64_update(uint64_t hash, luisa::span<const std::byte> data) noexcept;

// Internal stream-explicit entry points used by Trainer. Keeping the stream
// explicit avoids exposing Trainer's implementation or device ownership.
[[nodiscard]] Status save_checkpoint_stream(
    compute::Stream &stream, const Trainer &trainer,
    const luisa::filesystem::path &dir, const DatasetCursor *cursor,
    float last_loss);
[[nodiscard]] Status load_checkpoint_stream(
    compute::Stream &stream, Trainer &trainer,
    const luisa::filesystem::path &dir, DatasetCursor *cursor_out,
    float *last_loss_out);

}// namespace luisa::qwen::train
