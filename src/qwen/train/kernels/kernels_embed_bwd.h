#pragma once
// FP32 embedding gather and deterministic radix-segmented duplicate reduction.
// The sort uses eight stable 4-bit passes and no atomic operations.

#include <cstdint>

#include <luisa/dsl/syntax.h>

namespace luisa::qwen::train::kernels {

using TrainEmbedFwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<int32_t>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainEmbedBf16FwdKernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t>, compute::Buffer<int32_t>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainEmbedQuantFwdKernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<int32_t>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainEmbedInitPairsKernel = compute::Kernel2D<void(
    compute::Buffer<int32_t>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, uint32_t)>;
using TrainEmbedRadixHistogramKernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, uint32_t, uint32_t, uint32_t)>;
using TrainEmbedRadixScanKernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, uint32_t)>;
using TrainEmbedRadixScatterKernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>,
    compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, uint32_t, uint32_t, uint32_t)>;
using TrainEmbedSortAndSegmentsSingleBlockKernel = compute::Kernel2D<void(
    compute::Buffer<int32_t>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>,
    compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>,
    compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, uint32_t)>;
using TrainEmbedFindSegmentsKernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>,
    compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, uint32_t)>;
using TrainEmbedSegmentedScatterAddKernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>,
    compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;

[[nodiscard]] TrainEmbedFwdKernel make_embed_f32_fwd_kernel() noexcept;
[[nodiscard]] TrainEmbedBf16FwdKernel make_embed_bf16_fwd_kernel() noexcept;
[[nodiscard]] TrainEmbedQuantFwdKernel make_embed_q8_0_fwd_kernel() noexcept;
[[nodiscard]] TrainEmbedQuantFwdKernel make_embed_fp8_fwd_kernel() noexcept;
[[nodiscard]] TrainEmbedInitPairsKernel make_embed_init_pairs_kernel() noexcept;
[[nodiscard]] TrainEmbedRadixHistogramKernel make_embed_radix_histogram_kernel() noexcept;
[[nodiscard]] TrainEmbedRadixScanKernel make_embed_radix_scan_kernel() noexcept;
[[nodiscard]] TrainEmbedRadixScatterKernel make_embed_radix_scatter_kernel() noexcept;
[[nodiscard]] TrainEmbedFindSegmentsKernel make_embed_find_segments_kernel() noexcept;
[[nodiscard]] TrainEmbedSortAndSegmentsSingleBlockKernel make_embed_sort_and_segments_single_block_kernel() noexcept;
[[nodiscard]] TrainEmbedSegmentedScatterAddKernel make_embed_segmented_scatter_add_kernel() noexcept;

}// namespace luisa::qwen::train::kernels
