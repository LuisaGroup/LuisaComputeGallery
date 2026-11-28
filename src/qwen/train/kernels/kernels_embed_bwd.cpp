#include "train/kernels/kernels_embed_bwd.h"

#include "train/kernels/common.h"

namespace luisa::qwen::train::kernels {

using namespace luisa::compute;
namespace {
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kRadixBuckets = 16u;
}

TrainEmbedFwdKernel make_embed_f32_fwd_kernel() noexcept {
    TrainEmbedFwdKernel kernel = [](BufferFloat table, BufferInt ids, BufferFloat out,
                                    Var<uint> tokens, Var<uint> hidden,
                                    Var<uint> vocab_offset, Var<uint> vocab_count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_embed_f32_fwd_shard");
        const auto id = detail::linear_id();
        $if (id < tokens * hidden & hidden > 0u) {
            const auto t = id / hidden;
            const auto h = id % hidden;
            const auto token = ids.read(t);
            $if (token >= 0) {
                const auto key = cast<uint>(token);
                $if (key >= vocab_offset & key < vocab_offset + vocab_count) {
                    out.write(id, table.read((key - vocab_offset) * hidden + h));
                };
            };
        };
    };
    return kernel;
}

TrainEmbedBf16FwdKernel make_embed_bf16_fwd_kernel() noexcept {
    TrainEmbedBf16FwdKernel kernel = [](BufferUInt table_bf16, BufferInt ids, BufferFloat out,
                                        Var<uint> tokens, Var<uint> hidden,
                                        Var<uint> vocab_offset, Var<uint> vocab_count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_embed_bf16_fwd_shard");
        const auto id = detail::linear_id();
        $if (id < tokens * hidden & hidden > 0u) {
            const auto t = id / hidden;
            const auto h = id % hidden;
            const auto token = ids.read(t);
            $if (token >= 0) {
                const auto key = cast<uint>(token);
                $if (key >= vocab_offset & key < vocab_offset + vocab_count) {
                    out.write(id, detail::bf16_at(table_bf16, (key - vocab_offset) * hidden + h));
                };
            };
        };
    };
    return kernel;
}

TrainEmbedInitPairsKernel make_embed_init_pairs_kernel() noexcept {
    TrainEmbedInitPairsKernel kernel = [](BufferInt ids, BufferUInt keys, BufferUInt vals,
                                          Var<uint> count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_embed_init_pairs");
        const auto id = detail::linear_id();
        $if (id < count) {
            keys.write(id, cast<uint>(ids.read(id)));
            vals.write(id, id);
        };
    };
    return kernel;
}

TrainEmbedRadixHistogramKernel make_embed_radix_histogram_kernel() noexcept {
    TrainEmbedRadixHistogramKernel kernel = [](BufferUInt keys, BufferUInt hist,
                                               Var<uint> count, Var<uint> num_blocks,
                                               Var<uint> shift) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_embed_radix_histogram");
        const auto block = detail::linear_id() / kThreads;
        const auto bucket = thread_x();
        $if (block < num_blocks & bucket < kRadixBuckets) {
            const auto begin = block * kThreads;
            const auto end = min(count, begin + kThreads);
            Var<uint> n = def(0u);
            $for (i, begin, end) {
                const auto b = (keys.read(i) >> shift) & 15u;
                $if (b == bucket) { n += 1u; };
            };
            hist.write(block * kRadixBuckets + bucket, n);
        };
    };
    return kernel;
}

TrainEmbedRadixScanKernel make_embed_radix_scan_kernel() noexcept {
    TrainEmbedRadixScanKernel kernel = [](BufferUInt hist, BufferUInt prefix,
                                          Var<uint> num_blocks) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_embed_radix_exclusive_scan");
        // Bucket-major scan, block-minor within each bucket. One lane gives a
        // deterministic exclusive scan without atomics or a device-wide sync.
        $if (detail::linear_id() == 0u) {
            Var<uint> running = def(0u);
            for (uint32_t bucket = 0u; bucket < kRadixBuckets; ++bucket) {
                $for (block, num_blocks) {
                    const auto index = block * kRadixBuckets + bucket;
                    prefix.write(index, running);
                    running += hist.read(index);
                };
            };
        };
    };
    return kernel;
}

TrainEmbedRadixScatterKernel make_embed_radix_scatter_kernel() noexcept {
    TrainEmbedRadixScatterKernel kernel = [](BufferUInt keys, BufferUInt vals,
                                             BufferUInt prefix, BufferUInt out_keys,
                                             BufferUInt out_vals, Var<uint> count,
                                             Var<uint> num_blocks, Var<uint> shift) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_embed_radix_stable_scatter");
        const auto id = detail::linear_id();
        $if (id < count & num_blocks > 0u) {
            const auto block = id / kThreads;
            const auto bucket = (keys.read(id) >> shift) & 15u;
            Var<uint> rank = def(0u);
            $for (i, block * kThreads, id) {
                const auto b = (keys.read(i) >> shift) & 15u;
                $if (b == bucket) { rank += 1u; };
            };
            const auto dst = prefix.read(block * kRadixBuckets + bucket) + rank;
            out_keys.write(dst, keys.read(id));
            out_vals.write(dst, vals.read(id));
        };
    };
    return kernel;
}

TrainEmbedFindSegmentsKernel make_embed_find_segments_kernel() noexcept {
    TrainEmbedFindSegmentsKernel kernel = [](BufferUInt sorted_keys, BufferUInt seg_starts,
                                             BufferUInt seg_ends, BufferUInt seg_tokens,
                                             BufferUInt seg_ids, BufferUInt num_segments,
                                             Var<uint> count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_embed_find_segments");
        $if (detail::linear_id() == 0u) {
            Var<uint> segments = def(0u);
            $for (i, count) {
                Var<uint> head = def(0u);
                $if (i == 0u) { head = 1u; };
                $if (i > 0u) { head = ite(sorted_keys.read(i) != sorted_keys.read(i - 1u), 1u, 0u); };
                $if (head != 0u) {
                    $if (i > 0u) { seg_ends.write(segments - 1u, i); };
                    seg_starts.write(segments, i);
                    seg_tokens.write(segments, sorted_keys.read(i));
                    segments += 1u;
                };
                seg_ids.write(i, segments - 1u);
            };
            $if (count > 0u) { seg_ends.write(segments - 1u, count); };
            num_segments.write(0u, segments);
        };
    };
    return kernel;
}

TrainEmbedSegmentedScatterAddKernel make_embed_segmented_scatter_add_kernel() noexcept {
    TrainEmbedSegmentedScatterAddKernel kernel = [](BufferUInt sorted_vals,
                                                    BufferUInt seg_starts, BufferUInt seg_ends,
                                                    BufferUInt seg_tokens, BufferUInt num_segments,
                                                    BufferFloat dout, BufferFloat dW_shard,
                                                    Var<uint> segment_capacity, Var<uint> hidden,
                                                    Var<uint> vocab_offset, Var<uint> vocab_count,
                                                    Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_embed_segmented_scatter_add");
        const auto id = detail::linear_id();
        $if (id < segment_capacity * hidden & hidden > 0u) {
            const auto segment = id / hidden;
            const auto h = id % hidden;
            $if (segment < num_segments.read(0u)) {
                const auto token = seg_tokens.read(segment);
                $if (token >= vocab_offset & token < vocab_offset + vocab_count) {
                    Var<float> sum = def(0.0f);
                    $for (p, seg_starts.read(segment), seg_ends.read(segment)) {
                        sum += dout.read(sorted_vals.read(p) * hidden + h);
                    };
                    const auto dst = (token - vocab_offset) * hidden + h;
                    $if (accumulate != 0u) { sum += dW_shard.read(dst); };
                    dW_shard.write(dst, sum);
                };
            };
        };
    };
    return kernel;
}

}// namespace luisa::qwen::train::kernels
