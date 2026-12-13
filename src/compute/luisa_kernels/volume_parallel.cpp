#include "luisa_kernels/volume_parallel.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

#include <luisa/luisa-compute.h>

namespace luisa_kernels {
namespace lc = luisa::compute;

namespace {

using UIntBuffer = lc::Buffer<uint32_t>;
using UIntView = lc::BufferView<uint32_t>;
constexpr uint32_t chunk = ParallelPrimitives::chunk;
constexpr uint32_t radix_bits = 4u;
constexpr uint32_t radix = 1u << radix_bits;   // 16 个桶：每个线程的计数放得进局部数组
constexpr uint32_t max_elements = 1u << 30;    // 下标运算留出余量，不会在 uint32 里溢出

uint32_t chunks_of(uint32_t n) { return (n + chunk - 1u) / chunk; }

// 暂存缓冲的槽位：0..63 给前缀和的各层，后面的给排序。
enum Slot : uint32_t {
    scan_level = 0u,
    sort_keys = 100u,
    sort_values,
    sort_counts,
    sort_offsets,
    sort_total,
    compact_ones,
    compact_offsets,
};

}  // namespace

struct ParallelPrimitives::Impl {
    lc::Device &device;
    std::unordered_map<uint32_t, UIntBuffer> scratch;

    // 线程 t 求第 t 段（chunk 个元素）的和。
    lc::Shader1D<UIntBuffer, UIntBuffer, uint32_t> chunk_sum;
    // 单线程：n <= chunk 个元素的排他前缀和，总和写进 total[0]。
    lc::Shader1D<UIntBuffer, UIntBuffer, UIntBuffer, uint32_t> serial_scan;
    // 线程 t 从 offsets[t] 起把第 t 段重新累加一遍。
    lc::Shader1D<UIntBuffer, UIntBuffer, UIntBuffer, uint32_t> chunk_scan;
    // ones[i] = flags[i] != 0 ? 1 : 0。
    lc::Shader1D<UIntBuffer, UIntBuffer> flags_to_ones;
    // flags[i] != 0 时 indices[offsets[i]] = i。
    lc::Shader1D<UIntBuffer, UIntBuffer, UIntBuffer, uint32_t> scatter_flags;
    // 线程 t 数第 t 段里每个桶的键数，按"桶 × 段数 + 段号"存，桶在外层保证排序稳定。
    lc::Shader1D<UIntBuffer, UIntBuffer, uint32_t, uint32_t, uint32_t, uint32_t> digit_count;
    // 线程 t 按原顺序把第 t 段的键值写到各桶的位置。
    lc::Shader1D<UIntBuffer, UIntBuffer, UIntBuffer, UIntBuffer, UIntBuffer, uint32_t, uint32_t, uint32_t,
                 uint32_t>
        digit_scatter;

    explicit Impl(lc::Device &d) : device{d} {
        lc::Kernel1D sum_kernel = [](lc::BufferUInt in, lc::BufferUInt sums, lc::UInt n) {
            lc::UInt t = lc::dispatch_id().x;
            lc::UInt begin = t * chunk;
            lc::UInt end = lc::min(begin + chunk, n);
            lc::UInt s = 0u;
            $for (j, begin, end) { s += in.read(j); };
            sums.write(t, s);
        };
        chunk_sum = device.compile(sum_kernel);

        lc::Kernel1D serial_kernel = [](lc::BufferUInt in, lc::BufferUInt out, lc::BufferUInt total, lc::UInt n) {
            lc::UInt run = 0u;
            $for (j, n) {
                lc::UInt v = in.read(j);
                out.write(j, run);
                run += v;
            };
            total.write(0u, run);
        };
        serial_scan = device.compile(serial_kernel);

        lc::Kernel1D rescan_kernel = [](lc::BufferUInt in, lc::BufferUInt out, lc::BufferUInt offsets, lc::UInt n) {
            lc::UInt t = lc::dispatch_id().x;
            lc::UInt begin = t * chunk;
            lc::UInt end = lc::min(begin + chunk, n);
            lc::UInt run = offsets.read(t);
            $for (j, begin, end) {
                lc::UInt v = in.read(j);
                out.write(j, run);
                run += v;
            };
        };
        chunk_scan = device.compile(rescan_kernel);

        lc::Kernel1D ones_kernel = [](lc::BufferUInt flags, lc::BufferUInt ones) {
            lc::UInt i = lc::dispatch_id().x;
            ones.write(i, lc::select(0u, 1u, flags.read(i) != 0u));
        };
        flags_to_ones = device.compile(ones_kernel);

        lc::Kernel1D scatter_kernel = [](lc::BufferUInt flags, lc::BufferUInt offsets, lc::BufferUInt indices,
                                         lc::UInt n) {
            lc::UInt i = lc::dispatch_id().x;
            $if (flags.read(i) != 0u) { indices.write(offsets.read(i), i); };
        };
        scatter_flags = device.compile(scatter_kernel);

        // mask 是这一轮要比较的位：最后一轮可能不足 4 位（key_bits 不是 4 的倍数）。
        lc::Kernel1D count_kernel = [](lc::BufferUInt keys, lc::BufferUInt counts, lc::UInt n, lc::UInt shift,
                                       lc::UInt mask, lc::UInt chunks) {
            lc::UInt t = lc::dispatch_id().x;
            lc::UInt begin = t * chunk;
            lc::UInt end = lc::min(begin + chunk, n);
            lc::ArrayUInt<radix> c;
            for (uint32_t d = 0u; d < radix; ++d) { c[d] = 0u; }
            $for (j, begin, end) {
                lc::UInt d = (keys.read(j) >> shift) & mask;
                c[d] = c[d] + 1u;
            };
            for (uint32_t d = 0u; d < radix; ++d) { counts.write(d * chunks + t, c[d]); }
        };
        digit_count = device.compile(count_kernel);

        lc::Kernel1D place_kernel = [](lc::BufferUInt keys, lc::BufferUInt values, lc::BufferUInt offsets,
                                       lc::BufferUInt keys_out, lc::BufferUInt values_out, lc::UInt n,
                                       lc::UInt shift, lc::UInt mask, lc::UInt chunks) {
            lc::UInt t = lc::dispatch_id().x;
            lc::UInt begin = t * chunk;
            lc::UInt end = lc::min(begin + chunk, n);
            lc::ArrayUInt<radix> next;
            for (uint32_t d = 0u; d < radix; ++d) { next[d] = offsets.read(d * chunks + t); }
            $for (j, begin, end) {
                lc::UInt key = keys.read(j);
                lc::UInt d = (key >> shift) & mask;
                lc::UInt dst = next[d];
                keys_out.write(dst, key);
                values_out.write(dst, values.read(j));
                next[d] = dst + 1u;
            };
        };
        digit_scatter = device.compile(place_kernel);
    }

    // 槽位里至少 size 个元素的暂存缓冲。要换更大的缓冲时先等流上的命令做完，旧缓冲才能释放。
    UIntView buffer(lc::Stream &stream, uint32_t slot, uint32_t size) {
        size = std::max(size, 1u);
        auto it = scratch.find(slot);
        if (it == scratch.end() || it->second.size() < size) {
            if (it != scratch.end()) stream << lc::synchronize();
            scratch.insert_or_assign(slot, device.create_buffer<uint32_t>(size));
            it = scratch.find(slot);
        }
        return it->second.view(0, size);
    }

    void scan(lc::Stream &stream, UIntView in, UIntView out, UIntView total, uint32_t n, uint32_t level) {
        if (n <= chunk) {
            stream << serial_scan(in, out, total, n).dispatch(1u);
            return;
        }
        if (level >= 30u) throw std::logic_error("prefix sum recursion too deep");
        const uint32_t m = chunks_of(n);
        auto sums = buffer(stream, scan_level + 2u * level, m);
        auto offsets = buffer(stream, scan_level + 2u * level + 1u, m);
        stream << chunk_sum(in, sums, n).dispatch(m);
        scan(stream, sums, offsets, total, m, level + 1u);
        stream << chunk_scan(in, out, offsets, n).dispatch(m);
    }
};

ParallelPrimitives::ParallelPrimitives(lc::Device &device) : impl_{std::make_unique<Impl>(device)} {}

ParallelPrimitives::~ParallelPrimitives() = default;

namespace {
void check_size(uint32_t n) {
    if (n > max_elements) throw std::invalid_argument("parallel primitives take at most 2^30 elements");
}
}  // namespace

void ParallelPrimitives::exclusive_scan(lc::Stream &stream, UIntView in, UIntView out, UIntView total, uint32_t n) {
    check_size(n);
    if (in.size() < n || out.size() < n || total.size() < 1u) throw std::invalid_argument("buffer too small");
    impl_->scan(stream, in, out, total, n, 0u);
}

void ParallelPrimitives::compact(lc::Stream &stream, UIntView flags, UIntView indices, UIntView count, uint32_t n) {
    check_size(n);
    if (flags.size() < n || indices.size() < n || count.size() < 1u) throw std::invalid_argument("buffer too small");
    // 先把 flags 变成 0/1 再求前缀和：flags 里可能是任意非零值。
    auto ones = impl_->buffer(stream, compact_ones, n);
    auto offsets = impl_->buffer(stream, compact_offsets, n);
    if (n > 0u) stream << impl_->flags_to_ones(flags, ones).dispatch(n);
    impl_->scan(stream, ones, offsets, count, n, 0u);
    if (n > 0u) stream << impl_->scatter_flags(flags, offsets, indices, n).dispatch(n);
}

void ParallelPrimitives::sort_pairs(lc::Stream &stream, UIntView keys, UIntView values, uint32_t n,
                                    uint32_t key_bits) {
    check_size(n);
    if (keys.size() < n || values.size() < n) throw std::invalid_argument("buffer too small");
    if (key_bits == 0u || key_bits > 32u) throw std::invalid_argument("key_bits must be 1..32");
    if (n < 2u) return;
    auto &s = *impl_;
    const uint32_t chunks = chunks_of(n);
    const uint32_t buckets = radix * chunks;
    auto keys_tmp = s.buffer(stream, sort_keys, n);
    auto values_tmp = s.buffer(stream, sort_values, n);
    auto counts = s.buffer(stream, sort_counts, buckets);
    auto offsets = s.buffer(stream, sort_offsets, buckets);
    auto total = s.buffer(stream, sort_total, 1u);
    UIntView src_k = keys, src_v = values, dst_k = keys_tmp, dst_v = values_tmp;
    const uint32_t passes = (key_bits + radix_bits - 1u) / radix_bits;
    for (uint32_t pass = 0u; pass < passes; ++pass) {
        const uint32_t shift = pass * radix_bits;
        const uint32_t mask = (1u << std::min(radix_bits, key_bits - shift)) - 1u;
        stream << s.digit_count(src_k, counts, n, shift, mask, chunks).dispatch(chunks);
        s.scan(stream, counts, offsets, total, buckets, 0u);
        stream << s.digit_scatter(src_k, src_v, offsets, dst_k, dst_v, n, shift, mask, chunks).dispatch(chunks);
        std::swap(src_k, dst_k);
        std::swap(src_v, dst_v);
    }
    if (passes % 2u == 1u) {   // 结果在暂存缓冲里，拷回去
        stream << keys.subview(0, n).copy_from(src_k) << values.subview(0, n).copy_from(src_v);
    }
}

}  // namespace luisa_kernels
