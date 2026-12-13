#pragma once
// 统一 volume 的并行原语：前缀和、压缩、基数排序（docs/volume.md 第 7、12 节）。
//
// 全部用 LuisaCompute DSL 写，同一份代码跑 CUDA 和 CPU（LC 的 fallback）后端。
// 第一版只用全局内存和普通循环：不用共享内存、块内同步和原子操作，
// 这样 CPU 后端最稳；GPU 上的访存不合并，性能留到以后优化。
//
// 改拓扑的算法（Dilate、Prune、Merge……）要在这三样之上搭；做法参照动态 NanoVDB
// 的 tools/cuda/TopologyBuilder.cuh（那边用 cub 做这三样）。这里还没有移植它的代码。

#include <cstdint>
#include <memory>

#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

namespace luisa_kernels {

class ParallelPrimitives {
public:
    // 每个线程串行处理的元素数。改它只影响性能，不影响结果。
    static constexpr uint32_t chunk = 256u;

    explicit ParallelPrimitives(luisa::compute::Device &device);
    ~ParallelPrimitives();
    ParallelPrimitives(const ParallelPrimitives &) = delete;
    ParallelPrimitives &operator=(const ParallelPrimitives &) = delete;

    // out[i] = in[0] + ... + in[i-1]（排他前缀和），total[0] = 全部之和。
    // in 和 out 不能是同一块内存；n 为 0 时 total[0] = 0。
    void exclusive_scan(luisa::compute::Stream &stream,
                        luisa::compute::BufferView<uint32_t> in,
                        luisa::compute::BufferView<uint32_t> out,
                        luisa::compute::BufferView<uint32_t> total, uint32_t n);

    // flags[i] != 0 的下标 i 按升序写进 indices 的前 count 个，count 写进 count[0]。
    void compact(luisa::compute::Stream &stream,
                 luisa::compute::BufferView<uint32_t> flags,
                 luisa::compute::BufferView<uint32_t> indices,
                 luisa::compute::BufferView<uint32_t> count, uint32_t n);

    // 按 keys 的低 key_bits 位升序稳定排序，values 跟着走。结果写回 keys / values。
    void sort_pairs(luisa::compute::Stream &stream,
                    luisa::compute::BufferView<uint32_t> keys,
                    luisa::compute::BufferView<uint32_t> values,
                    uint32_t n, uint32_t key_bits = 32u);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace luisa_kernels
