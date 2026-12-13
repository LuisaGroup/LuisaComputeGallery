#include "../../common/headless.h"

#include <luisa_kernels/volume_topology.h>
#include <luisa/runtime/context.h>

#include <iostream>
#include <vector>

namespace compute = luisa::compute;

bool check_volume(compute::Device &device, compute::Stream &stream,
                  luisa_kernels::ParallelPrimitives &primitives, bool hashed) {
    const int32_t page_lo[] = {-2, -2, -2};
    const uint32_t page_dim[] = {4, 4, 4};
    luisa_kernels::BlockVolume volume{device, primitives, page_lo, page_dim, {-1.0f}, hashed};
    const std::vector<float> points_in_block(luisa_kernels::BlockVolume::block_voxels, 2.0f);
    volume.upload(stream, {-1, 0, 0}, {points_in_block});
    const std::vector<int32_t> points = {-8, 0, 0, -1, 0, 0, 0, 0, 0};
    const std::vector<float> expected = {2.0f, 2.0f, -1.0f};
    if (volume.read(stream, 0, points) != expected ||
        volume.sample(stream, 0, {-7.5f, 0.5f, 0.5f}) != std::vector<float>{2.0f} ||
        volume.add_blocks(stream, {0, 0, 0, 0, 0, 0}) != 1 ||
        volume.prune(stream, 0.0f) != 1) {
        return false;
    }
    const std::vector<float> expected_reduction{2.0f, 2.0f, 1024.0f};
    if (volume.reduce_blocks(stream, 0) != expected_reduction) { return false; }
    const uint32_t zero = volume.add_channel(stream, 0.0f);
    const uint32_t velocity[] = {zero, zero, zero};
    volume.advect(stream, 0, velocity, 0.1f);
    return volume.read(stream, 0, points) == expected;
}

int main(int argc, char **argv) {
    const auto options = luisa::gallery::headless::parse(argc, argv);
    if (argc != 2 || options.capture_path) {
        std::cerr << "Usage: example_luisa_sparse_voxel <backend> [--headless]\n";
        return 1;
    }
    compute::Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    auto stream = device.create_stream();
    luisa_kernels::ParallelPrimitives primitives{device};
    for (const bool hashed : {false, true}) {
        if (!check_volume(device, stream, primitives, hashed)) {
            std::cerr << "BlockVolume checks failed for the "
                      << (hashed ? "hash" : "dense") << " page table\n";
            return 1;
        }
    }
}
