#include "../../common/headless.h"
#include <filesystem>

#include <luisa_kernels/noise_variants.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

namespace compute = luisa::compute;
namespace noise = luisa_kernels::noise;

template<noise::Basis basis, typename Point>
compute::Float fractal_sample(int mode, Point p, compute::UInt seed) {
    switch (mode) {
        case 0: return noise::fractal<basis, noise::Fractal::fbm>(p, seed, 5, 2.0f, 0.5f);
        case 1: return noise::fractal<basis, noise::Fractal::turbulence>(p, seed, 5, 2.0f, 0.5f);
        default: return noise::fractal<basis, noise::Fractal::ridged>(p, seed, 5, 2.0f, 0.5f);
    }
}

template<typename Point>
compute::Float sample(int mode, Point p, compute::UInt seed) {
    using enum noise::Basis;
    using enum noise::Metric;
    switch (mode) {
        case 0: return noise::perlin(p, seed);
        case 1: return noise::simplex(p, seed);
        case 2: return noise::value(p, seed);
        default: break;
    }
    if (mode < 12) {
        const auto group = (mode - 3) / 3;
        const auto output = (mode - 3) % 3;
        const auto pair = group == 0 ? noise::worley<euclidean>(p, seed) :
                          group == 1 ? noise::worley<manhattan>(p, seed) : noise::worley<chebyshev>(p, seed);
        if (output == 0) { return pair.x; }
        if (output == 1) { return pair.y; }
        return pair.y - pair.x;
    }
    if (mode < 21) {
        const auto group = (mode - 12) / 3;
        const auto output = (mode - 12) % 3;
        if (group == 0) { return fractal_sample<perlin>(output, p, seed); }
        if (group == 1) { return fractal_sample<simplex>(output, p, seed); }
        return fractal_sample<value>(output, p, seed);
    }
    switch (mode) {
        case 21: return compute::length(noise::curl_noise<perlin>(p, seed, 1.0f / 64.0f));
        case 22: return compute::length(noise::curl_noise<simplex>(p, seed, 1.0f / 64.0f));
        case 23: return noise::domain_warp<perlin>(p, seed, 1.25f);
        default: return noise::domain_warp<simplex>(p, seed, 1.25f);
    }
}

int main(int argc, char **argv) {
    auto options = luisa::gallery::headless::parse(argc, argv);
    if (argc != 2 || options.capture_path) {
        std::cerr << "Usage: example_luisa_noise_variants <backend> [--headless] [--output-dir DIR]\n";
        return 1;
    }
    static constexpr unsigned size = 192;
    compute::Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    auto stream = device.create_stream();
    auto buffer = device.create_buffer<compute::float2>(size * size);
    std::vector<compute::float2> pixels(size * size);
    std::filesystem::create_directories(options.output_dir);
    std::ofstream file{options.path("noise-variants.bin"), std::ios::binary};
    for (int mode = 0; mode < 25; ++mode) {
        compute::Kernel2D kernel = [mode](compute::BufferFloat2 out, compute::UInt seed) {
            const auto xy = compute::dispatch_id().xy();
            const compute::Float2 p = (compute::make_float2(xy) + 0.5f) * (6.0f / size) - 3.0f;
            out.write(xy.y * size + xy.x, compute::make_float2(
                sample(mode, p, seed), sample(mode, compute::make_float3(p, 0.375f), seed)));
        };
        auto shader = device.compile(kernel);
        stream << shader(buffer, 17u).dispatch(size, size) << buffer.copy_to(pixels.data()) << compute::synchronize();
        if (!std::all_of(pixels.begin(), pixels.end(), [](auto v) { return std::isfinite(v.x) && std::isfinite(v.y); })) {
            std::cerr << "Non-finite result in mode " << mode << '\n';
            return 1;
        }
        file.write(reinterpret_cast<const char *>(pixels.data()), pixels.size() * sizeof(pixels.front()));
    }
    return file ? 0 : 1;
}
