#pragma once
// Image operators on LuisaCompute. An image is a row-major buffer of float4:
// linear RGB premultiplied by alpha. A run executes a list of steps on one stream
// and leaves the requested step in device memory.

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

namespace luisa_compositing {

enum class ImageOp : uint32_t {
    Upload, Constant, Merge, Grade, Transform, Roto, Blur, Sharpen, Morphology,
    Shuffle, Copy, STMap,
    AffineTransform,// produced by transform concatenation: two rows of an inverse affine map
    CellularPattern, FractalNoise, NoiseWarp
};

// One kernel dispatch (or upload). Inputs are indices of earlier steps.
// The meaning of p and q depends on the operator; graph.cpp fills them in.
struct ImageStep {
    ImageOp op{};
    int width{};
    int height{};
    int input_a{-1};
    int input_b{-1};
    std::array<float, 4> p{};
    std::array<float, 4> q{};
    std::shared_ptr<const std::vector<float>> pixels;// Upload only
};

struct GpuImage {
    luisa::compute::Buffer<luisa::float4> pixels;// may be larger than width * height
    int width{};
    int height{};
};

// Collapses chains of same-size Transform steps into one resample and drops the
// steps that nothing needs any more. Returns the new index of `target`.
int concatenate_transforms(std::vector<ImageStep> &steps, int target);

class Compositor {
public:
    Compositor(luisa::compute::Device &device, luisa::compute::Stream &stream);
    ~Compositor();

    // Executes `steps` up to `target`. Intermediate images stay on the device and
    // their buffers are reused after the last consumer. Returns false and sets `error`.
    [[nodiscard]] bool run(std::vector<ImageStep> steps, int target, GpuImage &output, std::string &error);
    void download(const GpuImage &image, std::vector<float> &rgba);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}// namespace luisa_compositing
