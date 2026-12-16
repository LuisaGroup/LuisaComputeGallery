#include <luisa_compositing/compositor.h>
#include <luisa_compositing/noise_variants.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <luisa/luisa-compute.h>

namespace luisa_compositing {

namespace lc = luisa::compute;

namespace {

using ImageBuffer = lc::Buffer<lc::float4>;

lc::float4 pack(const std::array<float, 4> &v) {
    return lc::make_float4(v[0], v[1], v[2], v[3]);
}

// Output pixel centers mapped back into the original input's pixel coordinates.
struct Affine {
    double xx, xy, tx;
    double yx, yy, ty;

    static Affine inverse_transform(const ImageStep &step) {
        const double c = std::cos(static_cast<double>(step.q[2]));
        const double s = std::sin(static_cast<double>(step.q[2]));
        const double xx = c * step.p[0], xy = s * step.p[0];
        const double yx = -s * step.p[1], yy = c * step.p[1];
        return {xx, xy, step.p[2] - xx * step.q[0] - xy * step.q[1],
                yx, yy, step.p[3] - yx * step.q[0] - yy * step.q[1]};
    }

    Affine operator*(const Affine &right) const {
        return {xx * right.xx + xy * right.yx, xx * right.xy + xy * right.yy,
                xx * right.tx + xy * right.ty + tx,
                yx * right.xx + yy * right.yx, yx * right.xy + yy * right.yy,
                yx * right.tx + yy * right.ty + ty};
    }
};

} // namespace

int concatenate_transforms(std::vector<ImageStep> &steps, int target) {
    std::vector<Affine> maps(steps.size());
    std::vector<bool> transform(steps.size());
    for (size_t i = 0; i < steps.size(); ++i) {
        auto &step = steps[i];
        if (step.op != ImageOp::Transform || step.input_a < 0) continue;
        const auto input = step.input_a;
        if (steps[input].width != step.width || steps[input].height != step.height) continue;

        transform[i] = true;
        maps[i] = Affine::inverse_transform(step);
        if (!transform[input]) continue;

        const auto map = maps[input] * maps[i];
        maps[i] = map;
        step.input_a = steps[input].input_a;
        step.op = ImageOp::AffineTransform;
        step.p = {static_cast<float>(map.xx), static_cast<float>(map.xy), static_cast<float>(map.tx), 0.0f};
        step.q = {static_cast<float>(map.yx), static_cast<float>(map.yy), static_cast<float>(map.ty), 0.0f};
    }

    // Keep a chain's intermediate image only if another reachable branch uses it.
    std::vector<bool> needed(steps.size());
    needed[target] = true;
    for (size_t i = steps.size(); i-- > 0;) {
        if (!needed[i]) continue;
        for (int input : {steps[i].input_a, steps[i].input_b}) {
            if (input >= 0) needed[input] = true;
        }
    }
    std::vector<int> remap(steps.size());
    size_t count = 0;
    for (size_t i = 0; i < steps.size(); ++i) {
        if (!needed[i]) continue;
        auto &step = steps[i];
        if (step.input_a >= 0) step.input_a = remap[step.input_a];
        if (step.input_b >= 0) step.input_b = remap[step.input_b];
        remap[i] = static_cast<int>(count);
        if (i != count) steps[count] = std::move(step);
        ++count;
    }
    steps.resize(count);
    return remap[target];
}

namespace {

lc::Float4 read_clamped(lc::BufferFloat4 &image, lc::Int2 size, lc::Int2 xy) {
    auto point = lc::clamp(xy, lc::make_int2(0), size - 1);
    return image.read(lc::cast<uint32_t>(point.y * size.x + point.x));
}

lc::Float4 read_transparent(lc::BufferFloat4 &image, lc::Int2 size, lc::Int2 xy) {
    lc::Float4 color = lc::make_float4(0.0f);
    $if(lc::all(xy >= 0) & lc::all(xy < size)) {
        color = image.read(lc::cast<uint32_t>(xy.y * size.x + xy.x));
    };
    return color;
}

lc::Float4 bilinear(lc::BufferFloat4 &image, lc::Int2 size, lc::Float2 xy) {
    auto base = lc::floor(xy);
    auto sample = lc::make_int2(base);
    auto t = xy - base;
    return lc::lerp(
        lc::lerp(read_transparent(image, size, sample),
                 read_transparent(image, size, sample + lc::make_int2(1, 0)), t.x),
        lc::lerp(read_transparent(image, size, sample + lc::make_int2(0, 1)),
                 read_transparent(image, size, sample + lc::make_int2(1, 1)), t.x), t.y);
}

lc::Float3 straight(lc::Float4 color) {
    return lc::select(lc::make_float3(0.0f), color.xyz() / lc::max(color.w, 1e-8f), color.w > 1e-8f);
}

lc::Float channel(lc::Float4 color, lc::Int index) {
    lc::Float value = 0.0f;
    $switch(index) {
        $case(0) { value = color.x; };
        $case(1) { value = color.y; };
        $case(2) { value = color.z; };
        $case(3) { value = color.w; };
        $case(5) { value = 1.0f; };
    };
    return value;
}

template<noise::Basis basis>
lc::Float fractal_value(lc::Float2 point, lc::UInt seed, lc::Int octaves, lc::Float persistence,
                        lc::Bool ridged) {
    lc::Float result = 0.0f, weight = 1.0f, total = 0.0f;
    $for(i, octaves) {
        const auto key = seed + lc::cast<uint32_t>(i) * 97u;
        lc::Float sample;
        if constexpr (basis == noise::Basis::perlin) {
            sample = noise::perlin(point, key);
        } else if constexpr (basis == noise::Basis::simplex) {
            sample = 0.5f + 0.5f * noise::simplex(point, key);
        } else {
            sample = noise::value(point, key);
        }
        result += lc::select(sample, 1.0f - lc::abs(2.0f * sample - 1.0f), ridged) * weight;
        total += weight;
        point = point * 2.0f + lc::make_float2(11.3f, 5.7f);
        weight *= persistence;
    };
    return result / total;
}

template<noise::Basis basis>
lc::Float noise_variant(lc::Float2 point, lc::UInt seed, lc::Int octaves,
                        lc::Float persistence, int shape) {
    switch (shape) {
        case 2: return 0.5f + 0.5f * noise::detail::signed_sample<basis>(point, seed);
        case 3: return 0.5f + 0.5f * noise::fractal<basis, noise::Fractal::fbm>(point, seed, octaves, 2.0f, persistence);
        case 4: return noise::fractal<basis, noise::Fractal::turbulence>(point, seed, octaves, 2.0f, persistence);
        case 5: return noise::fractal<basis, noise::Fractal::ridged>(point, seed, octaves, 2.0f, persistence);
        case 6: return lc::length(noise::curl_noise<basis>(point, seed, 1.0f / 64.0f));
        case 7: return 0.5f + 0.5f * noise::domain_warp<basis>(point, seed, 1.25f);
        default: return fractal_value<basis>(point, seed, octaves, persistence, shape == 1);
    }
}

lc::Float noise_variant(lc::Float2 point, lc::UInt seed, lc::Int octaves,
                        lc::Float persistence, int shape, int basis) {
    switch (basis) {
        case 1: return noise_variant<noise::Basis::simplex>(point, seed, octaves, persistence, shape);
        case 2: return noise_variant<noise::Basis::value>(point, seed, octaves, persistence, shape);
        default: return noise_variant<noise::Basis::perlin>(point, seed, octaves, persistence, shape);
    }
}

template<noise::Basis basis>
lc::Float2 warp_channels(lc::Float2 point, lc::UInt seed, lc::Int octaves, lc::Float persistence) {
    return lc::make_float2(fractal_value<basis>(point, seed, octaves, persistence, false),
                           fractal_value<basis>(point, seed + 911u, octaves, persistence, false));
}

} // namespace

struct Compositor::Impl {
    lc::Device &device;
    lc::Stream &stream;
    using Shader = lc::Shader2D<ImageBuffer, ImageBuffer, ImageBuffer,
                                lc::int2, lc::int2, lc::int2, lc::float4, lc::float4>;
    std::map<std::tuple<ImageOp, int, int, bool>, Shader> shaders;

    const Shader &shader(const ImageStep &step) {
        const auto op = step.op;
        const bool fractal = op == ImageOp::FractalNoise;
        const int shape = fractal && step.q[1] >= 0.0f && step.q[1] <= 7.0f ? static_cast<int>(step.q[1]) : 0;
        const int basis = fractal && step.q[3] >= 0.0f && step.q[3] <= 2.0f ? static_cast<int>(step.q[3]) : 0;
        const bool vector = fractal && step.q[2] > 0.5f;
        const auto key = std::tuple{op, shape, basis, vector};
        if (const auto cached = shaders.find(key); cached != shaders.end()) {
            return cached->second;
        }
        lc::Kernel2D kernel = [op, shape, basis, vector](lc::BufferFloat4 a, lc::BufferFloat4 b, lc::BufferFloat4 out,
                                  lc::Int2 a_size, lc::Int2 b_size, lc::Int2 size,
                                  lc::Float4 p, lc::Float4 q) {
            auto xy = lc::make_int2(lc::dispatch_id().xy());
            auto point = lc::make_float2(xy);
            lc::Float4 result = lc::make_float4(0.0f);
            switch (op) {
                case ImageOp::Constant:
                    result = lc::make_float4(p.xyz() * p.w, p.w);
                    break;
                case ImageOp::Merge: {
                    auto fg = read_transparent(a, a_size, xy);
                    auto bg = read_transparent(b, b_size, xy);
                    auto over = fg + bg * (1.0f - fg.w);
                    lc::Float4 merged = over;
                    $switch(lc::cast<int>(p.x)) {
                        $case(1) { merged = bg + fg * (1.0f - bg.w); };
                        $case(2) { merged = lc::make_float4((fg + bg).xyz(), lc::min(fg.w + bg.w, 1.0f)); };
                        $case(3) { merged = lc::make_float4((bg - fg).xyz(), bg.w); };
                        $case(4) {
                            merged = lc::make_float4(fg.xyz() * bg.xyz() + fg.xyz() * (1.0f - bg.w)
                                                    + bg.xyz() * (1.0f - fg.w), over.w);
                        };
                        $case(5) { merged = lc::make_float4((fg + bg - fg * bg).xyz(), over.w); };
                        $case(6) { merged = bg * fg.w; };
                    };
                    result = lc::lerp(bg, merged, p.y);
                    break;
                }
                case ImageOp::Grade: {
                    auto src = read_clamped(a, a_size, xy);
                    auto rgb = straight(src) * p.xyz() * lc::exp2(q.x) + p.w;
                    lc::Float luma = lc::dot(rgb, lc::make_float3(0.2126f, 0.7152f, 0.0722f));
                    rgb = lc::lerp(lc::make_float3(luma), rgb, q.z);
                    rgb = lc::select(-lc::pow(lc::abs(rgb), 1.0f / q.y),
                                     lc::pow(lc::abs(rgb), 1.0f / q.y), rgb >= 0.0f);
                    result = lc::make_float4(rgb * src.w, src.w);
                    break;
                }
                case ImageOp::Transform: {
                    auto delta = point - q.xy();
                    auto angle = q.z;
                    auto rotated = lc::make_float2(lc::cos(angle) * delta.x + lc::sin(angle) * delta.y,
                                                   -lc::sin(angle) * delta.x + lc::cos(angle) * delta.y);
                    result = bilinear(a, a_size, rotated * p.xy() + p.zw());
                    break;
                }
                case ImageOp::AffineTransform: {
                    const auto sample = lc::make_float2(lc::dot(p.xy(), point) + p.z,
                                                        lc::dot(q.xy(), point) + q.z);
                    $if(lc::all(sample > -1.0f) & lc::all(sample < lc::make_float2(a_size))) {
                        result = bilinear(a, a_size, sample);
                    };
                    break;
                }
                case ImageOp::Roto: {
                    auto uv = (point + 0.5f) / lc::make_float2(size);
                    auto delta = lc::abs((uv - p.xy()) / p.zw());
                    auto distance = lc::select(lc::length(delta), lc::max(delta.x, delta.y), q.x > 0.5f);
                    auto coverage = 1.0f - lc::smoothstep(1.0f - q.y, 1.0f + lc::max(q.y, 1e-6f), distance);
                    auto alpha = lc::select(coverage, 1.0f - coverage, q.z > 0.5f);
                    result = lc::make_float4(alpha);
                    break;
                }
                case ImageOp::Blur:
                case ImageOp::Morphology: {
                    auto radius = lc::cast<int>(p.x);
                    auto direction = lc::make_int2(lc::cast<int>(p.y), lc::cast<int>(p.z));
                    if (op == ImageOp::Blur) {
                        lc::Float weights = 0.0f;
                        auto sigma = lc::max(p.x * 0.5f, 0.25f);
                        $for(i, -radius, radius + 1) {
                            auto d = lc::cast<float>(i) / sigma;
                            auto w = lc::exp(-0.5f * d * d);
                            result += read_clamped(a, a_size, xy + direction * i) * w;
                            weights += w;
                        };
                        result /= weights;
                    } else {
                        result = read_clamped(a, a_size, xy);
                        $for(i, -radius, radius + 1) {
                            auto sample = read_clamped(a, a_size, xy + direction * i);
                            $if(lc::select(sample.w > result.w, sample.w < result.w, p.w > 0.5f)) {
                                result = sample;
                            };
                        };
                    }
                    break;
                }
                case ImageOp::Sharpen: {
                    auto src = read_clamped(a, a_size, xy);
                    auto blurred = read_clamped(b, b_size, xy);
                    result = lc::make_float4((straight(src) + p.x * (straight(src) - straight(blurred))) * src.w, src.w);
                    break;
                }
                case ImageOp::Shuffle: {
                    auto src = read_clamped(a, a_size, xy);
                    auto rgba = lc::make_float4(straight(src), src.w);
                    auto alpha = lc::clamp(channel(rgba, lc::cast<int>(p.w)), 0.0f, 1.0f);
                    result = lc::make_float4(lc::make_float3(channel(rgba, lc::cast<int>(p.x)),
                                                             channel(rgba, lc::cast<int>(p.y)),
                                                             channel(rgba, lc::cast<int>(p.z))) * alpha, alpha);
                    break;
                }
                case ImageOp::Copy: {
                    auto dst = read_clamped(a, a_size, xy);
                    auto src = read_transparent(b, b_size, xy);
                    auto rgba = lc::make_float4(straight(dst), dst.w);
                    auto value = channel(lc::make_float4(straight(src), src.w), lc::cast<int>(p.x));
                    $switch(lc::cast<int>(p.y)) {
                        $case(0) { rgba.x = value; };
                        $case(1) { rgba.y = value; };
                        $case(2) { rgba.z = value; };
                        $case(3) { rgba.w = lc::clamp(value, 0.0f, 1.0f); };
                    };
                    result = lc::make_float4(rgba.xyz() * rgba.w, rgba.w);
                    break;
                }
                case ImageOp::STMap: {
                    auto uv = straight(read_clamped(b, b_size, xy)).xy();
                    result = bilinear(a, a_size, uv * lc::make_float2(a_size) - 0.5f);
                    break;
                }
                case ImageOp::CellularPattern: {
                    // Octaves sum the pattern at doubling cell counts, like fBm.
                    auto uv = (point + 0.5f) / lc::cast<float>(size.x) * p.x;
                    lc::Float total = 0.0f, weight = 1.0f;
                    $for(octave, lc::max(lc::cast<int>(q.y), 1)) {
                        const auto seed = lc::cast<uint32_t>(p.y) + lc::cast<uint32_t>(octave) * 97u;
                        lc::Float pattern;
                        $if ((q.w > 0.5f & q.x != 2.0f) | q.x == 3.0f) {
                            lc::Float2 pair;
                            $switch(lc::cast<int>(q.w)) {
                                $case(1) { pair = noise::worley<noise::Metric::manhattan>(uv, seed, p.z); };
                                $case(2) { pair = noise::worley<noise::Metric::chebyshev>(uv, seed, p.z); };
                                $default { pair = noise::worley(uv, seed, p.z); };
                            };
                            pattern = lc::select(pair.x, pair.y - pair.x, q.x == 1.0f);
                            pattern = lc::select(pattern, pair.y, q.x == 3.0f);
                        } $else {
                            const auto cell = lc::make_int2(lc::floor(uv));
                            lc::Float nearest = 10.0f, second = 10.0f, radius = 0.4f;
                            for (int y_offset = -1; y_offset <= 1; ++y_offset) {
                                for (int x_offset = -1; x_offset <= 1; ++x_offset) {
                                    const auto site = cell + lc::make_int2(x_offset, y_offset);
                                    const auto random = noise::cellular_jitter(site, seed);
                                    const auto center = lc::make_float2(site) + 0.5f + (random - 0.5f) * p.z;
                                    const auto diff = uv - center;
                                    const auto distance_sq = lc::dot(diff, diff);
                                    $if(distance_sq < nearest) {
                                        second = nearest;
                                        nearest = distance_sq;
                                        radius = lc::lerp(0.22f, 0.49f, noise::lattice_random(site, seed + 83u));
                                    }
                                    $else { second = lc::min(second, distance_sq); };
                                }
                            }
                            const auto distance = lc::sqrt(nearest);
                            pattern = distance;
                            $if(q.x > 1.5f) {
                                const auto r = distance / radius;
                                const auto rim = (r - 0.82f) * 6.0f;
                                pattern = 0.30f * lc::exp(-rim * rim) - lc::exp(-4.0f * r * r);
                            }
                            $elif(q.x > 0.5f) { pattern = lc::sqrt(second) - distance; };
                        };
                        total += pattern * weight;
                        weight *= q.z;
                        uv = uv * 2.0f + lc::make_float2(11.3f, 5.7f);
                    };
                    result = lc::make_float4(lc::make_float3(total * p.w), 1.0f);
                    break;
                }
                case ImageOp::FractalNoise: {
                    const auto uv = (point + 0.5f) / lc::cast<float>(size.x) * p.x;
                    const auto seed = lc::cast<uint32_t>(q.x);
                    const auto octaves = lc::cast<int>(p.y);
                    const auto red = noise_variant(uv, seed, octaves, p.z, shape, basis);
                    const auto green = vector ? noise_variant(uv, seed + 911u, octaves, p.z, shape, basis) : red;
                    result = lc::make_float4(lc::make_float3(red, green, red) * p.w, 1.0f);
                    break;
                }
                case ImageOp::NoiseWarp: {
                    const auto last = lc::make_float2(size - 1);
                    lc::Float2 vector;
                    $if(q.y > 0.5f) {
                        // Built-in multi-scale map: two decorrelated fractal channels.
                        const auto uv = (point + 0.5f) / lc::cast<float>(size.x) * p.y;
                        const auto seed = lc::cast<uint32_t>(q.x);
                        const auto octaves = lc::cast<int>(p.z);
                        $if (q.z > 0.5f) {
                            vector = warp_channels<noise::Basis::simplex>(uv, seed, octaves, p.w);
                        } $else {
                            vector = warp_channels<noise::Basis::perlin>(uv, seed, octaves, p.w);
                        };
                    }
                    $else {
                        const auto map_last = lc::make_float2(b_size - 1);
                        vector = straight(bilinear(b, b_size, point / lc::max(last, lc::make_float2(1.0f))
                                                                  * map_last)).xy();
                    };
                    const auto sample = lc::clamp(point + (vector - 0.5f) * (2.0f * p.x),
                                                  lc::make_float2(0.0f), last);
                    result = bilinear(a, a_size, sample);
                    break;
                }
                case ImageOp::Upload:
                    break;
            }
            out.write(lc::cast<uint32_t>(xy.y * size.x + xy.x), result);
        };
        return shaders.emplace(key, device.compile(kernel)).first->second;
    }
};

Compositor::Compositor(lc::Device &device, lc::Stream &stream)
    : impl_(std::make_unique<Impl>(device, stream)) {}

Compositor::~Compositor() = default;

bool Compositor::run(std::vector<ImageStep> steps, int target, GpuImage &output, std::string &error) {
    if (target < 0 || target >= static_cast<int>(steps.size())) {
        error = "No image to evaluate";
        return false;
    }
    target = concatenate_transforms(steps, target);
    auto &device = impl_->device;
    auto &stream = impl_->stream;
    struct Slot {
        size_t capacity;
        size_t last_use;
    };
    const auto pixel_count = [&](size_t i) {
        return static_cast<size_t>(steps[i].width) * steps[i].height;
    };
    std::vector<size_t> last_use;
    last_use.reserve(steps.size());
    for (size_t i = 0; i < steps.size(); ++i) last_use.push_back(i);
    for (size_t i = 0; i < steps.size(); ++i) {
        for (int input : {steps[i].input_a, steps[i].input_b}) {
            if (input >= 0) last_use[input] = i;
        }
    }
    last_use[target] = steps.size();

    // Commands share one ordered stream. Reuse a buffer only after its last consumer.
    std::vector<Slot> slots;
    std::vector<size_t> allocation;
    allocation.reserve(steps.size());
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto count = pixel_count(i);
        size_t slot = slots.size();
        size_t best_growth = count;
        for (size_t candidate = 0; candidate < slots.size(); ++candidate) {
            const auto &available = slots[candidate];
            const auto growth = count - std::min(count, available.capacity);
            if (available.last_use < i && growth < best_growth) {
                best_growth = growth;
                slot = candidate;
            }
        }
        if (slot == slots.size()) slots.push_back({count, last_use[i]});
        else slots[slot] = {std::max(count, slots[slot].capacity), last_use[i]};
        allocation.push_back(slot);
    }
    size_t total_pixels = 0;
    for (const auto &slot : slots) total_pixels += slot.capacity;
    if (total_pixels > 67'108'864) {
        error = "The graph needs more than 1 GiB of working image buffers";
        return false;
    }

    for (const auto &step : steps) {
        if (step.op != ImageOp::Upload) impl_->shader(step);
    }
    std::vector<ImageBuffer> buffers;
    buffers.reserve(slots.size());
    // A valid placeholder for unused shader arguments. Kernels never sample it.
    auto empty = device.create_buffer<lc::float4>(1);
    for (const auto &slot : slots) {
        buffers.push_back(device.create_buffer<lc::float4>(slot.capacity));
    }
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto &step = steps[i];
        auto &out = buffers[allocation[i]];
        if (step.op == ImageOp::Upload) {
            stream << out.view(0, pixel_count(i)).copy_from(step.pixels->data());
            continue;
        }
        const auto &a = step.input_a < 0 ? empty : buffers[allocation[step.input_a]];
        const auto &b = step.input_b < 0 ? empty : buffers[allocation[step.input_b]];
        auto extent = [&](int index) {
            if (index < 0) return lc::make_int2(0);
            return lc::make_int2(steps[index].width, steps[index].height);
        };
        stream << impl_->shader(step)(a, b, out, extent(step.input_a), extent(step.input_b),
                                        extent(static_cast<int>(i)), pack(step.p), pack(step.q))
                      .dispatch(step.width, step.height);
    }
    // The other buffers are released on return, so the work must have finished.
    stream << lc::synchronize();
    output.pixels = std::move(buffers[allocation[target]]);
    output.width = steps[target].width;
    output.height = steps[target].height;
    return true;
}

void Compositor::download(const GpuImage &image, std::vector<float> &rgba) {
    const auto count = static_cast<size_t>(image.width) * image.height;
    rgba.resize(count * 4);
    impl_->stream << image.pixels.view(0, count).copy_to(rgba.data()) << lc::synchronize();
}

}// namespace luisa_compositing
