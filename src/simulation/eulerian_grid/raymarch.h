// Eulerian Grid Methods example -- volumetric ray marching renderer.
#pragma once

#include <cstdint>

#include <luisa/luisa-compute.h>
#include <luisa/core/stl/memory.h>

namespace eulerian {

using namespace luisa;
using namespace luisa::compute;

struct OrbitCamera {
    float yaw{2.35f};
    float pitch{0.32f};
    float distance{2.6f};
    float3 target{0.5f, 0.52f, 0.5f};
    float fov{0.72f};

    [[nodiscard]] float3 eye() const noexcept;
};

struct RayMarchParams {
    float3 eye{1.9f, 1.2f, 1.9f};
    float3 target{0.5f, 0.52f, 0.5f};
    float fov{0.72f};
    float extinction{2.4f};
    float emission{6.0f};
    float ambient{0.10f};
    float sun_intensity{2.4f};
    float3 sun_dir{0.45f, 0.80f, 0.35f};
    float exposure{1.35f};
    float detail_amp{0.55f};
    float detail_scale{6.0f};
    uint32_t march_steps{96u};
    uint32_t shadow_steps{8u};
    bool shadows{true};
    bool detail{true};
    float3 background_top{0.0008f, 0.0012f, 0.0022f};
    float3 background_bottom{0.0022f, 0.0028f, 0.0040f};
};

class RayMarchRenderer {
public:
    RayMarchRenderer(Device &device, uint2 resolution, uint32_t seed);
    ~RayMarchRenderer();
    RayMarchRenderer(RayMarchRenderer &&) noexcept;
    RayMarchRenderer &operator=(RayMarchRenderer &&) noexcept;
    RayMarchRenderer(const RayMarchRenderer &) = delete;
    RayMarchRenderer &operator=(const RayMarchRenderer &) = delete;

    [[nodiscard]] uint2 resolution() const noexcept;
    [[nodiscard]] uint32_t seed() const noexcept;

    /// Render the scalar volume into `output` (may be any resolution; the
    /// camera aspect follows output.size()).
    void render(Stream &stream, Image<float> &output,
                const Buffer<float4> &scalars, uint3 grid_dims,
                const RayMarchParams &params);

    struct Impl;

private:
    luisa::unique_ptr<Impl> _impl;
};

}// namespace eulerian
