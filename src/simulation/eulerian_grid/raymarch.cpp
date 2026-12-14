// Eulerian Grid Methods example -- volumetric ray marching renderer.
//
// Front-to-back emission-absorption integration over the [0,1]^3 volume box:
// fire blackbody ramp from temperature, smoke extinction from density, optional
// shadowed single scattering toward a directional light, deterministic
// per-pixel dithering and optional procedural 3D fBm detail.
#include "raymarch.h"

#include <cmath>

#include "common_dsl.h"

namespace eulerian {

using namespace luisa;
using namespace luisa::compute;

namespace {

[[nodiscard]] float3 host_normalize(float3 v) noexcept {
    float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len < 1e-8f) { return make_float3(0.0f, 0.0f, -1.0f); }
    return v * (1.0f / len);
}

[[nodiscard]] float3 host_cross(float3 a, float3 b) noexcept {
    return make_float3(a.y * b.z - a.z * b.y,
                       a.z * b.x - a.x * b.z,
                       a.x * b.y - a.y * b.x);
}

[[nodiscard]] auto make_render_volume_kernel() noexcept {
    auto hash2d = make_hash01();
    auto fbm = make_fbm3();
    auto fire = make_fire_ramp();
    return Kernel2D{[hash2d, fbm, fire](
                        ImageFloat out, BufferFloat4 scal, Float3 eye, Float3 forward,
                        Float3 right, Float3 up, Float tan_x, Float tan_y,
                        UInt march_steps, UInt shadow_steps, Float extinction,
                        Float emission, Float ambient, Float sun_intensity, Float3 sun_dir,
                        Float exposure, Float detail_amp, Float detail_scale, UInt flags,
                        UInt seed, Float3 bg_top, Float3 bg_bottom, UInt3 dims) noexcept {
        set_block_size(16u, 16u, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            Float ndc_x = (cast<float>(uv.x) + 0.5f) / cast<float>(size.x) * 2.0f - 1.0f;
            Float ndc_y = 1.0f - (cast<float>(uv.y) + 0.5f) / cast<float>(size.y) * 2.0f;
            Float3 ray_origin = eye;
            Float3 ray_dir = normalize(forward + right * (ndc_x * tan_x) + up * (ndc_y * tan_y));
            Float3 col = def(lerp(bg_bottom, bg_top, saturate(ndc_y * 0.5f + 0.5f)));
            auto safe_dir = [](Float d) noexcept {
                return ite(d >= 0.0f, max(d, 1e-7f), min(d, -1e-7f));
            };
            Float inv_x = 1.0f / safe_dir(ray_dir.x);
            Float inv_y = 1.0f / safe_dir(ray_dir.y);
            Float inv_z = 1.0f / safe_dir(ray_dir.z);
            Float tx0 = (0.0f - ray_origin.x) * inv_x;
            Float tx1 = (1.0f - ray_origin.x) * inv_x;
            Float ty0 = (0.0f - ray_origin.y) * inv_y;
            Float ty1 = (1.0f - ray_origin.y) * inv_y;
            Float tz0 = (0.0f - ray_origin.z) * inv_z;
            Float tz1 = (1.0f - ray_origin.z) * inv_z;
            Float3 t0 = make_float3(tx0, ty0, tz0);
            Float3 t1 = make_float3(tx1, ty1, tz1);
            Float3 tsmall = min(t0, t1);
            Float3 tbig = max(t0, t1);
            Float t_enter = max(max(tsmall.x, tsmall.y), tsmall.z);
            Float t_exit = min(min(tbig.x, tbig.y), tbig.z);
            $if (t_enter < t_exit & t_exit > 0.0f) {
                Int inx = cast<int>(dims.x) - 1;
                Int iny = cast<int>(dims.y) - 1;
                Int inz = cast<int>(dims.z) - 1;
                auto load_scal = [&](Int x, Int y, Int z) noexcept {
                    Int cx = clamp(x, 0, inx);
                    Int cy = clamp(y, 0, iny);
                    Int cz = clamp(z, 0, inz);
                    UInt id = cast<uint>(cx) +
                              dims.x * (cast<uint>(cy) + dims.y * cast<uint>(cz));
                    return scal.read(id);
                };
                auto sample_scal = [&](Float3 p) noexcept {
                    Float4 result = def(make_float4(0.0f));
                    $if (p.x >= 0.0f & p.x <= 1.0f & p.y >= 0.0f & p.y <= 1.0f &
                        p.z >= 0.0f & p.z <= 1.0f) {
                        Float gx = clamp(p.x * cast<float>(dims.x) - 0.5f, 0.0f,
                                         cast<float>(dims.x) - 1.0f);
                        Float gy = clamp(p.y * cast<float>(dims.y) - 0.5f, 0.0f,
                                         cast<float>(dims.y) - 1.0f);
                        Float gz = clamp(p.z * cast<float>(dims.z) - 0.5f, 0.0f,
                                         cast<float>(dims.z) - 1.0f);
                        Int x0 = cast<int>(floor(gx));
                        Int y0 = cast<int>(floor(gy));
                        Int z0 = cast<int>(floor(gz));
                        Int x1 = min(x0 + 1, inx);
                        Int y1 = min(y0 + 1, iny);
                        Int z1 = min(z0 + 1, inz);
                        Float fx = gx - cast<float>(x0);
                        Float fy = gy - cast<float>(y0);
                        Float fz = gz - cast<float>(z0);
                        Float4 c000 = load_scal(x0, y0, z0);
                        Float4 c100 = load_scal(x1, y0, z0);
                        Float4 c010 = load_scal(x0, y1, z0);
                        Float4 c110 = load_scal(x1, y1, z0);
                        Float4 c001 = load_scal(x0, y0, z1);
                        Float4 c101 = load_scal(x1, y0, z1);
                        Float4 c011 = load_scal(x0, y1, z1);
                        Float4 c111 = load_scal(x1, y1, z1);
                        Float4 c00 = lerp(c000, c100, fx);
                        Float4 c10 = lerp(c010, c110, fx);
                        Float4 c01 = lerp(c001, c101, fx);
                        Float4 c11 = lerp(c011, c111, fx);
                        Float4 c0 = lerp(c00, c10, fy);
                        Float4 c1 = lerp(c01, c11, fy);
                        result = lerp(c0, c1, fz);
                    };
                    return result;
                };

                Float t_start = max(t_enter, 0.0f);
                Float span = t_exit - t_start;
                Float ds = span / cast<float>(march_steps);
                Float jitter = hash2d(uv.x + seed * 131u, uv.y + seed * 17u);
                Float transmittance = def(1.0f);
                Float3 accum = def(make_float3(0.0f));
                $for (step, march_steps) {
                    Float t = t_start + (cast<float>(step) + jitter) * ds;
                    Float3 pos = ray_origin + ray_dir * t;
                    Float4 s = sample_scal(pos);
                    Float density = max(s.x, 0.0f);
                    Float temperature = max(s.y, 0.0f);
                    $if ((flags & 2u) != 0u) {
                        Float n = fbm(pos * detail_scale + make_float3(0.0f, 17.0f, 0.0f), seed);
                        density = max(density * (1.0f + detail_amp * (n - 0.5f) * 2.0f), 0.0f);
                    };
                    $if (density > 1e-4f | temperature > 0.05f) {
                        Float fire_t = saturate((temperature - 0.25f) / 1.8f);
                        Float3 emission_col = fire(fire_t) * emission;
                        Float sigma = extinction * density;
                        Float3 light = make_float3(ambient, ambient, ambient * 1.1f);
                        $if ((flags & 1u) != 0u) {
                            Float tau = def(0.0f);
                            Float shadow_ds = 0.085f;
                            $for (k, shadow_steps) {
                                Float3 sp = pos + sun_dir *
                                                      ((cast<float>(k) + 0.5f) * shadow_ds);
                                Float4 ss = sample_scal(sp);
                                tau = tau + max(ss.x, 0.0f) * shadow_ds;
                            };
                            Float shade = exp(-tau * extinction);
                            light = light + make_float3(1.0f, 0.94f, 0.84f) *
                                                (sun_intensity * shade);
                        } $else {
                            light = light + make_float3(1.0f, 0.94f, 0.84f) * sun_intensity;
                        };
                        Float3 albedo = make_float3(0.62f, 0.64f, 0.68f);
                        Float3 radiance = emission_col + albedo * light * (density * 0.9f);
                        accum = accum + transmittance * radiance * ds;
                        transmittance = transmittance * exp(-sigma * ds);
                        $if (transmittance < 0.01f) {
                            $break;
                        };
                    };
                };
                col = col * transmittance + accum;
            };
            Float3 mapped = make_float3(1.0f) - exp(-col * exposure);
            mapped = make_float3(pow(mapped.x, 1.0f / 2.2f),
                                 pow(mapped.y, 1.0f / 2.2f),
                                 pow(mapped.z, 1.0f / 2.2f));
            out.write(uv, make_float4(mapped, 1.0f));
        };
    }};
}

}// namespace

struct RayMarchRenderer::Impl {
    Device &device;
    uint2 resolution;
    uint32_t seed;
    using RenderShader = Shader2D<Image<float>, Buffer<float4>, float3, float3, float3, float3,
                                  float, float, uint, uint, float, float, float, float, float3,
                                  float, float, float, uint, uint, float3, float3, uint3>;
    RenderShader render_shader;

    Impl(Device &d, uint2 res, uint32_t seed_) noexcept
        : device{d},
          resolution{res},
          seed{seed_},
          render_shader{d.compile(make_render_volume_kernel())} {}
};

float3 OrbitCamera::eye() const noexcept {
    float cp = std::cos(pitch);
    return target + make_float3(cp * std::sin(yaw), std::sin(pitch), cp * std::cos(yaw)) * distance;
}

RayMarchRenderer::RayMarchRenderer(Device &device, uint2 resolution, uint32_t seed)
    : _impl{luisa::make_unique<Impl>(device, resolution, seed)} {}

RayMarchRenderer::~RayMarchRenderer() = default;
RayMarchRenderer::RayMarchRenderer(RayMarchRenderer &&) noexcept = default;
RayMarchRenderer &RayMarchRenderer::operator=(RayMarchRenderer &&) noexcept = default;

uint2 RayMarchRenderer::resolution() const noexcept { return _impl->resolution; }
uint32_t RayMarchRenderer::seed() const noexcept { return _impl->seed; }

void RayMarchRenderer::render(Stream &stream, Image<float> &output,
                              const Buffer<float4> &scalars, uint3 grid_dims,
                              const RayMarchParams &params) {
    auto &I = *_impl;
    auto out_size = output.size();
    auto forward = host_normalize(params.target - params.eye);
    auto world_up = make_float3(0.0f, 1.0f, 0.0f);
    auto right = host_normalize(host_cross(forward, world_up));
    auto up = host_cross(right, forward);
    auto aspect = static_cast<float>(out_size.x) / static_cast<float>(out_size.y);
    auto tan_y = std::tan(params.fov * 0.5f);
    auto tan_x = tan_y * aspect;
    auto sun_dir = host_normalize(params.sun_dir);
    uint32_t flags = (params.shadows ? 1u : 0u) | (params.detail ? 2u : 0u);
    stream << I.render_shader(output, scalars, params.eye, forward, right, up,
                              tan_x, tan_y, params.march_steps, params.shadow_steps,
                              params.extinction, params.emission, params.ambient,
                              params.sun_intensity, sun_dir, params.exposure,
                              params.detail_amp, params.detail_scale, flags, I.seed,
                              params.background_top, params.background_bottom, grid_dims)
                  .dispatch(out_size);
}

}// namespace eulerian
