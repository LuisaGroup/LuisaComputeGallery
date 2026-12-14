// Eulerian Grid Methods example -- 3D Eulerian gas solver (smoke/fire).
//
// Collocated grid: velocity (float4: vx,vy,vz,0) and scalars (float4:
// density,temperature,fuel,0) live at cell centres. Projection uses central
// differences with red-black Gauss-Seidel (SOR), warm-started pressure and
// homogeneous Neumann walls on all six sides of the closed box.
#include "grid3d.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include <luisa/core/logging.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/command_list.h>

#include "common_dsl.h"
#include "validation.h"

namespace eulerian {

using namespace luisa;
using namespace luisa::compute;

namespace {

constexpr uint32_t kBlock3D = 8u;

[[nodiscard]] auto make_clear_volume_kernel() noexcept {
    return Kernel1D{[](BufferFloat4 vel, BufferFloat4 scal, BufferFloat p, BufferFloat div,
                       BufferFloat4 curl, UInt count) noexcept {
        set_block_size(64u, 1u, 1u);
        UInt i = dispatch_id().x;
        $if (i < count) {
            vel.write(i, make_float4(0.0f));
            scal.write(i, make_float4(0.0f));
            p.write(i, 0.0f);
            div.write(i, 0.0f);
            curl.write(i, make_float4(0.0f));
        };
    }};
}

[[nodiscard]] auto make_emitter_kernel_3d() noexcept {
    auto hash = make_hash01_3d();
    return Kernel3D{[hash](BufferFloat4 vel, BufferFloat4 scal, Float dt, Float time,
                           Float intensity, Float inflow, Float3 center, Float3 half_ext,
                           UInt seed) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
            Float px = (cast<float>(uvw.x) + 0.5f) / cast<float>(nx);
            Float py = (cast<float>(uvw.y) + 0.5f) / cast<float>(ny);
            Float pz = (cast<float>(uvw.z) + 0.5f) / cast<float>(nz);
            Float dx = abs(px - center.x) / half_ext.x;
            Float dy = abs(py - center.y) / half_ext.y;
            Float dz = abs(pz - center.z) / half_ext.z;
            Float maxd = max(max(dx, dy), dz);
            Float mask = 1.0f - smoothstep(0.55f, 1.0f, maxd);
            $if (mask > 1e-4f) {
                UInt tick = cast<uint>(time * 60.0f);
                Float n = hash(uvw.x * 3u + tick * 13u + seed * 131u,
                               uvw.y * 5u + tick * 29u + seed * 17u,
                               uvw.z * 7u + tick * 53u + seed * 71u);
                Float w = mask * (0.55f + 0.45f * n);
                Float4 s = scal.read(idx);
                Float density = min(s.x + w * intensity * 5.0f * dt, 4.0f);
                Float temperature = min(s.y + w * intensity * 7.0f * dt, 4.0f);
                Float fuel = min(s.z + w * intensity * 4.0f * dt, 1.0f);
                scal.write(idx, make_float4(density, temperature, fuel, 0.0f));
                Float3 v = vel.read(idx).xyz();
                v.y = min(v.y + w * inflow * 9.0f * dt, 3.0f);
                vel.write(idx, make_float4(v, 0.0f));
            };
        };
    }};
}

[[nodiscard]] auto make_forces_kernel_3d() noexcept {
    return Kernel3D{[](BufferFloat4 vel, BufferFloat4 scal, Float dt, Float buoyancy,
                       Float weight, Float3 wind, Float drag, Float vmax) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
            Float4 s = scal.read(idx);
            Float3 v = vel.read(idx).xyz();
            v.y = v.y + (buoyancy * s.y - weight * s.x) * dt;
            v = v + wind * dt;
            v = v * exp(-drag * dt);
            Float speed = sqrt(dot(v, v));
            v = v * min(1.0f, vmax / max(speed, 1e-5f));
            vel.write(idx, make_float4(v, 0.0f));
        };
    }};
}

[[nodiscard]] auto make_curl_kernel_3d() noexcept {
    return Kernel3D{[](BufferFloat4 vel, BufferFloat4 curl) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            Int ix = cast<int>(uvw.x);
            Int iy = cast<int>(uvw.y);
            Int iz = cast<int>(uvw.z);
            Float inv_dx = cast<float>(nx);
            Float inv_dy = cast<float>(ny);
            Float inv_dz = cast<float>(nz);
            auto v_at = [&](Int x, Int y, Int z) noexcept {
                Int cx = clamp(x, 0, cast<int>(nx) - 1);
                Int cy = clamp(y, 0, cast<int>(ny) - 1);
                Int cz = clamp(z, 0, cast<int>(nz) - 1);
                UInt id = cast<uint>(cx) + nx * (cast<uint>(cy) + ny * cast<uint>(cz));
                return vel.read(id).xyz();
            };
            Float3 vx_p = v_at(ix + 1, iy, iz);
            Float3 vx_m = v_at(ix - 1, iy, iz);
            Float3 vy_p = v_at(ix, iy + 1, iz);
            Float3 vy_m = v_at(ix, iy - 1, iz);
            Float3 vz_p = v_at(ix, iy, iz + 1);
            Float3 vz_m = v_at(ix, iy, iz - 1);
            Float wx = (vz_p.y - vz_m.y) * 0.5f * inv_dy - (vy_p.z - vy_m.z) * 0.5f * inv_dz;
            Float wy = (vx_p.z - vx_m.z) * 0.5f * inv_dz - (vz_p.x - vz_m.x) * 0.5f * inv_dx;
            Float wz = (vy_p.x - vy_m.x) * 0.5f * inv_dx - (vx_p.y - vx_m.y) * 0.5f * inv_dy;
            Float mag = sqrt(wx * wx + wy * wy + wz * wz);
            UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
            curl.write(idx, make_float4(wx, wy, wz, mag));
        };
    }};
}

[[nodiscard]] auto make_vorticity_kernel_3d() noexcept {
    return Kernel3D{[](BufferFloat4 vel, BufferFloat4 curl, Float dt, Float eps,
                       Float vmax) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            Int ix = cast<int>(uvw.x);
            Int iy = cast<int>(uvw.y);
            Int iz = cast<int>(uvw.z);
            Float inv_dx = cast<float>(nx);
            Float inv_dy = cast<float>(ny);
            Float inv_dz = cast<float>(nz);
            auto mag_at = [&](Int x, Int y, Int z) noexcept {
                Int cx = clamp(x, 0, cast<int>(nx) - 1);
                Int cy = clamp(y, 0, cast<int>(ny) - 1);
                Int cz = clamp(z, 0, cast<int>(nz) - 1);
                UInt id = cast<uint>(cx) + nx * (cast<uint>(cy) + ny * cast<uint>(cz));
                return curl.read(id).w;
            };
            Float gx = (mag_at(ix + 1, iy, iz) - mag_at(ix - 1, iy, iz)) * 0.5f * inv_dx;
            Float gy = (mag_at(ix, iy + 1, iz) - mag_at(ix, iy - 1, iz)) * 0.5f * inv_dy;
            Float gz = (mag_at(ix, iy, iz + 1) - mag_at(ix, iy, iz - 1)) * 0.5f * inv_dz;
            Float glen = sqrt(gx * gx + gy * gy + gz * gz) + 1e-5f;
            Float3 n = make_float3(gx / glen, gy / glen, gz / glen);
            UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
            Float4 c4 = curl.read(idx);
            Float3 omega = make_float3(c4.x, c4.y, c4.z);
            Float3 force = make_float3(
                n.y * omega.z - n.z * omega.y,
                n.z * omega.x - n.x * omega.z,
                n.x * omega.y - n.y * omega.x);
            Float3 v = vel.read(idx).xyz() + force * (eps * dt);
            Float speed = sqrt(dot(v, v));
            v = v * min(1.0f, vmax / max(speed, 1e-5f));
            vel.write(idx, make_float4(v, 0.0f));
        };
    }};
}

[[nodiscard]] auto make_advect_velocity_kernel_3d() noexcept {
    return Kernel3D{[](BufferFloat4 vel_in, BufferFloat4 vel_out, Float dt,
                       Float vmax) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            Int inx = cast<int>(nx) - 1;
            Int iny = cast<int>(ny) - 1;
            Int inz = cast<int>(nz) - 1;
            auto load_vel = [&](Int x, Int y, Int z) noexcept {
                Int cx = clamp(x, 0, inx);
                Int cy = clamp(y, 0, iny);
                Int cz = clamp(z, 0, inz);
                UInt id = cast<uint>(cx) + nx * (cast<uint>(cy) + ny * cast<uint>(cz));
                return vel_in.read(id).xyz();
            };
            auto sample_vel = [&](Float px, Float py, Float pz) noexcept {
                Float gx = clamp(px * cast<float>(nx) - 0.5f, 0.0f, cast<float>(inx));
                Float gy = clamp(py * cast<float>(ny) - 0.5f, 0.0f, cast<float>(iny));
                Float gz = clamp(pz * cast<float>(nz) - 0.5f, 0.0f, cast<float>(inz));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int z0 = cast<int>(floor(gz));
                Int x1 = min(x0 + 1, inx);
                Int y1 = min(y0 + 1, iny);
                Int z1 = min(z0 + 1, inz);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float fz = gz - cast<float>(z0);
                Float3 c000 = load_vel(x0, y0, z0);
                Float3 c100 = load_vel(x1, y0, z0);
                Float3 c010 = load_vel(x0, y1, z0);
                Float3 c110 = load_vel(x1, y1, z0);
                Float3 c001 = load_vel(x0, y0, z1);
                Float3 c101 = load_vel(x1, y0, z1);
                Float3 c011 = load_vel(x0, y1, z1);
                Float3 c111 = load_vel(x1, y1, z1);
                Float3 c00 = lerp(c000, c100, fx);
                Float3 c10 = lerp(c010, c110, fx);
                Float3 c01 = lerp(c001, c101, fx);
                Float3 c11 = lerp(c011, c111, fx);
                Float3 c0 = lerp(c00, c10, fy);
                Float3 c1 = lerp(c01, c11, fy);
                return lerp(c0, c1, fz);
            };
            Float px = (cast<float>(uvw.x) + 0.5f) / cast<float>(nx);
            Float py = (cast<float>(uvw.y) + 0.5f) / cast<float>(ny);
            Float pz = (cast<float>(uvw.z) + 0.5f) / cast<float>(nz);
            Float3 p0 = make_float3(px, py, pz);
            Float3 v0 = sample_vel(p0.x, p0.y, p0.z);
            Float3 pm = p0 - v0 * (0.5f * dt);
            Float3 v1 = sample_vel(pm.x, pm.y, pm.z);
            Float3 pb = p0 - v1 * dt;
            Float3 v = sample_vel(pb.x, pb.y, pb.z);
            $if (uvw.x == 0u | uvw.x + 1u == nx) { v.x = 0.0f; };
            $if (uvw.y == 0u | uvw.y + 1u == ny) { v.y = 0.0f; };
            $if (uvw.z == 0u | uvw.z + 1u == nz) { v.z = 0.0f; };
            Float speed = sqrt(dot(v, v));
            v = v * min(1.0f, vmax / max(speed, 1e-5f));
            UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
            vel_out.write(idx, make_float4(v, 0.0f));
        };
    }};
}

[[nodiscard]] auto make_advect_scalar_kernel_3d() noexcept {
    return Kernel3D{[](BufferFloat4 scal_in, BufferFloat4 vel, BufferFloat4 scal_out,
                       Float dt) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            Int inx = cast<int>(nx) - 1;
            Int iny = cast<int>(ny) - 1;
            Int inz = cast<int>(nz) - 1;
            auto load_vel = [&](Int x, Int y, Int z) noexcept {
                Int cx = clamp(x, 0, inx);
                Int cy = clamp(y, 0, iny);
                Int cz = clamp(z, 0, inz);
                UInt id = cast<uint>(cx) + nx * (cast<uint>(cy) + ny * cast<uint>(cz));
                return vel.read(id).xyz();
            };
            auto sample_vel = [&](Float px, Float py, Float pz) noexcept {
                Float gx = clamp(px * cast<float>(nx) - 0.5f, 0.0f, cast<float>(inx));
                Float gy = clamp(py * cast<float>(ny) - 0.5f, 0.0f, cast<float>(iny));
                Float gz = clamp(pz * cast<float>(nz) - 0.5f, 0.0f, cast<float>(inz));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int z0 = cast<int>(floor(gz));
                Int x1 = min(x0 + 1, inx);
                Int y1 = min(y0 + 1, iny);
                Int z1 = min(z0 + 1, inz);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float fz = gz - cast<float>(z0);
                Float3 c00 = lerp(load_vel(x0, y0, z0), load_vel(x1, y0, z0), fx);
                Float3 c10 = lerp(load_vel(x0, y1, z0), load_vel(x1, y1, z0), fx);
                Float3 c01 = lerp(load_vel(x0, y0, z1), load_vel(x1, y0, z1), fx);
                Float3 c11 = lerp(load_vel(x0, y1, z1), load_vel(x1, y1, z1), fx);
                Float3 c0 = lerp(c00, c10, fy);
                Float3 c1 = lerp(c01, c11, fy);
                return lerp(c0, c1, fz);
            };
            auto load_scal = [&](Int x, Int y, Int z) noexcept {
                Int cx = clamp(x, 0, inx);
                Int cy = clamp(y, 0, iny);
                Int cz = clamp(z, 0, inz);
                UInt id = cast<uint>(cx) + nx * (cast<uint>(cy) + ny * cast<uint>(cz));
                return scal_in.read(id);
            };
            auto sample_scal = [&](Float px, Float py, Float pz) noexcept {
                Float gx = clamp(px * cast<float>(nx) - 0.5f, 0.0f, cast<float>(inx));
                Float gy = clamp(py * cast<float>(ny) - 0.5f, 0.0f, cast<float>(iny));
                Float gz = clamp(pz * cast<float>(nz) - 0.5f, 0.0f, cast<float>(inz));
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
                return lerp(c0, c1, fz);
            };
            Float px = (cast<float>(uvw.x) + 0.5f) / cast<float>(nx);
            Float py = (cast<float>(uvw.y) + 0.5f) / cast<float>(ny);
            Float pz = (cast<float>(uvw.z) + 0.5f) / cast<float>(nz);
            Float3 p0 = make_float3(px, py, pz);
            Float3 v0 = sample_vel(p0.x, p0.y, p0.z);
            Float3 pm = p0 - v0 * (0.5f * dt);
            Float3 v1 = sample_vel(pm.x, pm.y, pm.z);
            Float3 pb = p0 - v1 * dt;
            Float4 raw = sample_scal(pb.x, pb.y, pb.z);
            Float s0 = max(raw.x, 0.0f);
            Float s1 = max(raw.y, 0.0f);
            Float s2 = clamp(raw.z, 0.0f, 1.0f);
            UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
            scal_out.write(idx, make_float4(s0, s1, s2, 0.0f));
        };
    }};
}

[[nodiscard]] auto make_advect_scalar_forward_kernel_3d() noexcept {
    return Kernel3D{[](BufferFloat4 scal_in, BufferFloat4 vel, BufferFloat4 scal_tmp,
                       Float dt) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            Int inx = cast<int>(nx) - 1;
            Int iny = cast<int>(ny) - 1;
            Int inz = cast<int>(nz) - 1;
            auto load_vel = [&](Int x, Int y, Int z) noexcept {
                Int cx = clamp(x, 0, inx);
                Int cy = clamp(y, 0, iny);
                Int cz = clamp(z, 0, inz);
                UInt id = cast<uint>(cx) + nx * (cast<uint>(cy) + ny * cast<uint>(cz));
                return vel.read(id).xyz();
            };
            auto sample_vel = [&](Float px, Float py, Float pz) noexcept {
                Float gx = clamp(px * cast<float>(nx) - 0.5f, 0.0f, cast<float>(inx));
                Float gy = clamp(py * cast<float>(ny) - 0.5f, 0.0f, cast<float>(iny));
                Float gz = clamp(pz * cast<float>(nz) - 0.5f, 0.0f, cast<float>(inz));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int z0 = cast<int>(floor(gz));
                Int x1 = min(x0 + 1, inx);
                Int y1 = min(y0 + 1, iny);
                Int z1 = min(z0 + 1, inz);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float fz = gz - cast<float>(z0);
                Float3 c00 = lerp(load_vel(x0, y0, z0), load_vel(x1, y0, z0), fx);
                Float3 c10 = lerp(load_vel(x0, y1, z0), load_vel(x1, y1, z0), fx);
                Float3 c01 = lerp(load_vel(x0, y0, z1), load_vel(x1, y0, z1), fx);
                Float3 c11 = lerp(load_vel(x0, y1, z1), load_vel(x1, y1, z1), fx);
                Float3 c0 = lerp(c00, c10, fy);
                Float3 c1 = lerp(c01, c11, fy);
                return lerp(c0, c1, fz);
            };
            auto load_scal = [&](Int x, Int y, Int z) noexcept {
                Int cx = clamp(x, 0, inx);
                Int cy = clamp(y, 0, iny);
                Int cz = clamp(z, 0, inz);
                UInt id = cast<uint>(cx) + nx * (cast<uint>(cy) + ny * cast<uint>(cz));
                return scal_in.read(id);
            };
            auto sample_scal = [&](Float px, Float py, Float pz) noexcept {
                Float gx = clamp(px * cast<float>(nx) - 0.5f, 0.0f, cast<float>(inx));
                Float gy = clamp(py * cast<float>(ny) - 0.5f, 0.0f, cast<float>(iny));
                Float gz = clamp(pz * cast<float>(nz) - 0.5f, 0.0f, cast<float>(inz));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int z0 = cast<int>(floor(gz));
                Int x1 = min(x0 + 1, inx);
                Int y1 = min(y0 + 1, iny);
                Int z1 = min(z0 + 1, inz);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float fz = gz - cast<float>(z0);
                Float4 c00 = lerp(load_scal(x0, y0, z0), load_scal(x1, y0, z0), fx);
                Float4 c10 = lerp(load_scal(x0, y1, z0), load_scal(x1, y1, z0), fx);
                Float4 c01 = lerp(load_scal(x0, y0, z1), load_scal(x1, y0, z1), fx);
                Float4 c11 = lerp(load_scal(x0, y1, z1), load_scal(x1, y1, z1), fx);
                Float4 c0 = lerp(c00, c10, fy);
                Float4 c1 = lerp(c01, c11, fy);
                return lerp(c0, c1, fz);
            };
            Float px = (cast<float>(uvw.x) + 0.5f) / cast<float>(nx);
            Float py = (cast<float>(uvw.y) + 0.5f) / cast<float>(ny);
            Float pz = (cast<float>(uvw.z) + 0.5f) / cast<float>(nz);
            Float3 p0 = make_float3(px, py, pz);
            Float3 v0 = sample_vel(p0.x, p0.y, p0.z);
            Float3 pm = p0 - v0 * (0.5f * dt);
            Float3 v1 = sample_vel(pm.x, pm.y, pm.z);
            Float3 pb = p0 - v1 * dt;
            Float4 raw = sample_scal(pb.x, pb.y, pb.z);
            Float s0 = max(raw.x, 0.0f);
            Float s1 = max(raw.y, 0.0f);
            Float s2 = clamp(raw.z, 0.0f, 1.0f);
            UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
            scal_tmp.write(idx, make_float4(s0, s1, s2, 0.0f));
        };
    }};
}

[[nodiscard]] auto make_advect_scalar_correct_kernel_3d() noexcept {
    return Kernel3D{[](BufferFloat4 scal_in, BufferFloat4 scal_tmp, BufferFloat4 vel,
                       BufferFloat4 scal_out, Float dt) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            Int inx = cast<int>(nx) - 1;
            Int iny = cast<int>(ny) - 1;
            Int inz = cast<int>(nz) - 1;
            auto load_vel = [&](Int x, Int y, Int z) noexcept {
                Int cx = clamp(x, 0, inx);
                Int cy = clamp(y, 0, iny);
                Int cz = clamp(z, 0, inz);
                UInt id = cast<uint>(cx) + nx * (cast<uint>(cy) + ny * cast<uint>(cz));
                return vel.read(id).xyz();
            };
            auto sample_vel = [&](Float px, Float py, Float pz) noexcept {
                Float gx = clamp(px * cast<float>(nx) - 0.5f, 0.0f, cast<float>(inx));
                Float gy = clamp(py * cast<float>(ny) - 0.5f, 0.0f, cast<float>(iny));
                Float gz = clamp(pz * cast<float>(nz) - 0.5f, 0.0f, cast<float>(inz));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int z0 = cast<int>(floor(gz));
                Int x1 = min(x0 + 1, inx);
                Int y1 = min(y0 + 1, iny);
                Int z1 = min(z0 + 1, inz);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float fz = gz - cast<float>(z0);
                Float3 c00 = lerp(load_vel(x0, y0, z0), load_vel(x1, y0, z0), fx);
                Float3 c10 = lerp(load_vel(x0, y1, z0), load_vel(x1, y1, z0), fx);
                Float3 c01 = lerp(load_vel(x0, y0, z1), load_vel(x1, y0, z1), fx);
                Float3 c11 = lerp(load_vel(x0, y1, z1), load_vel(x1, y1, z1), fx);
                Float3 c0 = lerp(c00, c10, fy);
                Float3 c1 = lerp(c01, c11, fy);
                return lerp(c0, c1, fz);
            };
            auto load_scal = [&](const auto &buf, Int x, Int y, Int z) noexcept {
                Int cx = clamp(x, 0, inx);
                Int cy = clamp(y, 0, iny);
                Int cz = clamp(z, 0, inz);
                UInt id = cast<uint>(cx) + nx * (cast<uint>(cy) + ny * cast<uint>(cz));
                return buf.read(id);
            };
            auto sample_scal = [&](const auto &buf, Float px, Float py, Float pz) noexcept {
                Float gx = clamp(px * cast<float>(nx) - 0.5f, 0.0f, cast<float>(inx));
                Float gy = clamp(py * cast<float>(ny) - 0.5f, 0.0f, cast<float>(iny));
                Float gz = clamp(pz * cast<float>(nz) - 0.5f, 0.0f, cast<float>(inz));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int z0 = cast<int>(floor(gz));
                Int x1 = min(x0 + 1, inx);
                Int y1 = min(y0 + 1, iny);
                Int z1 = min(z0 + 1, inz);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float fz = gz - cast<float>(z0);
                Float4 c00 = lerp(load_scal(buf, x0, y0, z0), load_scal(buf, x1, y0, z0), fx);
                Float4 c10 = lerp(load_scal(buf, x0, y1, z0), load_scal(buf, x1, y1, z0), fx);
                Float4 c01 = lerp(load_scal(buf, x0, y0, z1), load_scal(buf, x1, y0, z1), fx);
                Float4 c11 = lerp(load_scal(buf, x0, y1, z1), load_scal(buf, x1, y1, z1), fx);
                Float4 c0 = lerp(c00, c10, fy);
                Float4 c1 = lerp(c01, c11, fy);
                return lerp(c0, c1, fz);
            };
            Float px = (cast<float>(uvw.x) + 0.5f) / cast<float>(nx);
            Float py = (cast<float>(uvw.y) + 0.5f) / cast<float>(ny);
            Float pz = (cast<float>(uvw.z) + 0.5f) / cast<float>(nz);
            Float3 p0 = make_float3(px, py, pz);
            Float3 v0 = sample_vel(p0.x, p0.y, p0.z);
            Float3 pm = p0 - v0 * (0.5f * dt);
            Float3 v1 = sample_vel(pm.x, pm.y, pm.z);
            Float3 pb = p0 - v1 * dt;
            Float3 vf = sample_vel(pb.x, pb.y, pb.z);
            Float3 pf = pb + vf * dt;
            UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
            Float4 phi_hat = scal_tmp.read(idx);
            Float4 phi_hat_back = sample_scal(scal_tmp, pf.x, pf.y, pf.z);
            Float4 phi_n = scal_in.read(idx);
            Float cx = phi_hat.x + 0.5f * (phi_n.x - phi_hat_back.x);
            Float cy = phi_hat.y + 0.5f * (phi_n.y - phi_hat_back.y);
            Float cz = phi_hat.z + 0.5f * (phi_n.z - phi_hat_back.z);
            // Min/max limiter over the 8 source cells around the backtraced point.
            Float gx = clamp(pb.x * cast<float>(nx) - 0.5f, 0.0f, cast<float>(inx));
            Float gy = clamp(pb.y * cast<float>(ny) - 0.5f, 0.0f, cast<float>(iny));
            Float gz = clamp(pb.z * cast<float>(nz) - 0.5f, 0.0f, cast<float>(inz));
            Int x0 = cast<int>(floor(gx));
            Int y0 = cast<int>(floor(gy));
            Int z0 = cast<int>(floor(gz));
            Int x1 = min(x0 + 1, inx);
            Int y1 = min(y0 + 1, iny);
            Int z1 = min(z0 + 1, inz);
            Float4 n000 = load_scal(scal_in, x0, y0, z0);
            Float4 n100 = load_scal(scal_in, x1, y0, z0);
            Float4 n010 = load_scal(scal_in, x0, y1, z0);
            Float4 n110 = load_scal(scal_in, x1, y1, z0);
            Float4 n001 = load_scal(scal_in, x0, y0, z1);
            Float4 n101 = load_scal(scal_in, x1, y0, z1);
            Float4 n011 = load_scal(scal_in, x0, y1, z1);
            Float4 n111 = load_scal(scal_in, x1, y1, z1);
            auto ch_min = [](const Float4 &a, const Float4 &b, int c) noexcept {
                Float av = c == 0 ? a.x : (c == 1 ? a.y : a.z);
                Float bv = c == 0 ? b.x : (c == 1 ? b.y : b.z);
                return min(av, bv);
            };
            auto ch_max = [](const Float4 &a, const Float4 &b, int c) noexcept {
                Float av = c == 0 ? a.x : (c == 1 ? a.y : a.z);
                Float bv = c == 0 ? b.x : (c == 1 ? b.y : b.z);
                return max(av, bv);
            };
            auto limiter_bounds = [&](int c) noexcept {
                Float lo0 = ch_min(n000, n100, c);
                Float lo1 = ch_min(n010, n110, c);
                Float lo2 = ch_min(n001, n101, c);
                Float lo3 = ch_min(n011, n111, c);
                Float hi0 = ch_max(n000, n100, c);
                Float hi1 = ch_max(n010, n110, c);
                Float hi2 = ch_max(n001, n101, c);
                Float hi3 = ch_max(n011, n111, c);
                return make_float2(min(min(lo0, lo1), min(lo2, lo3)),
                                   max(max(hi0, hi1), max(hi2, hi3)));
            };
            Float2 bx = limiter_bounds(0);
            Float2 by = limiter_bounds(1);
            Float2 bz = limiter_bounds(2);
            cx = clamp(cx, bx.x, bx.y);
            cy = clamp(cy, by.x, by.y);
            cz = clamp(cz, bz.x, bz.y);
            scal_out.write(idx, make_float4(max(cx, 0.0f), max(cy, 0.0f),
                                            clamp(cz, 0.0f, 1.0f), 0.0f));
        };
    }};
}

[[nodiscard]] auto make_combustion_kernel_3d() noexcept {
    return Kernel3D{[](BufferFloat4 scal, Float dt, Float cooling, Float dissipation,
                       Float burn_rate, Float heat, Float ignition, Float soot) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
            Float4 s = scal.read(idx);
            Float density = s.x;
            Float temperature = max(s.y - cooling * dt, 0.0f);
            Float fuel = clamp(s.z, 0.0f, 1.0f);
            $if (temperature > ignition & fuel > 0.0f) {
                Float burn = min(fuel, burn_rate * dt);
                fuel = fuel - burn;
                temperature = temperature + burn * heat;
                density = density + burn * soot;
            };
            density = density * exp(-dissipation * dt);
            temperature = min(temperature, 4.0f);
            density = min(max(density, 0.0f), 4.0f);
            scal.write(idx, make_float4(density, temperature, fuel, 0.0f));
        };
    }};
}

[[nodiscard]] auto make_divergence_kernel_3d() noexcept {
    return Kernel3D{[](BufferFloat4 vel, BufferFloat div) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            Int inx = cast<int>(nx) - 1;
            Int iny = cast<int>(ny) - 1;
            Int inz = cast<int>(nz) - 1;
            Float inv_dx = cast<float>(nx);
            Float inv_dy = cast<float>(ny);
            Float inv_dz = cast<float>(nz);
            auto load = [&](Int x, Int y, Int z) noexcept {
                Int cx = clamp(x, 0, inx);
                Int cy = clamp(y, 0, iny);
                Int cz = clamp(z, 0, inz);
                UInt id = cast<uint>(cx) + nx * (cast<uint>(cy) + ny * cast<uint>(cz));
                return vel.read(id).xyz();
            };
            Int ix = cast<int>(uvw.x);
            Int iy = cast<int>(uvw.y);
            Int iz = cast<int>(uvw.z);
            Float dvx = def(0.0f);
            $if (uvw.x == 0u) {
                dvx = (load(1, iy, iz).x - load(0, iy, iz).x) * inv_dx;
            } $elif (uvw.x + 1u == nx) {
                dvx = (load(inx, iy, iz).x - load(inx - 1, iy, iz).x) * inv_dx;
            } $else {
                dvx = (load(ix + 1, iy, iz).x - load(ix - 1, iy, iz).x) * (0.5f * inv_dx);
            };
            Float dvy = def(0.0f);
            $if (uvw.y == 0u) {
                dvy = (load(ix, 1, iz).y - load(ix, 0, iz).y) * inv_dy;
            } $elif (uvw.y + 1u == ny) {
                dvy = (load(ix, iny, iz).y - load(ix, iny - 1, iz).y) * inv_dy;
            } $else {
                dvy = (load(ix, iy + 1, iz).y - load(ix, iy - 1, iz).y) * (0.5f * inv_dy);
            };
            Float dvz = def(0.0f);
            $if (uvw.z == 0u) {
                dvz = (load(ix, iy, 1).z - load(ix, iy, 0).z) * inv_dz;
            } $elif (uvw.z + 1u == nz) {
                dvz = (load(ix, iy, inz).z - load(ix, iy, inz - 1).z) * inv_dz;
            } $else {
                dvz = (load(ix, iy, iz + 1).z - load(ix, iy, iz - 1).z) * (0.5f * inv_dz);
            };
            UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
            div.write(idx, dvx + dvy + dvz);
        };
    }};
}

[[nodiscard]] auto make_pressure_kernel_3d() noexcept {
    return Kernel3D{[](BufferFloat p, BufferFloat div, UInt parity) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            $if (((uvw.x + uvw.y + uvw.z) & 1u) == parity) {
                UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
                Float inv_dx2 = cast<float>(nx) * cast<float>(nx);
                Float inv_dy2 = cast<float>(ny) * cast<float>(ny);
                Float inv_dz2 = cast<float>(nz) * cast<float>(nz);
                UInt plane = nx * ny;
                Float sum = def(0.0f);
                Float denom = def(0.0f);
                $if (uvw.x > 0u) {
                    sum = sum + p.read(idx - 1u) * inv_dx2;
                    denom = denom + inv_dx2;
                };
                $if (uvw.x + 1u < nx) {
                    sum = sum + p.read(idx + 1u) * inv_dx2;
                    denom = denom + inv_dx2;
                };
                $if (uvw.y > 0u) {
                    sum = sum + p.read(idx - nx) * inv_dy2;
                    denom = denom + inv_dy2;
                };
                $if (uvw.y + 1u < ny) {
                    sum = sum + p.read(idx + nx) * inv_dy2;
                    denom = denom + inv_dy2;
                };
                $if (uvw.z > 0u) {
                    sum = sum + p.read(idx - plane) * inv_dz2;
                    denom = denom + inv_dz2;
                };
                $if (uvw.z + 1u < nz) {
                    sum = sum + p.read(idx + plane) * inv_dz2;
                    denom = denom + inv_dz2;
                };
                Float p_old = p.read(idx);
                Float gs = (sum - div.read(idx)) / max(denom, 1e-6f);
                p.write(idx, p_old + 1.9f * (gs - p_old));
            };
        };
    }};
}

[[nodiscard]] auto make_project_kernel_3d() noexcept {
    return Kernel3D{[](BufferFloat4 vel, BufferFloat p, Float vmax) noexcept {
        set_block_size(kBlock3D, kBlock3D, 4u);
        UInt3 size = dispatch_size();
        UInt nx = size.x;
        UInt ny = size.y;
        UInt nz = size.z;
        UInt3 uvw = dispatch_id().xyz();
        $if (uvw.x < nx & uvw.y < ny & uvw.z < nz) {
            UInt idx = uvw.x + nx * (uvw.y + ny * uvw.z);
            UInt plane = nx * ny;
            Float inv_dx = cast<float>(nx);
            Float inv_dy = cast<float>(ny);
            Float inv_dz = cast<float>(nz);
            Float pc = p.read(idx);
            Float gx = def(0.0f);
            $if (uvw.x == 0u) {
                gx = (p.read(idx + 1u) - pc) * inv_dx;
            } $elif (uvw.x + 1u == nx) {
                gx = (pc - p.read(idx - 1u)) * inv_dx;
            } $else {
                gx = (p.read(idx + 1u) - p.read(idx - 1u)) * (0.5f * inv_dx);
            };
            Float gy = def(0.0f);
            $if (uvw.y == 0u) {
                gy = (p.read(idx + nx) - pc) * inv_dy;
            } $elif (uvw.y + 1u == ny) {
                gy = (pc - p.read(idx - nx)) * inv_dy;
            } $else {
                gy = (p.read(idx + nx) - p.read(idx - nx)) * (0.5f * inv_dy);
            };
            Float gz = def(0.0f);
            $if (uvw.z == 0u) {
                gz = (p.read(idx + plane) - pc) * inv_dz;
            } $elif (uvw.z + 1u == nz) {
                gz = (pc - p.read(idx - plane)) * inv_dz;
            } $else {
                gz = (p.read(idx + plane) - p.read(idx - plane)) * (0.5f * inv_dz);
            };
            Float3 v = vel.read(idx).xyz() - make_float3(gx, gy, gz);
            $if (uvw.x == 0u | uvw.x + 1u == nx) { v.x = 0.0f; };
            $if (uvw.y == 0u | uvw.y + 1u == ny) { v.y = 0.0f; };
            $if (uvw.z == 0u | uvw.z + 1u == nz) { v.z = 0.0f; };
            Float speed = sqrt(dot(v, v));
            v = v * min(1.0f, vmax / max(speed, 1e-5f));
            vel.write(idx, make_float4(v, 0.0f));
        };
    }};
}

}// namespace

struct Solver3D::Impl {
    Device &device;
    uint3 dims;
    uint32_t seed;
    Solver3DParams params;
    size_t count;
    uint32_t frame_index{0u};

    Buffer<float4> vel;
    Buffer<float4> vel_next;
    Buffer<float4> scal;
    Buffer<float4> scal_next;
    Buffer<float4> scal_tmp;
    Buffer<float4> curl;
    Buffer<float> p;
    Buffer<float> div;

    using ClearShader = Shader1D<Buffer<float4>, Buffer<float4>, Buffer<float>, Buffer<float>,
                                 Buffer<float4>, uint>;
    using EmitterShader = Shader3D<Buffer<float4>, Buffer<float4>, float, float, float, float,
                                   float3, float3, uint>;
    using ForcesShader = Shader3D<Buffer<float4>, Buffer<float4>, float, float, float, float3,
                                  float, float>;
    using CurlShader = Shader3D<Buffer<float4>, Buffer<float4>>;
    using VorticityShader = Shader3D<Buffer<float4>, Buffer<float4>, float, float, float>;
    using AdvectVelShader = Shader3D<Buffer<float4>, Buffer<float4>, float, float>;
    using AdvectScalShader = Shader3D<Buffer<float4>, Buffer<float4>, Buffer<float4>, float>;
    using AdvectScalFwdShader = Shader3D<Buffer<float4>, Buffer<float4>, Buffer<float4>, float>;
    using AdvectScalCorrShader = Shader3D<Buffer<float4>, Buffer<float4>, Buffer<float4>,
                                          Buffer<float4>, float>;
    using CombustionShader = Shader3D<Buffer<float4>, float, float, float, float, float, float, float>;
    using DivergenceShader = Shader3D<Buffer<float4>, Buffer<float>>;
    using PressureShader = Shader3D<Buffer<float>, Buffer<float>, uint>;
    using ProjectShader = Shader3D<Buffer<float4>, Buffer<float>, float>;

    ClearShader clear;
    EmitterShader emitter;
    ForcesShader forces;
    CurlShader curl_shader;
    VorticityShader vorticity;
    AdvectVelShader advect_vel;
    AdvectScalShader advect_scal;
    AdvectScalFwdShader advect_scal_fwd;
    AdvectScalCorrShader advect_scal_corr;
    CombustionShader combustion;
    DivergenceShader divergence;
    PressureShader pressure;
    ProjectShader project;

    Impl(Device &d, uint3 dims_, uint32_t seed_) noexcept
        : device{d},
          dims{dims_},
          seed{seed_},
          count{static_cast<size_t>(dims_.x) * dims_.y * dims_.z},
          vel{d.create_buffer<float4>(count)},
          vel_next{d.create_buffer<float4>(count)},
          scal{d.create_buffer<float4>(count)},
          scal_next{d.create_buffer<float4>(count)},
          scal_tmp{d.create_buffer<float4>(count)},
          curl{d.create_buffer<float4>(count)},
          p{d.create_buffer<float>(count)},
          div{d.create_buffer<float>(count)},
          clear{d.compile(make_clear_volume_kernel())},
          emitter{d.compile(make_emitter_kernel_3d())},
          forces{d.compile(make_forces_kernel_3d())},
          curl_shader{d.compile(make_curl_kernel_3d())},
          vorticity{d.compile(make_vorticity_kernel_3d())},
          advect_vel{d.compile(make_advect_velocity_kernel_3d())},
          advect_scal{d.compile(make_advect_scalar_kernel_3d())},
          advect_scal_fwd{d.compile(make_advect_scalar_forward_kernel_3d())},
          advect_scal_corr{d.compile(make_advect_scalar_correct_kernel_3d())},
          combustion{d.compile(make_combustion_kernel_3d())},
          divergence{d.compile(make_divergence_kernel_3d())},
          pressure{d.compile(make_pressure_kernel_3d())},
          project{d.compile(make_project_kernel_3d())} {}
};

Solver3D::Solver3D(Device &device, uint3 dims, uint32_t seed)
    : _impl{luisa::make_unique<Impl>(device, dims, seed)} {}

Solver3D::~Solver3D() = default;
Solver3D::Solver3D(Solver3D &&) noexcept = default;
Solver3D &Solver3D::operator=(Solver3D &&) noexcept = default;

uint3 Solver3D::dims() const noexcept { return _impl->dims; }
Solver3DParams &Solver3D::params() noexcept { return _impl->params; }
const Solver3DParams &Solver3D::params() const noexcept { return _impl->params; }
uint32_t Solver3D::seed() const noexcept { return _impl->seed; }
const Buffer<float4> &Solver3D::scalars() const noexcept { return _impl->scal; }

void Solver3D::reset(Stream &stream) {
    auto &I = *_impl;
    auto count = static_cast<uint32_t>(I.count);
    I.frame_index = 0u;
    stream << I.clear(I.vel, I.scal, I.p, I.div, I.curl, count).dispatch(count);
}

void Solver3D::step(Stream &stream) {
    auto &I = *_impl;
    const auto nx = I.dims.x;
    const auto ny = I.dims.y;
    const auto nz = I.dims.z;
    const auto &params = I.params;
    const auto dt = params.dt;
    const float3 emitter_center = make_float3(0.5f, 0.08f, 0.5f);
    const float3 emitter_half = make_float3(0.14f, 0.06f, 0.14f);
    CommandList cmdlist;
    for (uint32_t substep = 0u; substep < params.substeps; ++substep) {
        const float time = static_cast<float>(I.frame_index) * dt;
        if (params.emitter_intensity > 0.0f) {
            cmdlist << I.emitter(I.vel, I.scal, dt, time, params.emitter_intensity,
                                 params.emitter_inflow, emitter_center, emitter_half, I.seed)
                           .dispatch(nx, ny, nz);
        }
        cmdlist << I.forces(I.vel, I.scal, dt, params.buoyancy, params.weight,
                            params.wind, params.drag, params.vmax)
                       .dispatch(nx, ny, nz)
                << I.curl_shader(I.vel, I.curl).dispatch(nx, ny, nz)
                << I.vorticity(I.vel, I.curl, dt, params.vorticity, params.vmax)
                       .dispatch(nx, ny, nz)
                << I.advect_vel(I.vel, I.vel_next, dt, params.vmax).dispatch(nx, ny, nz);
        std::swap(I.vel, I.vel_next);
        if (params.advection == 1u) {
            cmdlist << I.advect_scal_fwd(I.scal, I.vel, I.scal_tmp, dt).dispatch(nx, ny, nz)
                    << I.advect_scal_corr(I.scal, I.scal_tmp, I.vel, I.scal_next, dt)
                           .dispatch(nx, ny, nz);
        } else {
            cmdlist << I.advect_scal(I.scal, I.vel, I.scal_next, dt).dispatch(nx, ny, nz);
        }
        std::swap(I.scal, I.scal_next);
        cmdlist << I.combustion(I.scal, dt, params.cooling, params.dissipation,
                                params.burn_rate, params.heat, params.ignition, params.soot)
                       .dispatch(nx, ny, nz)
                << I.divergence(I.vel, I.div).dispatch(nx, ny, nz);
        for (uint32_t iter = 0u; iter < params.pressure_iterations; ++iter) {
            cmdlist << I.pressure(I.p, I.div, 0u).dispatch(nx, ny, nz)
                    << I.pressure(I.p, I.div, 1u).dispatch(nx, ny, nz);
        }
        cmdlist << I.project(I.vel, I.p, params.vmax).dispatch(nx, ny, nz);
    }
    stream << cmdlist.commit();
    ++I.frame_index;
}

namespace {

struct HostVolume {
    luisa::vector<float4> vel;
    luisa::vector<float4> scal;
    luisa::vector<float> p;
    luisa::vector<float> div;
};

[[nodiscard]] HostVolume read_volume_3d(Solver3D::Impl &I, Stream &stream, bool with_pressure) {
    HostVolume h;
    h.vel.resize(I.count);
    h.scal.resize(I.count);
    stream << I.vel.copy_to(luisa::span{h.vel})
           << I.scal.copy_to(luisa::span{h.scal});
    if (with_pressure) {
        h.p.resize(I.count);
        h.div.resize(I.count);
        stream << I.p.copy_to(luisa::span{h.p})
               << I.div.copy_to(luisa::span{h.div});
    }
    stream << synchronize();
    return h;
}

struct DivergenceStats {
    float max_abs{0.0f};
    float rms{0.0f};
    int max_x{0}, max_y{0}, max_z{0};
};

[[nodiscard]] DivergenceStats host_divergence_stats(const luisa::vector<float4> &vel,
                                                    uint3 dims) noexcept {
    const int nx = static_cast<int>(dims.x);
    const int ny = static_cast<int>(dims.y);
    const int nz = static_cast<int>(dims.z);
    auto index = [nx, ny](int x, int y, int z) noexcept {
        return static_cast<size_t>(x) + static_cast<size_t>(nx) *
                                             (static_cast<size_t>(y) + static_cast<size_t>(ny) * static_cast<size_t>(z));
    };
    auto load = [&](int x, int y, int z) noexcept {
        int cx = std::clamp(x, 0, nx - 1);
        int cy = std::clamp(y, 0, ny - 1);
        int cz = std::clamp(z, 0, nz - 1);
        return vel[index(cx, cy, cz)];
    };
    DivergenceStats stats;
    double sum_sq = 0.0;
    size_t cells = 0u;
    const float inv_dx = static_cast<float>(nx);
    const float inv_dy = static_cast<float>(ny);
    const float inv_dz = static_cast<float>(nz);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                float dvx;
                if (x == 0) {
                    dvx = (load(1, y, z).x - load(0, y, z).x) * inv_dx;
                } else if (x == nx - 1) {
                    dvx = (load(nx - 1, y, z).x - load(nx - 2, y, z).x) * inv_dx;
                } else {
                    dvx = (load(x + 1, y, z).x - load(x - 1, y, z).x) * 0.5f * inv_dx;
                }
                float dvy;
                if (y == 0) {
                    dvy = (load(x, 1, z).y - load(x, 0, z).y) * inv_dy;
                } else if (y == ny - 1) {
                    dvy = (load(x, ny - 1, z).y - load(x, ny - 2, z).y) * inv_dy;
                } else {
                    dvy = (load(x, y + 1, z).y - load(x, y - 1, z).y) * 0.5f * inv_dy;
                }
                float dvz;
                if (z == 0) {
                    dvz = (load(x, y, 1).z - load(x, y, 0).z) * inv_dz;
                } else if (z == nz - 1) {
                    dvz = (load(x, y, nz - 1).z - load(x, y, nz - 2).z) * inv_dz;
                } else {
                    dvz = (load(x, y, z + 1).z - load(x, y, z - 1).z) * 0.5f * inv_dz;
                }
                float divergence = dvx + dvy + dvz;
                if (std::abs(divergence) > stats.max_abs) {
                    stats.max_abs = std::abs(divergence);
                    stats.max_x = x;
                    stats.max_y = y;
                    stats.max_z = z;
                }
                sum_sq += static_cast<double>(divergence) * static_cast<double>(divergence);
                ++cells;
            }
        }
    }
    stats.rms = cells ? static_cast<float>(std::sqrt(sum_sq / static_cast<double>(cells))) : 0.0f;
    return stats;
}

}// namespace

Validation3D Solver3D::validate(Stream &stream, float density_at_frame_2) {
    auto &I = *_impl;
    auto h = read_volume_3d(I, stream, true);
    Validation3D result;
    const auto &params = I.params;
    validation::Report report;

    bool finite_ok = true;
    for (size_t i = 0u; i < I.count; ++i) {
        finite_ok &= validation::finite(h.vel[i].x) && validation::finite(h.vel[i].y) &&
                     validation::finite(h.vel[i].z) && validation::finite(h.scal[i].x) &&
                     validation::finite(h.scal[i].y) && validation::finite(h.scal[i].z) &&
                     validation::finite(h.p[i]);
    }
    report.require(finite_ok, "3D volume contains non-finite values");

    float max_speed = 0.0f, max_density = 0.0f, max_temp = 0.0f, max_fuel = 0.0f;
    float boundary_velocity = 0.0f;
    double total_density = 0.0, total_fuel = 0.0;
    const int nx = static_cast<int>(I.dims.x);
    const int ny = static_cast<int>(I.dims.y);
    const int nz = static_cast<int>(I.dims.z);
    auto index = [nx, ny](int x, int y, int z) noexcept {
        return static_cast<size_t>(x) + static_cast<size_t>(nx) *
                                             (static_cast<size_t>(y) + static_cast<size_t>(ny) * static_cast<size_t>(z));
    };
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                auto idx = index(x, y, z);
                auto v = h.vel[idx];
                auto s = h.scal[idx];
                float speed = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
                max_speed = std::max(max_speed, speed);
                max_density = std::max(max_density, s.x);
                max_temp = std::max(max_temp, s.y);
                max_fuel = std::max(max_fuel, s.z);
                total_density += static_cast<double>(s.x);
                total_fuel += static_cast<double>(s.z);
                if (x == 0 || x == nx - 1) { boundary_velocity = std::max(boundary_velocity, std::abs(v.x)); }
                if (y == 0 || y == ny - 1) { boundary_velocity = std::max(boundary_velocity, std::abs(v.y)); }
                if (z == 0 || z == nz - 1) { boundary_velocity = std::max(boundary_velocity, std::abs(v.z)); }
            }
        }
    }
    result.max_speed = max_speed;
    result.max_density = max_density;
    result.max_temperature = max_temp;
    result.max_fuel = max_fuel;
    result.boundary_velocity = boundary_velocity;
    result.total_density = total_density;
    result.total_fuel = total_fuel;
    auto div_stats = host_divergence_stats(h.vel, I.dims);
    result.max_abs_div = div_stats.max_abs;
    float pre_div_max = 0.0f;
    double pre_div_sq = 0.0;
    for (auto d : h.div) {
        pre_div_max = std::max(pre_div_max, std::abs(d));
        pre_div_sq += static_cast<double>(d) * static_cast<double>(d);
    }
    auto pre_div_rms = static_cast<float>(std::sqrt(pre_div_sq / static_cast<double>(I.count)));
    auto post_div_rms = div_stats.rms;

    report.require(max_speed <= params.vmax + 1e-3f, "3D speed exceeds vmax");
    report.require(max_density >= 0.0f && max_density <= 4.0f + 1e-3f, "3D density out of range");
    report.require(max_temp >= 0.0f && max_temp <= 4.0f + 1e-3f, "3D temperature out of range");
    report.require(max_fuel >= -1e-4f && max_fuel <= 1.0f + 1e-3f, "3D fuel out of range");
    report.require(boundary_velocity <= 1e-5f, "3D boundary normal velocity is non-zero");
    report.require(post_div_rms <= pre_div_rms * 0.85f + 1e-3f,
                   "3D pressure projection did not reduce the divergence (rms)");
    report.require(result.max_abs_div <= pre_div_max * 0.9f + 1e-3f,
                   "3D pressure projection did not reduce the peak divergence");
    report.require(total_density > 1e-2, "3D emitter produced no smoke density");
    report.require(density_at_frame_2 <= 0.0f || total_density > density_at_frame_2 * 1.02f,
                   "3D total density did not grow from frame 2 to the final frame");
    result.state_hash = state_hash(stream);
    result.ok = report.ok;
    LUISA_INFO("3D validation: {} (div max {:.4g}->{:.4g} @({}, {}, {}) rms {:.4g}->{:.4g}, "
               "max speed={:.3g}, max density={:.3g}, max temp={:.3g}, total density={:.1f} "
               "@f2={:.1f}, boundary |v|={:.3g})",
               result.ok ? "PASSED" : "FAILED", pre_div_max, result.max_abs_div,
               div_stats.max_x, div_stats.max_y, div_stats.max_z, pre_div_rms, post_div_rms,
               result.max_speed, result.max_density, result.max_temperature,
               result.total_density, density_at_frame_2, result.boundary_velocity);
    return result;
}

void Solver3D::totals(Stream &stream, double &density, double &temperature, double &fuel) {
    auto &I = *_impl;
    luisa::vector<float4> hscal(I.count);
    stream << I.scal.copy_to(luisa::span{hscal}) << synchronize();
    density = 0.0;
    temperature = 0.0;
    fuel = 0.0;
    for (auto &s : hscal) {
        density += static_cast<double>(s.x);
        temperature += static_cast<double>(s.y);
        fuel += static_cast<double>(s.z);
    }
}

uint64_t Solver3D::state_hash(Stream &stream) {
    auto &I = *_impl;
    luisa::vector<float4> hvel(I.count), hscal(I.count);
    stream << I.vel.copy_to(luisa::span{hvel})
           << I.scal.copy_to(luisa::span{hscal}) << synchronize();
    auto h = validation::hash_vector(hvel);
    h ^= validation::hash_vector(hscal) + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
    return h;
}

}// namespace eulerian
