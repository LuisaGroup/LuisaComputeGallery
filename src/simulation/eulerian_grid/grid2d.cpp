// Eulerian Grid Methods example -- 2D Stable Fluids solver (MAC staggered grid).
#include "grid2d.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/command_list.h>

#include "common_dsl.h"
#include "validation.h"

namespace eulerian {

using namespace luisa;
using namespace luisa::compute;

namespace {

constexpr uint32_t kBlock2D = 16u;

[[nodiscard]] auto make_clear_buffer_kernel() noexcept {
    return Kernel1D{[](BufferFloat buffer, UInt count) noexcept {
        set_block_size(64u, 1u, 1u);
        UInt i = dispatch_id().x;
        $if (i < count) {
            buffer.write(i, 0.0f);
        };
    }};
}

// Brush splat: modifies dye, solid and the velocity faces in place. Each thread
// only writes its own cell / face entries, so there is no cross-thread race.
[[nodiscard]] auto make_splat_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat u, BufferFloat v, BufferFloat dye, BufferFloat solid,
                       Float2 center, Float2 force, Float dye_amount, Float radius,
                       UInt mode, Float vmax, Float dye_cap) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Float ddx = 1.0f / cast<float>(nx);
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            Float sigma = max(radius, 1e-4f);
            Float inv2s2 = 1.0f / (2.0f * sigma * sigma);
            auto gauss = [&](Float px, Float py) noexcept {
                Float dx = px - center.x;
                Float dy = py - center.y;
                return exp(-(dx * dx + dy * dy) * inv2s2);
            };
            $if (ix >= 1 & ix <= nx & iy >= 1 & iy <= ny) {
                UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
                Float px = (cast<float>(ix) - 0.5f) * ddx;
                Float py = (cast<float>(iy) - 0.5f) * ddx;
                Float dx = px - center.x;
                Float dy = py - center.y;
                Bool in_radius = (dx * dx + dy * dy) <= radius * radius;
                $if (mode == 1u) {
                    $if (in_radius) {
                        solid.write(idx, 1.0f);
                        dye.write(idx, 0.0f);
                    };
                } $elif (mode == 2u) {
                    $if (in_radius) {
                        solid.write(idx, 0.0f);
                    };
                } $else {
                    $if (in_radius & (solid.read(idx) < 0.5f)) {
                        Float w = gauss(px, py);
                        dye.write(idx, clamp(dye.read(idx) + dye_amount * w, 0.0f, dye_cap));
                    };
                };
            };
            $if (mode == 0u) {
                $if (ix >= 2 & ix <= nx & iy >= 1 & iy <= ny) {
                    UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
                    UInt left = idx - 1u;
                    $if (solid.read(idx) < 0.5f & solid.read(left) < 0.5f) {
                        Float px = cast<float>(ix - 1) * ddx;
                        Float py = (cast<float>(iy) - 0.5f) * ddx;
                        Float w = gauss(px, py);
                        u.write(idx, clamp(u.read(idx) + force.x * w, -vmax, vmax));
                    };
                };
                $if (ix >= 1 & ix <= nx & iy >= 2 & iy <= ny) {
                    UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
                    UInt below = idx - W;
                    $if (solid.read(idx) < 0.5f & solid.read(below) < 0.5f) {
                        Float px = (cast<float>(ix) - 0.5f) * ddx;
                        Float py = cast<float>(iy - 1) * ddx;
                        Float w = gauss(px, py);
                        v.write(idx, clamp(v.read(idx) + force.y * w, -vmax, vmax));
                    };
                };
            };
        };
    }};
}

// Semi-Lagrangian RK2 velocity advection. Writes every padded entry (0 outside
// interior faces and on the wall faces).
[[nodiscard]] auto make_advect_velocity_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat u_in, BufferFloat v_in, BufferFloat solid,
                       BufferFloat u_out, BufferFloat v_out, Float dt, Float vmax) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Float ddx = 1.0f / cast<float>(nx);
            auto read_u = [&](Int x, Int y) noexcept {
                return u_in.read(cast<uint>(y) * W + cast<uint>(x));
            };
            auto read_v = [&](Int x, Int y) noexcept {
                return v_in.read(cast<uint>(y) * W + cast<uint>(x));
            };
            auto sample_u = [&](Float x, Float y) noexcept {
                Float gx = clamp(x / ddx + 1.0f, 1.0f, cast<float>(nx + 1));
                Float gy = clamp(y / ddx + 0.5f, 1.0f, cast<float>(ny));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx + 1);
                Int y1 = min(y0 + 1, ny);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float a = lerp(read_u(x0, y0), read_u(x1, y0), fx);
                Float b = lerp(read_u(x0, y1), read_u(x1, y1), fx);
                return lerp(a, b, fy);
            };
            auto sample_v = [&](Float x, Float y) noexcept {
                Float gx = clamp(x / ddx + 0.5f, 1.0f, cast<float>(nx));
                Float gy = clamp(y / ddx + 1.0f, 1.0f, cast<float>(ny + 1));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx);
                Int y1 = min(y0 + 1, ny + 1);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float a = lerp(read_v(x0, y0), read_v(x1, y0), fx);
                Float b = lerp(read_v(x0, y1), read_v(x1, y1), fx);
                return lerp(a, b, fy);
            };
            auto sample_vel = [&](Float x, Float y) noexcept {
                return make_float2(sample_u(x, y), sample_v(x, y));
            };
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
            Float out_u = def(0.0f);
            Float out_v = def(0.0f);
            $if (ix >= 2 & ix <= nx & iy >= 1 & iy <= ny) {
                UInt left = idx - 1u;
                $if (solid.read(idx) < 0.5f & solid.read(left) < 0.5f) {
                    Float px = cast<float>(ix - 1) * ddx;
                    Float py = (cast<float>(iy) - 0.5f) * ddx;
                    Float2 p0 = make_float2(px, py);
                    Float2 v0 = sample_vel(px, py);
                    Float2 pm = p0 - v0 * (0.5f * dt);
                    Float2 v1 = sample_vel(pm.x, pm.y);
                    Float2 pb = p0 - v1 * dt;
                    out_u = clamp(sample_u(pb.x, pb.y), -vmax, vmax);
                };
            };
            $if (ix >= 1 & ix <= nx & iy >= 2 & iy <= ny) {
                UInt below = idx - W;
                $if (solid.read(idx) < 0.5f & solid.read(below) < 0.5f) {
                    Float px = (cast<float>(ix) - 0.5f) * ddx;
                    Float py = cast<float>(iy - 1) * ddx;
                    Float2 p0 = make_float2(px, py);
                    Float2 v0 = sample_vel(px, py);
                    Float2 pm = p0 - v0 * (0.5f * dt);
                    Float2 v1 = sample_vel(pm.x, pm.y);
                    Float2 pb = p0 - v1 * dt;
                    out_v = clamp(sample_v(pb.x, pb.y), -vmax, vmax);
                };
            };
            u_out.write(idx, out_u);
            v_out.write(idx, out_v);
        };
    }};
}

// Shared semi-Lagrangian backtrace for a cell-centred scalar field.
[[nodiscard]] auto make_advect_dye_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat dye_in, BufferFloat u, BufferFloat v, BufferFloat solid,
                       BufferFloat dye_out, Float dt, Float dissipation, Float dye_cap) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Float ddx = 1.0f / cast<float>(nx);
            auto read_u = [&](Int x, Int y) noexcept {
                return u.read(cast<uint>(y) * W + cast<uint>(x));
            };
            auto read_v = [&](Int x, Int y) noexcept {
                return v.read(cast<uint>(y) * W + cast<uint>(x));
            };
            auto sample_u = [&](Float x, Float y) noexcept {
                Float gx = clamp(x / ddx + 1.0f, 1.0f, cast<float>(nx + 1));
                Float gy = clamp(y / ddx + 0.5f, 1.0f, cast<float>(ny));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx + 1);
                Int y1 = min(y0 + 1, ny);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float a = lerp(read_u(x0, y0), read_u(x1, y0), fx);
                Float b = lerp(read_u(x0, y1), read_u(x1, y1), fx);
                return lerp(a, b, fy);
            };
            auto sample_v = [&](Float x, Float y) noexcept {
                Float gx = clamp(x / ddx + 0.5f, 1.0f, cast<float>(nx));
                Float gy = clamp(y / ddx + 1.0f, 1.0f, cast<float>(ny + 1));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx);
                Int y1 = min(y0 + 1, ny + 1);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float a = lerp(read_v(x0, y0), read_v(x1, y0), fx);
                Float b = lerp(read_v(x0, y1), read_v(x1, y1), fx);
                return lerp(a, b, fy);
            };
            auto sample_cell = [&](const auto &buf, Float x, Float y) noexcept {
                Float gx = clamp(x / ddx + 0.5f, 1.0f, cast<float>(nx));
                Float gy = clamp(y / ddx + 0.5f, 1.0f, cast<float>(ny));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx);
                Int y1 = min(y0 + 1, ny);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                UInt i00 = cast<uint>(y0) * W + cast<uint>(x0);
                UInt i10 = cast<uint>(y0) * W + cast<uint>(x1);
                UInt i01 = cast<uint>(y1) * W + cast<uint>(x0);
                UInt i11 = cast<uint>(y1) * W + cast<uint>(x1);
                Float a = lerp(buf.read(i00), buf.read(i10), fx);
                Float b = lerp(buf.read(i01), buf.read(i11), fx);
                return lerp(a, b, fy);
            };
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
            Float out_val = def(0.0f);
            $if (ix >= 1 & ix <= nx & iy >= 1 & iy <= ny) {
                $if (solid.read(idx) < 0.5f) {
                    Float px = (cast<float>(ix) - 0.5f) * ddx;
                    Float py = (cast<float>(iy) - 0.5f) * ddx;
                    Float2 p0 = make_float2(px, py);
                    Float2 v0 = make_float2(sample_u(px, py), sample_v(px, py));
                    Float2 pm = p0 - v0 * (0.5f * dt);
                    Float2 v1 = make_float2(sample_u(pm.x, pm.y), sample_v(pm.x, pm.y));
                    Float2 pb = p0 - v1 * dt;
                    Float val = sample_cell(dye_in, pb.x, pb.y);
                    val = val * exp(-dissipation * dt);
                    out_val = clamp(val, 0.0f, dye_cap);
                };
            };
            dye_out.write(idx, out_val);
        };
    }};
}

// MacCormack pass 1: forward semi-Lagrangian advection into a temporary field.
[[nodiscard]] auto make_advect_dye_forward_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat dye_in, BufferFloat u, BufferFloat v, BufferFloat solid,
                       BufferFloat dye_tmp, Float dt, Float dye_cap) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Float ddx = 1.0f / cast<float>(nx);
            auto read_u = [&](Int x, Int y) noexcept {
                return u.read(cast<uint>(y) * W + cast<uint>(x));
            };
            auto read_v = [&](Int x, Int y) noexcept {
                return v.read(cast<uint>(y) * W + cast<uint>(x));
            };
            auto sample_u = [&](Float x, Float y) noexcept {
                Float gx = clamp(x / ddx + 1.0f, 1.0f, cast<float>(nx + 1));
                Float gy = clamp(y / ddx + 0.5f, 1.0f, cast<float>(ny));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx + 1);
                Int y1 = min(y0 + 1, ny);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float a = lerp(read_u(x0, y0), read_u(x1, y0), fx);
                Float b = lerp(read_u(x0, y1), read_u(x1, y1), fx);
                return lerp(a, b, fy);
            };
            auto sample_v = [&](Float x, Float y) noexcept {
                Float gx = clamp(x / ddx + 0.5f, 1.0f, cast<float>(nx));
                Float gy = clamp(y / ddx + 1.0f, 1.0f, cast<float>(ny + 1));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx);
                Int y1 = min(y0 + 1, ny + 1);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float a = lerp(read_v(x0, y0), read_v(x1, y0), fx);
                Float b = lerp(read_v(x0, y1), read_v(x1, y1), fx);
                return lerp(a, b, fy);
            };
            auto sample_cell = [&](const auto &buf, Float x, Float y) noexcept {
                Float gx = clamp(x / ddx + 0.5f, 1.0f, cast<float>(nx));
                Float gy = clamp(y / ddx + 0.5f, 1.0f, cast<float>(ny));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx);
                Int y1 = min(y0 + 1, ny);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                UInt i00 = cast<uint>(y0) * W + cast<uint>(x0);
                UInt i10 = cast<uint>(y0) * W + cast<uint>(x1);
                UInt i01 = cast<uint>(y1) * W + cast<uint>(x0);
                UInt i11 = cast<uint>(y1) * W + cast<uint>(x1);
                Float a = lerp(buf.read(i00), buf.read(i10), fx);
                Float b = lerp(buf.read(i01), buf.read(i11), fx);
                return lerp(a, b, fy);
            };
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
            Float out_val = def(0.0f);
            $if (ix >= 1 & ix <= nx & iy >= 1 & iy <= ny) {
                $if (solid.read(idx) < 0.5f) {
                    Float px = (cast<float>(ix) - 0.5f) * ddx;
                    Float py = (cast<float>(iy) - 0.5f) * ddx;
                    Float2 p0 = make_float2(px, py);
                    Float2 v0 = make_float2(sample_u(px, py), sample_v(px, py));
                    Float2 pm = p0 - v0 * (0.5f * dt);
                    Float2 v1 = make_float2(sample_u(pm.x, pm.y), sample_v(pm.x, pm.y));
                    Float2 pb = p0 - v1 * dt;
                    out_val = clamp(sample_cell(dye_in, pb.x, pb.y), 0.0f, dye_cap);
                };
            };
            dye_tmp.write(idx, out_val);
        };
    }};
}

// MacCormack pass 2: residual correction clamped to the local min/max of the
// four cell values around the backtraced position.
[[nodiscard]] auto make_advect_dye_correct_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat dye_in, BufferFloat dye_tmp, BufferFloat u, BufferFloat v,
                       BufferFloat solid, BufferFloat dye_out, Float dt, Float dissipation,
                       Float dye_cap) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Float ddx = 1.0f / cast<float>(nx);
            auto read_u = [&](Int x, Int y) noexcept {
                return u.read(cast<uint>(y) * W + cast<uint>(x));
            };
            auto read_v = [&](Int x, Int y) noexcept {
                return v.read(cast<uint>(y) * W + cast<uint>(x));
            };
            auto sample_u = [&](Float x, Float y) noexcept {
                Float gx = clamp(x / ddx + 1.0f, 1.0f, cast<float>(nx + 1));
                Float gy = clamp(y / ddx + 0.5f, 1.0f, cast<float>(ny));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx + 1);
                Int y1 = min(y0 + 1, ny);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float a = lerp(read_u(x0, y0), read_u(x1, y0), fx);
                Float b = lerp(read_u(x0, y1), read_u(x1, y1), fx);
                return lerp(a, b, fy);
            };
            auto sample_v = [&](Float x, Float y) noexcept {
                Float gx = clamp(x / ddx + 0.5f, 1.0f, cast<float>(nx));
                Float gy = clamp(y / ddx + 1.0f, 1.0f, cast<float>(ny + 1));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx);
                Int y1 = min(y0 + 1, ny + 1);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                Float a = lerp(read_v(x0, y0), read_v(x1, y0), fx);
                Float b = lerp(read_v(x0, y1), read_v(x1, y1), fx);
                return lerp(a, b, fy);
            };
            auto sample_cell = [&](const auto &buf, Float x, Float y) noexcept {
                Float gx = clamp(x / ddx + 0.5f, 1.0f, cast<float>(nx));
                Float gy = clamp(y / ddx + 0.5f, 1.0f, cast<float>(ny));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx);
                Int y1 = min(y0 + 1, ny);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                UInt i00 = cast<uint>(y0) * W + cast<uint>(x0);
                UInt i10 = cast<uint>(y0) * W + cast<uint>(x1);
                UInt i01 = cast<uint>(y1) * W + cast<uint>(x0);
                UInt i11 = cast<uint>(y1) * W + cast<uint>(x1);
                Float a = lerp(buf.read(i00), buf.read(i10), fx);
                Float b = lerp(buf.read(i01), buf.read(i11), fx);
                return lerp(a, b, fy);
            };
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
            Float out_val = def(0.0f);
            $if (ix >= 1 & ix <= nx & iy >= 1 & iy <= ny) {
                $if (solid.read(idx) < 0.5f) {
                    Float px = (cast<float>(ix) - 0.5f) * ddx;
                    Float py = (cast<float>(iy) - 0.5f) * ddx;
                    Float2 p0 = make_float2(px, py);
                    Float2 v0 = make_float2(sample_u(px, py), sample_v(px, py));
                    Float2 pm = p0 - v0 * (0.5f * dt);
                    Float2 v1 = make_float2(sample_u(pm.x, pm.y), sample_v(pm.x, pm.y));
                    Float2 pb = p0 - v1 * dt;
                    Float2 vf = make_float2(sample_u(pb.x, pb.y), sample_v(pb.x, pb.y));
                    Float2 pf = pb + vf * dt;
                    Float phi_hat = dye_tmp.read(idx);
                    Float phi_hat_back = sample_cell(dye_tmp, pf.x, pf.y);
                    Float phi_n = dye_in.read(idx);
                    Float corrected = phi_hat + 0.5f * (phi_n - phi_hat_back);
                    // Min/max limiter around the backtraced cell.
                    Float gx = clamp(pb.x / ddx + 0.5f, 1.0f, cast<float>(nx));
                    Float gy = clamp(pb.y / ddx + 0.5f, 1.0f, cast<float>(ny));
                    Int x0 = cast<int>(floor(gx));
                    Int y0 = cast<int>(floor(gy));
                    Int x1 = min(x0 + 1, nx);
                    Int y1 = min(y0 + 1, ny);
                    UInt i00 = cast<uint>(y0) * W + cast<uint>(x0);
                    UInt i10 = cast<uint>(y0) * W + cast<uint>(x1);
                    UInt i01 = cast<uint>(y1) * W + cast<uint>(x0);
                    UInt i11 = cast<uint>(y1) * W + cast<uint>(x1);
                    Float v00 = dye_in.read(i00);
                    Float v10 = dye_in.read(i10);
                    Float v01 = dye_in.read(i01);
                    Float v11 = dye_in.read(i11);
                    Float lo = min(min(v00, v10), min(v01, v11));
                    Float hi = max(max(v00, v10), max(v01, v11));
                    corrected = clamp(corrected, lo, hi);
                    corrected = corrected * exp(-dissipation * dt);
                    out_val = clamp(corrected, 0.0f, dye_cap);
                };
            };
            dye_out.write(idx, out_val);
        };
    }};
}

[[nodiscard]] auto make_buoyancy_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat v, BufferFloat dye, BufferFloat solid, Float dt,
                       Float buoyancy, Float gravity, Float drag, Float vmax) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            $if (ix >= 1 & ix <= nx & iy >= 2 & iy <= ny) {
                UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
                UInt below = idx - W;
                $if (solid.read(idx) < 0.5f & solid.read(below) < 0.5f) {
                    Float dye_mean = 0.5f * (dye.read(idx) + dye.read(below));
                    Float val = v.read(idx) + (buoyancy * dye_mean - gravity) * dt;
                    val = val * exp(-drag * dt);
                    v.write(idx, clamp(val, -vmax, vmax));
                };
            };
        };
    }};
}

[[nodiscard]] auto make_curl_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat u, BufferFloat v, BufferFloat curl, Float dx) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
            Float out = def(0.0f);
            $if (ix >= 1 & ix <= nx & iy >= 1 & iy <= ny) {
                auto vc = [&](Int cx, Int cy) noexcept {
                    Int x = clamp(cx, 1, nx);
                    Int y = clamp(cy, 1, ny);
                    UInt i0 = cast<uint>(y) * W + cast<uint>(x);
                    return 0.5f * (v.read(i0) + v.read(i0 + W));
                };
                auto uc = [&](Int cx, Int cy) noexcept {
                    Int x = clamp(cx, 1, nx);
                    Int y = clamp(cy, 1, ny);
                    UInt i0 = cast<uint>(y) * W + cast<uint>(x);
                    return 0.5f * (u.read(i0) + u.read(i0 + 1u));
                };
                Float dvdx = (vc(ix + 1, iy) - vc(ix - 1, iy)) / (2.0f * dx);
                Float dudy = (uc(ix, iy + 1) - uc(ix, iy - 1)) / (2.0f * dx);
                out = dvdx - dudy;
            };
            curl.write(idx, out);
        };
    }};
}

[[nodiscard]] auto make_vorticity_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat u, BufferFloat v, BufferFloat solid, BufferFloat curl,
                       Float dt, Float eps, Float vmax) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Float ddx = 1.0f / cast<float>(nx);
            auto curl_at = [&](Int x, Int y) noexcept {
                Int cx = clamp(x, 1, nx);
                Int cy = clamp(y, 1, ny);
                return curl.read(cast<uint>(cy) * W + cast<uint>(cx));
            };
            auto force_at = [&](Int cx, Int cy) noexcept {
                Float wl = curl_at(cx - 1, cy);
                Float wr = curl_at(cx + 1, cy);
                Float wd = curl_at(cx, cy - 1);
                Float wu = curl_at(cx, cy + 1);
                Float gx = (wr - wl) / (2.0f * ddx);
                Float gy = (wu - wd) / (2.0f * ddx);
                Float glen = sqrt(gx * gx + gy * gy) + 1e-5f;
                Float nxv = gx / glen;
                Float nyv = gy / glen;
                Float omega = curl_at(cx, cy);
                return make_float2(eps * nyv * omega, -eps * nxv * omega);
            };
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
            $if (ix >= 2 & ix <= nx & iy >= 1 & iy <= ny) {
                UInt left = idx - 1u;
                $if (solid.read(idx) < 0.5f & solid.read(left) < 0.5f) {
                    Float2 f0 = force_at(ix - 1, iy);
                    Float2 f1 = force_at(ix, iy);
                    Float val = u.read(idx) + 0.5f * (f0.x + f1.x) * dt;
                    u.write(idx, clamp(val, -vmax, vmax));
                };
            };
            $if (ix >= 1 & ix <= nx & iy >= 2 & iy <= ny) {
                UInt below = idx - W;
                $if (solid.read(idx) < 0.5f & solid.read(below) < 0.5f) {
                    Float2 f0 = force_at(ix, iy - 1);
                    Float2 f1 = force_at(ix, iy);
                    Float val = v.read(idx) + 0.5f * (f0.y + f1.y) * dt;
                    v.write(idx, clamp(val, -vmax, vmax));
                };
            };
        };
    }};
}

[[nodiscard]] auto make_divergence_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat u, BufferFloat v, BufferFloat solid, BufferFloat div,
                       Float dx) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
            Float out = def(0.0f);
            $if (ix >= 1 & ix <= nx & iy >= 1 & iy <= ny) {
                $if (solid.read(idx) < 0.5f) {
                    out = (u.read(idx + 1u) - u.read(idx) +
                           v.read(idx + W) - v.read(idx)) /
                          dx;
                };
            };
            div.write(idx, out);
        };
    }};
}

[[nodiscard]] auto make_pressure_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat p, BufferFloat div, BufferFloat solid, UInt parity,
                       Float dx) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            $if (ix >= 1 & ix <= nx & iy >= 1 & iy <= ny) {
                UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
                $if ((solid.read(idx) < 0.5f) & (((uv.x + uv.y) & 1u) == parity)) {
                    Float c = p.read(idx);
                    auto nb = [&](Int x, Int y) noexcept {
                        UInt i2 = cast<uint>(y) * W + cast<uint>(x);
                        return ite(solid.read(i2) > 0.5f, c, p.read(i2));
                    };
                    Float sum = nb(ix - 1, iy) + nb(ix + 1, iy) +
                                nb(ix, iy - 1) + nb(ix, iy + 1);
                    Float p_old = c;
                    Float gs = 0.25f * (sum - dx * dx * div.read(idx));
                    Float val = p_old + 1.9f * (gs - p_old);
                    p.write(idx, val);
                };
            };
        };
    }};
}

[[nodiscard]] auto make_project_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat u, BufferFloat v, BufferFloat p, BufferFloat solid,
                       Float dx, Float vmax) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
            Float out_u = def(0.0f);
            Float out_v = def(0.0f);
            $if (ix >= 2 & ix <= nx & iy >= 1 & iy <= ny) {
                UInt left = idx - 1u;
                $if (solid.read(idx) < 0.5f & solid.read(left) < 0.5f) {
                    Float val = u.read(idx) - (p.read(idx) - p.read(left)) / dx;
                    out_u = clamp(val, -vmax, vmax);
                };
            };
            $if (ix >= 1 & ix <= nx & iy >= 2 & iy <= ny) {
                UInt below = idx - W;
                $if (solid.read(idx) < 0.5f & solid.read(below) < 0.5f) {
                    Float val = v.read(idx) - (p.read(idx) - p.read(below)) / dx;
                    out_v = clamp(val, -vmax, vmax);
                };
            };
            u.write(idx, out_u);
            v.write(idx, out_v);
        };
    }};
}

[[nodiscard]] auto make_boundary_kernel_2d() noexcept {
    return Kernel2D{[](BufferFloat u, BufferFloat v, BufferFloat solid, Float vmax) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            Int nx = cast<int>(W) - 2;
            Int ny = cast<int>(size.y) - 2;
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
            Float out_u = def(0.0f);
            Float out_v = def(0.0f);
            $if (ix >= 2 & ix <= nx & iy >= 1 & iy <= ny) {
                $if (solid.read(idx) < 0.5f & solid.read(idx - 1u) < 0.5f) {
                    out_u = clamp(u.read(idx), -vmax, vmax);
                };
            };
            $if (ix >= 1 & ix <= nx & iy >= 2 & iy <= ny) {
                $if (solid.read(idx) < 0.5f & solid.read(idx - W) < 0.5f) {
                    out_v = clamp(v.read(idx), -vmax, vmax);
                };
            };
            u.write(idx, out_u);
            v.write(idx, out_v);
        };
    }};
}

[[nodiscard]] auto make_display2d_kernel() noexcept {
    auto fire = make_fire_ramp();
    auto ink = make_ink_ramp();
    auto ember = make_ember_ramp();
    auto diverging = make_diverging_ramp();
    return Kernel2D{[fire, ink, ember, diverging](
                        BufferFloat dye, BufferFloat u, BufferFloat v, BufferFloat p,
                        BufferFloat curl, BufferFloat div, BufferFloat solid,
                        ImageFloat out, UInt view, UInt palette, UInt grid_n) noexcept {
        set_block_size(kBlock2D, kBlock2D, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = grid_n + 2u;
            Int nx = cast<int>(grid_n);
            Int ny = cast<int>(grid_n);
            Float ux = (cast<float>(uv.x) + 0.5f) / cast<float>(size.x);
            Float uy = 1.0f - (cast<float>(uv.y) + 0.5f) / cast<float>(size.y);
            auto bilinear = [&](const auto &buf, Float x, Float y) noexcept {
                Float gx = clamp(x * cast<float>(nx) + 0.5f, 1.0f, cast<float>(nx));
                Float gy = clamp(y * cast<float>(ny) + 0.5f, 1.0f, cast<float>(ny));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx);
                Int y1 = min(y0 + 1, ny);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                UInt i00 = cast<uint>(y0) * W + cast<uint>(x0);
                UInt i10 = cast<uint>(y0) * W + cast<uint>(x1);
                UInt i01 = cast<uint>(y1) * W + cast<uint>(x0);
                UInt i11 = cast<uint>(y1) * W + cast<uint>(x1);
                Float a = lerp(buf.read(i00), buf.read(i10), fx);
                Float b = lerp(buf.read(i01), buf.read(i11), fx);
                return lerp(a, b, fy);
            };
            auto sample_u_world = [&](Float x, Float y) noexcept {
                Float gx = clamp(x * cast<float>(nx) + 1.0f, 1.0f, cast<float>(nx + 1));
                Float gy = clamp(y * cast<float>(ny) + 0.5f, 1.0f, cast<float>(ny));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx + 1);
                Int y1 = min(y0 + 1, ny);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                UInt i00 = cast<uint>(y0) * W + cast<uint>(x0);
                UInt i10 = cast<uint>(y0) * W + cast<uint>(x1);
                UInt i01 = cast<uint>(y1) * W + cast<uint>(x0);
                UInt i11 = cast<uint>(y1) * W + cast<uint>(x1);
                Float a = lerp(u.read(i00), u.read(i10), fx);
                Float b = lerp(u.read(i01), u.read(i11), fx);
                return lerp(a, b, fy);
            };
            auto sample_v_world = [&](Float x, Float y) noexcept {
                Float gx = clamp(x * cast<float>(nx) + 0.5f, 1.0f, cast<float>(nx));
                Float gy = clamp(y * cast<float>(ny) + 1.0f, 1.0f, cast<float>(ny + 1));
                Int x0 = cast<int>(floor(gx));
                Int y0 = cast<int>(floor(gy));
                Int x1 = min(x0 + 1, nx);
                Int y1 = min(y0 + 1, ny + 1);
                Float fx = gx - cast<float>(x0);
                Float fy = gy - cast<float>(y0);
                UInt i00 = cast<uint>(y0) * W + cast<uint>(x0);
                UInt i10 = cast<uint>(y0) * W + cast<uint>(x1);
                UInt i01 = cast<uint>(y1) * W + cast<uint>(x0);
                UInt i11 = cast<uint>(y1) * W + cast<uint>(x1);
                Float a = lerp(v.read(i00), v.read(i10), fx);
                Float b = lerp(v.read(i01), v.read(i11), fx);
                return lerp(a, b, fy);
            };
            Int cx = clamp(cast<int>(floor(ux * cast<float>(nx))) + 1, 1, nx);
            Int cy = clamp(cast<int>(floor(uy * cast<float>(ny))) + 1, 1, ny);
            Bool is_solid = solid.read(cast<uint>(cy) * W + cast<uint>(cx)) > 0.5f;
            Float3 col = def(make_float3(0.012f, 0.016f, 0.032f));
            $if (is_solid) {
                col = make_float3(0.14f, 0.15f, 0.18f);
            } $else {
                $if (view == 0u) {
                    Float d = bilinear(dye, ux, uy);
                    Float t = 1.0f - exp(-d * 0.75f);
                    $if (palette == 0u) {
                        col = ink(t);
                    } $elif (palette == 1u) {
                        col = fire(t);
                    } $else {
                        col = ember(t);
                    };
                } $elif (view == 1u) {
                    Float su = sample_u_world(ux, uy);
                    Float sv = sample_v_world(ux, uy);
                    Float speed = sqrt(su * su + sv * sv);
                    Float t = 1.0f - exp(-speed * 0.8f);
                    col = ink(t);
                } $elif (view == 2u) {
                    Float pv = bilinear(p, ux, uy);
                    Float t = saturate(0.5f + 0.5f * clamp(pv * 0.15f, -1.0f, 1.0f));
                    col = diverging(t);
                } $elif (view == 3u) {
                    Float w = bilinear(curl, ux, uy);
                    Float t = saturate(0.5f + 0.5f * clamp(w * 0.6f, -1.0f, 1.0f));
                    col = diverging(t);
                } $else {
                    Float dv = bilinear(div, ux, uy);
                    Float t = saturate(0.5f + 0.5f * clamp(dv * 0.05f, -1.0f, 1.0f));
                    col = diverging(t);
                };
            };
            out.write(uv, make_float4(col, 1.0f));
        };
    }};
}

[[nodiscard]] double compute_pressure_residual(const luisa::vector<float> &hp,
                                               const luisa::vector<float> &hdiv,
                                               const luisa::vector<float> &hsolid,
                                               int nx, float dx) noexcept {
    auto W = static_cast<size_t>(nx + 2);
    auto at = [W](int x, int y) noexcept { return static_cast<size_t>(y) * W + static_cast<size_t>(x); };
    double sum_sq = 0.0;
    size_t count = 0u;
    for (int y = 1; y <= nx; ++y) {
        for (int x = 1; x <= nx; ++x) {
            auto idx = at(x, y);
            if (hsolid[idx] > 0.5f) { continue; }
            auto pc = static_cast<double>(hp[idx]);
            auto nb = [&](int px, int py) noexcept {
                auto i2 = at(px, py);
                return hsolid[i2] > 0.5f ? pc : static_cast<double>(hp[i2]);
            };
            double lap = (nb(x - 1, y) + nb(x + 1, y) + nb(x, y - 1) + nb(x, y + 1) - 4.0 * pc) /
                         (static_cast<double>(dx) * static_cast<double>(dx));
            double residual = lap - static_cast<double>(hdiv[idx]);
            sum_sq += residual * residual;
            ++count;
        }
    }
    return count ? std::sqrt(sum_sq / static_cast<double>(count)) : 0.0;
}

}// namespace

struct Solver2D::Impl {
    Device &device;
    uint32_t res;
    uint32_t width;
    uint32_t height;
    float dx;
    uint32_t seed;
    Solver2DParams params;

    Buffer<float> u;
    Buffer<float> v;
    Buffer<float> dye;
    Buffer<float> u_next;
    Buffer<float> v_next;
    Buffer<float> dye_next;
    Buffer<float> dye_tmp;
    Buffer<float> p;
    Buffer<float> div;
    Buffer<float> curl;
    Buffer<float> solid;

    using ClearShader = Shader1D<Buffer<float>, uint>;
    using SplatShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
                                 float2, float2, float, float, uint, float, float>;
    using AdvectVelShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
                                     Buffer<float>, float, float>;
    using AdvectDyeShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
                                     Buffer<float>, float, float, float>;
    using AdvectDyeFwdShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
                                        Buffer<float>, float, float>;
    using AdvectDyeCorrShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
                                         Buffer<float>, Buffer<float>, float, float, float>;
    using BuoyancyShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>,
                                    float, float, float, float, float>;
    using CurlShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, float>;
    using VorticityShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
                                     float, float, float>;
    using DivergenceShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>, float>;
    using PressureShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, uint, float>;
    using ProjectShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
                                   float, float>;
    using BoundaryShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, float>;
    using DisplayShader = Shader2D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
                                   Buffer<float>, Buffer<float>, Buffer<float>, Image<float>,
                                   uint, uint, uint>;

    ClearShader clear;
    SplatShader splat;
    AdvectVelShader advect_vel;
    AdvectDyeShader advect_dye;
    AdvectDyeFwdShader advect_dye_fwd;
    AdvectDyeCorrShader advect_dye_corr;
    BuoyancyShader buoyancy;
    CurlShader curl_shader;
    VorticityShader vorticity;
    DivergenceShader divergence;
    PressureShader pressure;
    ProjectShader project;
    BoundaryShader boundary;
    DisplayShader display;

    Impl(Device &d, uint32_t resolution, uint32_t seed_) noexcept
        : device{d},
          res{resolution},
          width{resolution + 2u},
          height{resolution + 2u},
          dx{1.0f / static_cast<float>(resolution)},
          seed{seed_},
          u{d.create_buffer<float>(static_cast<size_t>(resolution + 2u) * (resolution + 2u))},
          v{d.create_buffer<float>(static_cast<size_t>(resolution + 2u) * (resolution + 2u))},
          dye{d.create_buffer<float>(static_cast<size_t>(resolution + 2u) * (resolution + 2u))},
          u_next{d.create_buffer<float>(static_cast<size_t>(resolution + 2u) * (resolution + 2u))},
          v_next{d.create_buffer<float>(static_cast<size_t>(resolution + 2u) * (resolution + 2u))},
          dye_next{d.create_buffer<float>(static_cast<size_t>(resolution + 2u) * (resolution + 2u))},
          dye_tmp{d.create_buffer<float>(static_cast<size_t>(resolution + 2u) * (resolution + 2u))},
          p{d.create_buffer<float>(static_cast<size_t>(resolution + 2u) * (resolution + 2u))},
          div{d.create_buffer<float>(static_cast<size_t>(resolution + 2u) * (resolution + 2u))},
          curl{d.create_buffer<float>(static_cast<size_t>(resolution + 2u) * (resolution + 2u))},
          solid{d.create_buffer<float>(static_cast<size_t>(resolution + 2u) * (resolution + 2u))},
          clear{d.compile(make_clear_buffer_kernel())},
          splat{d.compile(make_splat_kernel_2d())},
          advect_vel{d.compile(make_advect_velocity_kernel_2d())},
          advect_dye{d.compile(make_advect_dye_kernel_2d())},
          advect_dye_fwd{d.compile(make_advect_dye_forward_kernel_2d())},
          advect_dye_corr{d.compile(make_advect_dye_correct_kernel_2d())},
          buoyancy{d.compile(make_buoyancy_kernel_2d())},
          curl_shader{d.compile(make_curl_kernel_2d())},
          vorticity{d.compile(make_vorticity_kernel_2d())},
          divergence{d.compile(make_divergence_kernel_2d())},
          pressure{d.compile(make_pressure_kernel_2d())},
          project{d.compile(make_project_kernel_2d())},
          boundary{d.compile(make_boundary_kernel_2d())},
          display{d.compile(make_display2d_kernel())} {}

    [[nodiscard]] size_t cell_count() const noexcept {
        return static_cast<size_t>(width) * height;
    }
};

Solver2D::Solver2D(Device &device, uint32_t resolution, uint32_t seed)
    : _impl{luisa::make_unique<Impl>(device, resolution, seed)} {}

Solver2D::~Solver2D() = default;
Solver2D::Solver2D(Solver2D &&) noexcept = default;
Solver2D &Solver2D::operator=(Solver2D &&) noexcept = default;

uint32_t Solver2D::resolution() const noexcept { return _impl->res; }
Solver2DParams &Solver2D::params() noexcept { return _impl->params; }
const Solver2DParams &Solver2D::params() const noexcept { return _impl->params; }
uint32_t Solver2D::seed() const noexcept { return _impl->seed; }

void Solver2D::reset(Stream &stream) {
    auto &I = *_impl;
    const auto W = I.width;
    const auto H = I.height;
    const auto nx = static_cast<int>(I.res);
    const auto ny = static_cast<int>(I.res);
    const float dx = I.dx;
    const auto total = I.cell_count();
    luisa::vector<float> hu(total, 0.0f);
    luisa::vector<float> hv(total, 0.0f);
    luisa::vector<float> hdye(total, 0.0f);
    luisa::vector<float> hp(total, 0.0f);
    luisa::vector<float> hdiv(total, 0.0f);
    luisa::vector<float> hcurl(total, 0.0f);
    luisa::vector<float> hsolid(total, 0.0f);
    auto at = [W](int x, int y) noexcept { return static_cast<size_t>(y) * W + static_cast<size_t>(x); };

    for (int y = 0; y < static_cast<int>(H); ++y) {
        for (int x = 0; x < static_cast<int>(W); ++x) {
            if (x == 0 || x == static_cast<int>(W) - 1 || y == 0 || y == static_cast<int>(H) - 1) {
                hsolid[at(x, y)] = 1.0f;
            }
        }
    }
    // Floating obstacle bar in the middle of the domain.
    auto ox0 = static_cast<int>(0.42f * static_cast<float>(nx));
    auto ox1 = static_cast<int>(0.58f * static_cast<float>(nx));
    auto oy0 = static_cast<int>(0.31f * static_cast<float>(ny));
    auto oy1 = static_cast<int>(0.37f * static_cast<float>(ny));
    for (int y = oy0; y <= oy1; ++y) {
        for (int x = ox0; x <= ox1; ++x) { hsolid[at(x, y)] = 1.0f; }
    }
    // Deterministic seeded dye puffs (seed jitters the puff positions slightly).
    auto seed_offset = [&](uint32_t k) noexcept {
        uint32_t h = I.seed * 747796405u + k * 2891336453u + 12345u;
        h ^= h >> 16u;
        h *= 2246822519u;
        h ^= h >> 13u;
        return static_cast<float>(h & 0xffffu) / 65535.0f;
    };
    auto add_puff = [&](float cx, float cy, float radius, float amount) {
        for (int y = 1; y <= ny; ++y) {
            for (int x = 1; x <= nx; ++x) {
                auto idx = at(x, y);
                if (hsolid[idx] > 0.5f) { continue; }
                float px = (static_cast<float>(x) - 0.5f) * dx;
                float py = (static_cast<float>(y) - 0.5f) * dx;
                float ddx = px - cx;
                float ddy = py - cy;
                float d2 = ddx * ddx + ddy * ddy;
                hdye[idx] += amount * std::exp(-d2 / (2.0f * radius * radius));
            }
        }
    };
    add_puff(0.30f + 0.05f * (seed_offset(1u) - 0.5f), 0.36f, 0.065f, 1.0f);
    add_puff(0.70f - 0.05f * (seed_offset(2u) - 0.5f), 0.50f, 0.060f, 0.8f);
    add_puff(0.50f, 0.10f, 0.050f, 0.7f);
    auto dye_cap = I.params.dye_cap;
    for (int y = 1; y <= ny; ++y) {
        for (int x = 1; x <= nx; ++x) {
            auto idx = at(x, y);
            hdye[idx] = std::clamp(hdye[idx], 0.0f, dye_cap);
        }
    }

    stream << I.u.copy_from(luisa::span{hu})
           << I.v.copy_from(luisa::span{hv})
           << I.dye.copy_from(luisa::span{hdye})
           << I.p.copy_from(luisa::span{hp})
           << I.div.copy_from(luisa::span{hdiv})
           << I.curl.copy_from(luisa::span{hcurl})
           << I.solid.copy_from(luisa::span{hsolid});
}

void Solver2D::clear_dye(Stream &stream) {
    auto &I = *_impl;
    auto count = static_cast<uint32_t>(I.cell_count());
    stream << I.clear(I.dye, count).dispatch(count);
}

void Solver2D::step(Stream &stream) {
    auto &I = *_impl;
    const auto W = I.width;
    const auto H = I.height;
    const auto &params = I.params;
    CommandList cmdlist;
    for (uint32_t substep = 0u; substep < params.substeps; ++substep) {
        // 1. Advect velocity (semi-Lagrangian RK2) into the next buffers.
        cmdlist << I.advect_vel(I.u, I.v, I.solid, I.u_next, I.v_next, params.dt, params.vmax)
                       .dispatch(W, H);
        // 2. Advect dye with the freshly advected velocity field.
        if (params.advection == 1u) {
            cmdlist << I.advect_dye_fwd(I.dye, I.u_next, I.v_next, I.solid, I.dye_tmp,
                                        params.dt, params.dye_cap)
                           .dispatch(W, H)
                    << I.advect_dye_corr(I.dye, I.dye_tmp, I.u_next, I.v_next, I.solid,
                                         I.dye_next, params.dt, params.dye_dissipation,
                                         params.dye_cap)
                           .dispatch(W, H);
        } else {
            cmdlist << I.advect_dye(I.dye, I.u_next, I.v_next, I.solid, I.dye_next,
                                    params.dt, params.dye_dissipation, params.dye_cap)
                           .dispatch(W, H);
        }
        std::swap(I.u, I.u_next);
        std::swap(I.v, I.v_next);
        std::swap(I.dye, I.dye_next);
        // 3. Body forces (buoyancy from dye, gravity, drag).
        cmdlist << I.buoyancy(I.v, I.dye, I.solid, params.dt, params.buoyancy,
                              params.gravity, params.drag, params.vmax)
                       .dispatch(W, H);
        // 4. Curl + vorticity confinement.
        cmdlist << I.curl_shader(I.u, I.v, I.curl, I.dx).dispatch(W, H)
                << I.vorticity(I.u, I.v, I.solid, I.curl, params.dt, params.vorticity,
                               params.vmax)
                       .dispatch(W, H);
        // 5. Divergence.
        cmdlist << I.divergence(I.u, I.v, I.solid, I.div, I.dx).dispatch(W, H);
        // 6. Pressure projection (red-black Gauss-Seidel, warm-started p).
        for (uint32_t iter = 0u; iter < params.pressure_iterations; ++iter) {
            cmdlist << I.pressure(I.p, I.div, I.solid, 0u, I.dx).dispatch(W, H)
                    << I.pressure(I.p, I.div, I.solid, 1u, I.dx).dispatch(W, H);
        }
        // 7. Subtract pressure gradient + enforce boundaries.
        cmdlist << I.project(I.u, I.v, I.p, I.solid, I.dx, params.vmax).dispatch(W, H)
                << I.boundary(I.u, I.v, I.solid, params.vmax).dispatch(W, H);
    }
    stream << cmdlist.commit();
}

void Solver2D::splat(Stream &stream, const Brush2D &brush) {
    auto &I = *_impl;
    stream << I.splat(I.u, I.v, I.dye, I.solid, brush.center, brush.force, brush.dye,
                      brush.radius, brush.mode, I.params.vmax, I.params.dye_cap)
                  .dispatch(I.width, I.height);
}

void Solver2D::render(Stream &stream, Image<float> &output) {
    auto &I = *_impl;
    stream << I.display(I.dye, I.u, I.v, I.p, I.curl, I.div, I.solid, output,
                        I.params.field_view, I.params.palette, I.res)
                  .dispatch(output.size());
}

namespace {

struct HostFields2D {
    luisa::vector<float> u, v, dye, p, div, solid;
};

[[nodiscard]] HostFields2D read_fields_2d(Solver2D::Impl &I, Stream &stream, bool include_pressure) {
    HostFields2D f;
    f.u.resize(I.cell_count());
    f.v.resize(I.cell_count());
    f.dye.resize(I.cell_count());
    f.solid.resize(I.cell_count());
    stream << I.u.copy_to(luisa::span{f.u})
           << I.v.copy_to(luisa::span{f.v})
           << I.dye.copy_to(luisa::span{f.dye})
           << I.solid.copy_to(luisa::span{f.solid});
    if (include_pressure) {
        f.p.resize(I.cell_count());
        f.div.resize(I.cell_count());
        stream << I.p.copy_to(luisa::span{f.p})
               << I.div.copy_to(luisa::span{f.div});
    }
    stream << synchronize();
    return f;
}

}// namespace

float Solver2D::total_dye(Stream &stream) {
    auto &I = *_impl;
    luisa::vector<float> hdye(I.cell_count());
    stream << I.dye.copy_to(luisa::span{hdye}) << synchronize();
    auto W = I.width;
    const auto nx = static_cast<int>(I.res);
    double total = 0.0;
    for (int y = 1; y <= nx; ++y) {
        for (int x = 1; x <= nx; ++x) {
            total += static_cast<double>(hdye[static_cast<size_t>(y) * W + static_cast<size_t>(x)]);
        }
    }
    return static_cast<float>(total);
}

uint64_t Solver2D::state_hash(Stream &stream) {
    auto &I = *_impl;
    auto f = read_fields_2d(I, stream, false);
    auto mix = [](uint64_t h, uint64_t v) noexcept {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
        return h;
    };
    uint64_t h = validation::hash_vector(f.u);
    h = mix(h, validation::hash_vector(f.v));
    h = mix(h, validation::hash_vector(f.dye));
    h = mix(h, validation::hash_vector(f.solid));
    return h;
}

Validation2D Solver2D::validate(Stream &stream, float total_dye_mid) {
    auto &I = *_impl;
    auto f = read_fields_2d(I, stream, true);
    Validation2D result;
    result.total_dye_mid = total_dye_mid;
    const auto W = I.width;
    const auto H = I.height;
    const auto nx = static_cast<int>(I.res);
    const auto ny = static_cast<int>(I.res);
    const float dx = I.dx;
    const auto &params = I.params;
    auto at = [W](int x, int y) noexcept { return static_cast<size_t>(y) * W + static_cast<size_t>(x); };

    validation::Report report;
    bool finite_ok = true;
    for (size_t i = 0u; i < I.cell_count(); ++i) {
        finite_ok &= validation::finite(f.u[i]) && validation::finite(f.v[i]) &&
                     validation::finite(f.dye[i]) && validation::finite(f.p[i]) &&
                     validation::finite(f.solid[i]);
    }
    report.require(finite_ok, "2D field contains non-finite values");

    float max_u = 0.0f, max_v = 0.0f, max_dye = 0.0f;
    float max_solid_face = 0.0f, max_solid_dye = 0.0f;
    double total_dye_final = 0.0;
    for (int y = 0; y < static_cast<int>(H); ++y) {
        for (int x = 0; x < static_cast<int>(W); ++x) {
            auto idx = at(x, y);
            max_u = std::max(max_u, std::abs(f.u[idx]));
            max_v = std::max(max_v, std::abs(f.v[idx]));
            bool u_valid_face = (x >= 2 && x <= nx && y >= 1 && y <= ny);
            bool v_valid_face = (x >= 1 && x <= nx && y >= 2 && y <= ny);
            if (u_valid_face) {
                bool blocked = f.solid[idx] > 0.5f || f.solid[idx - 1u] > 0.5f;
                if (blocked) { max_solid_face = std::max(max_solid_face, std::abs(f.u[idx])); }
            } else if (x > 0 && x < static_cast<int>(W) - 1 && y > 0 && y < static_cast<int>(H) - 1) {
                max_solid_face = std::max(max_solid_face, std::abs(f.u[idx]));
            }
            if (v_valid_face) {
                bool blocked = f.solid[idx] > 0.5f || f.solid[idx - W] > 0.5f;
                if (blocked) { max_solid_face = std::max(max_solid_face, std::abs(f.v[idx])); }
            } else if (x > 0 && x < static_cast<int>(W) - 1 && y > 0 && y < static_cast<int>(H) - 1) {
                max_solid_face = std::max(max_solid_face, std::abs(f.v[idx]));
            }
            if (x >= 1 && x <= nx && y >= 1 && y <= ny) {
                max_dye = std::max(max_dye, std::abs(f.dye[idx]));
                if (f.solid[idx] > 0.5f) {
                    max_solid_dye = std::max(max_solid_dye, std::abs(f.dye[idx]));
                } else {
                    total_dye_final += static_cast<double>(f.dye[idx]);
                }
            }
        }
    }
    result.max_abs_u = max_u;
    result.max_abs_v = max_v;
    result.max_dye = max_dye;
    result.total_dye_final = static_cast<float>(total_dye_final);

    // Incompressibility: recompute the divergence from the projected faces and
    // compare it with the pre-projection divergence stored in the div buffer.
    float max_div = 0.0f;
    float max_pre_div = 0.0f;
    int max_div_x = 0, max_div_y = 0;
    double post_sq = 0.0, pre_sq = 0.0;
    size_t fluid_cells = 0u;
    for (int y = 1; y <= ny; ++y) {
        for (int x = 1; x <= nx; ++x) {
            auto idx = at(x, y);
            if (f.solid[idx] > 0.5f) { continue; }
            float div = (f.u[idx + 1u] - f.u[idx] + f.v[idx + W] - f.v[idx]) / dx;
            if (std::abs(div) > max_div) { max_div = std::abs(div); max_div_x = x; max_div_y = y; }
            post_sq += static_cast<double>(div) * static_cast<double>(div);
            float pre = f.div[idx];
            max_pre_div = std::max(max_pre_div, std::abs(pre));
            pre_sq += static_cast<double>(pre) * static_cast<double>(pre);
            ++fluid_cells;
        }
    }
    float post_rms = fluid_cells ? static_cast<float>(std::sqrt(post_sq / static_cast<double>(fluid_cells))) : 0.0f;
    float pre_rms = fluid_cells ? static_cast<float>(std::sqrt(pre_sq / static_cast<double>(fluid_cells))) : 0.0f;
    result.max_abs_div = max_div;

    report.require(max_u <= params.vmax + 1e-3f, "2D |u| exceeds vmax");
    report.require(max_v <= params.vmax + 1e-3f, "2D |v| exceeds vmax");
    report.require(max_dye >= -1e-4f && max_dye <= params.dye_cap + 1e-3f, "2D dye outside [0, dye_cap]");
    report.require(max_solid_face <= 1e-5f, "2D solid-adjacent normal velocity is non-zero");
    report.require(max_solid_dye <= 1e-5f, "2D dye inside solid cells is non-zero");
    report.require(post_rms <= pre_rms * 0.85f + 1e-4f,
                   "2D pressure projection did not reduce the divergence (rms)");
    report.require(max_div <= max_pre_div * 0.9f + 1e-3f,
                   "2D pressure projection did not reduce the peak divergence");
    if (total_dye_mid > 0.0f) {
        report.require(result.total_dye_final <= total_dye_mid * 1.25f + 1e-3f,
                       "2D total dye grew without injection");
        report.require(result.total_dye_final >= total_dye_mid * 0.25f,
                       "2D total dye vanished unexpectedly");
    }
    result.state_hash = state_hash(stream);
    result.ok = report.ok;
    LUISA_INFO("2D validation: {} (div max {:.4g}->{:.4g} @({}, {}) rms {:.4g}->{:.4g}, max|u|={:.3g}, "
               "max|v|={:.3g}, max dye={:.3g}, total dye mid={:.1f} final={:.1f})",
               result.ok ? "PASSED" : "FAILED", max_pre_div, result.max_abs_div, max_div_x, max_div_y, pre_rms, post_rms,
               result.max_abs_u, result.max_abs_v, result.max_dye,
               result.total_dye_mid, result.total_dye_final);
    return result;
}

void Solver2D::pressure_convergence_probe(Stream &stream, float &residual_10, float &residual_60) {
    auto &I = *_impl;
    const auto W = I.width;
    const auto H = I.height;
    const auto nx = static_cast<int>(I.res);
    const auto ny = static_cast<int>(I.res);
    const float dx = I.dx;
    const auto total = I.cell_count();
    luisa::vector<float> hu(total, 0.0f);
    luisa::vector<float> hv(total, 0.0f);
    auto at = [W](int x, int y) noexcept { return static_cast<size_t>(y) * W + static_cast<size_t>(x); };
    for (int y = 1; y <= ny; ++y) {
        for (int x = 1; x <= nx + 1; ++x) {
            float px = static_cast<float>(x - 1) * dx;
            float py = (static_cast<float>(y) - 0.5f) * dx;
            hu[at(x, y)] = 0.6f * std::sin(8.0f * 3.14159265f * px) *
                           std::cos(8.0f * 3.14159265f * py);
        }
    }
    for (int y = 1; y <= ny + 1; ++y) {
        for (int x = 1; x <= nx; ++x) {
            float px = (static_cast<float>(x) - 0.5f) * dx;
            float py = static_cast<float>(y - 1) * dx;
            hv[at(x, y)] = 0.6f * std::cos(8.0f * 3.14159265f * px) *
                           std::sin(8.0f * 3.14159265f * py);
        }
    }
    auto count = static_cast<uint32_t>(total);
    auto run_iterations = [&](uint32_t iterations) {
        CommandList cmd;
        cmd << I.clear(I.p, count).dispatch(count)
            << I.divergence(I.u, I.v, I.solid, I.div, dx).dispatch(W, H);
        for (uint32_t it = 0u; it < iterations; ++it) {
            cmd << I.pressure(I.p, I.div, I.solid, 0u, dx).dispatch(W, H)
                << I.pressure(I.p, I.div, I.solid, 1u, dx).dispatch(W, H);
        }
        stream << I.u.copy_from(luisa::span{hu})
               << I.v.copy_from(luisa::span{hv})
               << cmd.commit() << synchronize();
        luisa::vector<float> hp(total), hdiv(total), hsolid(total);
        stream << I.p.copy_to(luisa::span{hp})
               << I.div.copy_to(luisa::span{hdiv})
               << I.solid.copy_to(luisa::span{hsolid}) << synchronize();
        return compute_pressure_residual(hp, hdiv, hsolid, nx, dx);
    };
    residual_10 = static_cast<float>(run_iterations(10u));
    residual_60 = static_cast<float>(run_iterations(60u));
    LUISA_INFO("2D pressure convergence probe: residual(10 iters)={:.4g}, residual(60 iters)={:.4g}",
               residual_10, residual_60);
}

}// namespace eulerian
