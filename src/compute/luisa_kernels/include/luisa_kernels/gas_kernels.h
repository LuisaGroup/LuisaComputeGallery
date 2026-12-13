#pragma once
// Per-cell gas math shared by the dense solver (cpp/src/gas_solver.cpp) and the sparse block kernels
// (BlockVolume::gas_burn / gas_source / gas_buoyancy, docs/volume.md 9.1 item 4). One copy of the
// formulas, so the two paths cannot drift apart. LuisaCompute DSL; include inside a kernel body.

#include <luisa/luisa-compute.h>

namespace luisa_kernels::gas {

namespace lc = luisa::compute;

// Integral of a unit-height triangle on [0,1]. A primitive avoids losing the smoke band when a
// timestep crosses its endpoint or the flame burns out.
inline lc::Float triangle_integral(lc::Float x) {
    x = lc::clamp(x, 0.0f, 1.0f);
    return lc::select(0.5f - (1.0f - x) * (1.0f - x), x * x, x < 0.5f);
}

inline lc::Float emission_ramp(lc::Float flame, lc::Float low, lc::Float high) {
    return lc::saturate((flame - low) / (high - low));
}

// Burn / cool one cell. state = (flame, temperature, density, goal divergence).
// time = (dt, dt / h, lifespan, cooling), outputs = (temperature amount, heating strength, expansion, -),
// smoke = (rate, dissipation, start, end), cop_flame = (cooling or -1, heat low, heat high, -).
inline lc::Float4 burn_cell(lc::Float4 state, lc::Float4 time, lc::Float4 outputs, lc::Float4 smoke,
                            lc::Float4 cop_flame, lc::Float2 expansion_range) {
    const auto flame = lc::max(0.0f, state.x);
    const auto cooled = state.y * lc::exp(-time.w * time.x);
    lc::Float remaining, heat, soot, expansion;
    $if (cop_flame.x >= 0.0f) {
        const auto retention = lc::exp(-cop_flame.x * time.x);
        const auto consumed_ratio = 1.0f - retention;
        remaining = flame * retention;
        heat = cooled + outputs.x * consumed_ratio * emission_ramp(flame, cop_flame.y, cop_flame.z);
        soot = smoke.x * consumed_ratio * emission_ramp(flame, smoke.z, smoke.w);
        expansion = outputs.z * emission_ramp(flame, expansion_range.x, expansion_range.y);
    } $else {
        remaining = lc::max(0.0f, flame - time.x / time.z);
        const auto duration = lc::min(time.x, flame * time.z);
        const auto average_flame = 0.5f * (flame + remaining);
        const auto target_heat = outputs.x * lc::saturate(average_flame);
        heat = cooled + lc::max(target_heat - cooled, 0.0f) * (1.0f - lc::exp(-outputs.y * duration));
        const auto width = smoke.w - smoke.z;
        const auto start = (flame - smoke.z) / width;
        const auto end = (remaining - smoke.z) / width;
        soot = smoke.x * time.z * width * (triangle_integral(start) - triangle_integral(end));
        // Average the divergence rate across the substep, including burnout.
        expansion = outputs.z * average_flame * (duration / time.x);
    };
    const auto density = state.z * lc::exp(-smoke.y * time.x) + soot;
    return lc::make_float4(remaining, heat, density, state.w + expansion);
}

// Merge a source cell into the state: max (not rate) or add dt * source clamped at 0 (rate); the
// goal divergence always adds.
inline lc::Float4 merge_cell(lc::Float4 state, lc::Float4 src, lc::Float dt, lc::Bool is_rate) {
    const auto sourced = lc::select(lc::max(state.xyz(), src.xyz()),
                                    lc::max(state.xyz() + dt * src.xyz(), 0.0f), is_rate);
    return lc::make_float4(sourced, state.w + src.w);
}

// Velocity added to a y-face: settings = (dt, buoyancy, smoke weight); temperature / density are the
// face-averaged cell values.
inline lc::Float buoyancy_delta(lc::Float temperature, lc::Float density, lc::Float3 settings) {
    return settings.x * (settings.y * temperature - settings.z * density);
}

}  // namespace luisa_kernels::gas
