// Eulerian Grid Methods example -- 3D Eulerian gas solver (smoke/fire).
#pragma once

#include <cstdint>

#include <luisa/luisa-compute.h>
#include <luisa/core/stl/memory.h>

namespace eulerian {

using namespace luisa;
using namespace luisa::compute;

struct Solver3DParams {
    float dt{1.0f / 60.0f};
    uint32_t substeps{1u};
    uint32_t pressure_iterations{48u};
    float vorticity{0.35f};
    float buoyancy{2.2f};
    float weight{0.35f};
    float drag{0.08f};
    float vmax{4.0f};
    float cooling{0.25f};
    float dissipation{0.10f};
    float burn_rate{5.0f};
    float heat{1.4f};
    float ignition{0.4f};
    float soot{0.35f};
    float emitter_intensity{1.0f};
    float emitter_inflow{0.9f};
    float3 wind{0.0f, 0.0f, 0.0f};
    uint32_t advection{0u}; // 0 = semi-Lagrangian, 1 = MacCormack (scalars)
    float density_cap{4.0f};
    float temp_cap{4.0f};
};

struct Validation3D {
    bool ok{true};
    float max_abs_div{0.0f};
    float max_speed{0.0f};
    float max_density{0.0f};
    float max_temperature{0.0f};
    float max_fuel{0.0f};
    float boundary_velocity{0.0f};
    double total_density{0.0};
    double total_fuel{0.0};
    uint64_t state_hash{0u};
};

class Solver3D {
public:
    Solver3D(Device &device, uint3 dims, uint32_t seed);
    ~Solver3D();
    Solver3D(Solver3D &&) noexcept;
    Solver3D &operator=(Solver3D &&) noexcept;
    Solver3D(const Solver3D &) = delete;
    Solver3D &operator=(const Solver3D &) = delete;

    [[nodiscard]] uint3 dims() const noexcept;
    [[nodiscard]] Solver3DParams &params() noexcept;
    [[nodiscard]] const Solver3DParams &params() const noexcept;
    [[nodiscard]] uint32_t seed() const noexcept;

    void reset(Stream &stream);
    void step(Stream &stream);
    [[nodiscard]] const Buffer<float4> &scalars() const noexcept;

    // Host-side probes for the headless validation path.
    [[nodiscard]] Validation3D validate(Stream &stream, float density_at_frame_2);
    void totals(Stream &stream, double &density, double &temperature, double &fuel);
    [[nodiscard]] uint64_t state_hash(Stream &stream);

    struct Impl;

private:
    luisa::unique_ptr<Impl> _impl;
};

}// namespace eulerian
