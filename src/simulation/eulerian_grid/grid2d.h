// Eulerian Grid Methods example -- 2D Stable Fluids solver on a MAC grid.
#pragma once

#include <cstdint>

#include <luisa/luisa-compute.h>
#include <luisa/core/stl/memory.h>

namespace eulerian {

using namespace luisa;
using namespace luisa::compute;

struct Solver2DParams {
    float dt{1.0f / 60.0f};
    uint32_t substeps{1u};
    uint32_t pressure_iterations{32u};
    float vorticity{0.18f};
    float buoyancy{2.4f};
    float gravity{0.25f};
    float dye_dissipation{0.12f};
    float drag{0.05f};
    float vmax{4.0f};
    float dye_cap{4.0f};
    uint32_t advection{0u};  // 0 = semi-Lagrangian, 1 = MacCormack (scalars)
    uint32_t field_view{0u}; // 0 dye, 1 speed, 2 pressure, 3 vorticity, 4 divergence
    uint32_t palette{1u};    // 0 ink, 1 fire, 2 ember
};

struct Brush2D {
    float2 center{0.5f, 0.2f};
    float2 force{0.0f};
    float dye{0.0f};
    float radius{0.04f};
    uint32_t mode{0u}; // 0 = inject dye/force, 1 = paint solid, 2 = erase solid
};

struct Validation2D {
    bool ok{true};
    float max_abs_div{0.0f};
    float max_abs_u{0.0f};
    float max_abs_v{0.0f};
    float max_dye{0.0f};
    float total_dye_mid{0.0f};
    float total_dye_final{0.0f};
    float pressure_residual_10{0.0f};
    float pressure_residual_60{0.0f};
    uint64_t state_hash{0u};
};

class Solver2D {
public:
    Solver2D(Device &device, uint32_t resolution, uint32_t seed);
    ~Solver2D();
    Solver2D(Solver2D &&) noexcept;
    Solver2D &operator=(Solver2D &&) noexcept;
    Solver2D(const Solver2D &) = delete;
    Solver2D &operator=(const Solver2D &) = delete;

    [[nodiscard]] uint32_t resolution() const noexcept;
    [[nodiscard]] Solver2DParams &params() noexcept;
    [[nodiscard]] const Solver2DParams &params() const noexcept;
    [[nodiscard]] uint32_t seed() const noexcept;

    /// Reset the grid to the deterministic initial state (walls, obstacle bar,
    /// a couple of seeded dye puffs).
    void reset(Stream &stream);
    /// Zero the dye field (keeps walls, obstacle and velocity).
    void clear_dye(Stream &stream);
    /// Advance one frame (all dispatches batched in one command list).
    void step(Stream &stream);
    /// Enqueue a brush splat (in-place update, safe because each thread only
    /// touches its own cell/faces).
    void splat(Stream &stream, const Brush2D &brush);
    /// Render the selected field view into `output`.
    void render(Stream &stream, Image<float> &output);

    // Host-side state probes used by the headless validation path.
    [[nodiscard]] float total_dye(Stream &stream);
    [[nodiscard]] uint64_t state_hash(Stream &stream);
    [[nodiscard]] Validation2D validate(Stream &stream, float total_dye_mid);
    /// Overwrite the velocity with a deterministic divergent field and compare
    /// the pressure residual after 10 and 60 red-black Gauss-Seidel iterations.
    void pressure_convergence_probe(Stream &stream, float &residual_10, float &residual_60);

    struct Impl;

private:
    luisa::unique_ptr<Impl> _impl;
};

}// namespace eulerian
