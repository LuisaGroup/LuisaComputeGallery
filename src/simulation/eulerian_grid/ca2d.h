// Eulerian Grid Methods example -- 2D cellular automata material mode.
#pragma once

#include <cstdint>

#include <luisa/luisa-compute.h>
#include <luisa/core/stl/memory.h>

namespace eulerian {

using namespace luisa;
using namespace luisa::compute;

// Material ids used by the 2D cellular automata mode.
enum class Material : uint32_t {
    Empty = 0u,
    Wall = 1u,
    Sand = 2u,
    Water = 3u,
    Plant = 4u,
    Fire = 5u,
    Smoke = 6u,
    Steam = 7u,
};

struct CA2DParams {
    uint32_t selected_material{5u}; // material painted by the brush (default fire)
    float brush_radius{0.045f};
};

struct CA2DCounts {
    uint32_t empty{0u};
    uint32_t wall{0u};
    uint32_t sand{0u};
    uint32_t water{0u};
    uint32_t plant{0u};
    uint32_t fire{0u};
    uint32_t smoke{0u};
    uint32_t steam{0u};
};

struct CA2DValidation {
    bool ok{true};
    bool conserved{false};
    bool fire_burned_out{false};
    CA2DCounts mid_counts{};
    CA2DCounts final_counts{};
    uint64_t state_hash{0u};
};

class CellularAutomaton2D {
public:
    CellularAutomaton2D(Device &device, uint32_t resolution, uint32_t seed);
    ~CellularAutomaton2D();
    CellularAutomaton2D(CellularAutomaton2D &&) noexcept;
    CellularAutomaton2D &operator=(CellularAutomaton2D &&) noexcept;
    CellularAutomaton2D(const CellularAutomaton2D &) = delete;
    CellularAutomaton2D &operator=(const CellularAutomaton2D &) = delete;

    [[nodiscard]] uint32_t resolution() const noexcept;
    [[nodiscard]] CA2DParams &params() noexcept;
    [[nodiscard]] const CA2DParams &params() const noexcept;
    [[nodiscard]] uint32_t step_index() const noexcept;

    void reset(Stream &stream);
    void step(Stream &stream);
    void brush(Stream &stream, float2 center, uint32_t material, float radius);
    void render(Stream &stream, Image<float> &output);

    [[nodiscard]] CA2DCounts counts(Stream &stream);
    [[nodiscard]] uint64_t state_hash(Stream &stream);
    [[nodiscard]] CA2DValidation validate(Stream &stream, const CA2DCounts &mid_counts);

    struct Impl;

private:
    luisa::unique_ptr<Impl> _impl;
};

}// namespace eulerian
