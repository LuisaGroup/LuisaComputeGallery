// Eulerian Grid Methods example -- ImGui panels (compiled only with GUI).
#pragma once

#include <cstdint>

#include "ca2d.h"
#include "grid2d.h"
#include "grid3d.h"
#include "raymarch.h"

namespace eulerian {

using namespace luisa;
using namespace luisa::compute;

struct Ui2DState {
    bool paused{false};
    bool step_once{false};
    uint32_t method{0u}; // 0 = Navier-Stokes, 1 = Cellular Automata
    uint32_t ca_material{5u};
    float brush_radius{0.045f};
    float brush_dye{0.35f};
    bool has_last_mouse{false};
    float2 last_mouse{0.0f};
    float frame_ms{0.0f};
};

struct Ui3DState {
    bool paused{false};
    bool step_once{false};
    float frame_ms{0.0f};
};

void draw_2d_panel(uint64_t texture_id, Solver2D &solver, CellularAutomaton2D &ca,
                   Stream &stream, Ui2DState &state);
void draw_3d_panel(uint64_t texture_id, Solver3D &solver, OrbitCamera &camera,
                   RayMarchParams &render_params, Stream &stream, Ui3DState &state);

}// namespace eulerian
