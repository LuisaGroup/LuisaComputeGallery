# GENERATED FILE - do not edit.
# Source of truth: scripts/gallery_targets.json
# Regenerate with: python scripts/gen_build.py

gallery_target(example_fire_simulation
    SOURCES "fire_simulation.cpp"
    REQUIRES gui
    GUI_DEP
    MIRROR_AS_TEST
    HEADLESS
    HEADLESS_ARGS --frames 1
)
# xmake builds it only with the GUI module enabled (gui_dep=true); the CMake file builds it outside the LUISA_COMPUTE_ENABLE_GUI guard
gallery_target(example_game_of_life
    SOURCES "game_of_life.cpp"
    REQUIRES gui
    GUI_DEP
    MIRROR_AS_TEST
    HEADLESS
    HEADLESS_ARGS --frames 2
)
gallery_target(example_mpm3d
    SOURCES "mpm3d.cpp"
    REQUIRES gui
    GUI_DEP
    MIRROR_AS_TEST
    HEADLESS
    HEADLESS_ARGS --frames 1
)
gallery_target(example_mpm88
    SOURCES "mpm88.cpp"
    REQUIRES gui
    GUI_DEP
    MIRROR_AS_TEST
    HEADLESS
    HEADLESS_ARGS --frames 1
)
# also includes ../common/nbody_render_plan.h (group-local shared header)
gallery_target(example_nbody_simulation
    SOURCES "nbody_simulation.cpp"
    REQUIRES gui
    GUI_DEP
    MIRROR_AS_TEST
    HEADLESS
    HEADLESS_ARGS --frames 1
)
gallery_target(example_wave_equation
    SOURCES "wave_equation.cpp"
    REQUIRES gui
    GUI_DEP
    MIRROR_AS_TEST
    HEADLESS
    HEADLESS_ARGS --frames 1
)
# multi-file example under src/simulation/eulerian_grid/: 2D interactive MAC Stable Fluids + cellular automata lab and 3D Eulerian smoke/fire volume rendered by volumetric ray marching; includes host-readback validation and deterministic repeatability probes
gallery_target(example_eulerian_grid
    SOURCES "eulerian_grid/main.cpp" "eulerian_grid/grid2d.cpp" "eulerian_grid/ca2d.cpp" "eulerian_grid/grid3d.cpp" "eulerian_grid/raymarch.cpp" "eulerian_grid/ui.cpp"
    HEADERS "eulerian_grid/options.h" "eulerian_grid/validation.h" "eulerian_grid/common_dsl.h" "eulerian_grid/grid2d.h" "eulerian_grid/ca2d.h" "eulerian_grid/grid3d.h" "eulerian_grid/raymarch.h" "eulerian_grid/ui.h"
    REQUIRES gui
    GUI_DEP
    MIRROR_AS_TEST
    HEADLESS
    HEADLESS_ARGS --scene 3d --frames 48
)
