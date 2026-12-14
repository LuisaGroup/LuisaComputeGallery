-- GENERATED FILE - do not edit.
-- Source of truth: scripts/gallery_targets.json
-- Regenerate with: python scripts/gen_build.py

gallery_example("example_fire_simulation", {sources = {"fire_simulation.cpp"}, requires = {"gui"}, gui_dep = true})
-- xmake builds it only with the GUI module enabled (gui_dep=true); the CMake file builds it outside the LUISA_COMPUTE_ENABLE_GUI guard
gallery_example("example_game_of_life", {sources = {"game_of_life.cpp"}, requires = {"gui"}, gui_dep = true})
gallery_example("example_mpm3d", {sources = {"mpm3d.cpp"}, requires = {"gui"}, gui_dep = true})
gallery_example("example_mpm88", {sources = {"mpm88.cpp"}, requires = {"gui"}, gui_dep = true})
-- also includes ../common/nbody_render_plan.h (group-local shared header)
gallery_example("example_nbody_simulation", {sources = {"nbody_simulation.cpp"}, requires = {"gui"}, gui_dep = true})
gallery_example("example_wave_equation", {sources = {"wave_equation.cpp"}, requires = {"gui"}, gui_dep = true})
-- multi-file example under src/simulation/eulerian_grid/: 2D interactive MAC Stable Fluids + cellular automata lab and 3D Eulerian smoke/fire volume rendered by volumetric ray marching; includes host-readback validation and deterministic repeatability probes
gallery_example("example_eulerian_grid", {sources = {"eulerian_grid/main.cpp", "eulerian_grid/grid2d.cpp", "eulerian_grid/ca2d.cpp", "eulerian_grid/grid3d.cpp", "eulerian_grid/raymarch.cpp", "eulerian_grid/ui.cpp"}, headers = {"eulerian_grid/options.h", "eulerian_grid/validation.h", "eulerian_grid/common_dsl.h", "eulerian_grid/grid2d.h", "eulerian_grid/ca2d.h", "eulerian_grid/grid3d.h", "eulerian_grid/raymarch.h", "eulerian_grid/ui.h"}, requires = {"gui"}, gui_dep = true})
