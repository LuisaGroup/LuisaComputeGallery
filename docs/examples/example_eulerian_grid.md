# example_eulerian_grid

Eulerian grid methods in one target: a 2D interactive Stable Fluids lab (plus a cellular-automata material mode) and a 3D smoke/fire volume rendered by volumetric ray marching, both with deterministic headless validation.

| | |
|---|---|
| Group | `simulation` |
| Sources | `src/simulation/eulerian_grid/` (`main.cpp`, `grid2d.cpp`, `ca2d.cpp`, `grid3d.cpp`, `raymarch.cpp`, `ui.cpp` + headers) |
| Backends | dx, vk, cuda |
| Build | `xmake build example_eulerian_grid` |
| Run | `example_eulerian_grid dx --headless --capture eulerian_3d.jpg` |

![example_eulerian_grid](../images/example_eulerian_grid.jpg)

## Purpose

The example implements the Eulerian grid methods used in games and visual effects
(tracked against `Eulerian_Grid_Methods_in_Gaming_Report.md`): grid-based
incompressible flow, cellular-automata materials, and a 3D gas volume with
volumetric ray marching.

- **2D interactive window** *(report §1–3)*: a 256×256 MAC staggered Stable Fluids
  solver — semi-Lagrangian (or MacCormack) advection, buoyancy, vorticity
  confinement, red-black SOR pressure projection — drawn live with mouse painting
  of dye, forces and obstacles. The same window can switch to a 256×256
  cellular-automata material mode (sand, water, plants, fire, smoke, steam).
- **3D volume + ray marching** *(report §4–6)*: a 64×128×64 Eulerian gas volume
  (velocity, density, temperature, fuel) with a bottom emitter, buoyancy, vorticity
  confinement, combustion, cooling and red-black SOR pressure projection, rendered
  by front-to-back emission-absorption ray marching with a fire colour ramp,
  shadowed single scattering, dithering and procedural 3D fBm detail.
- **Headless validation**: both scenes copy their state back to the host and check
  finiteness, bounds, divergence reduction, boundary conditions, repeatability,
  image statistics and the shadow/combustion probes before exiting non-zero on
  failure.

## Architecture

All kernels are compiled once with `device.compile`; parameters travel as kernel
arguments, so moving a slider never recompiles. All simulation fields are
`Buffer<float>` / `Buffer<float4>` (manual bilinear/trilinear sampling), so the
solver is portable across dx/vk/cuda without texture or sampler dependencies.
Two output images (`FLOAT4` for ImGui, `BYTE4` for capture) are written by display
and ray-march kernels.

### Host side (`main.cpp`, `options.h`, `validation.h`, `common_dsl.h`)

- `parse_options` layers example flags (`--scene`, `--method`, `--res2d`,
  `--res3d`, `--seed`, `--res`, `--steps`, `--shadow-steps`, `--no-shadows`,
  `--no-detail`) on top of the shared `luisa::ref::ExampleOptions`
  (`--headless`/`--offline`, `--frames`, `--output-dir`, `--capture`, `--compare`).
- The `test_` executable-name mirror forces the offline path, so test binaries
  never open a window.
- `common_dsl.h` contains shared device `Callable`s: hashes, 3D value noise / fBm,
  fire/ink/ember/diverging ramps and the cellular-automata material palette.
- `validation.h` contains host-side helpers: FNV-1a state hashing, image luminance,
  coverage and changed-pixel statistics.
- Every scene object is a PIMPL (`Solver2D`, `CellularAutomaton2D`, `Solver3D`,
  `RayMarchRenderer`), so the compiled shader types stay inside the `.cpp` files.

### 2D Navier-Stokes (`grid2d.cpp`)

Grid `(N+2)×(N+2)` padded MAC layout (interior cells `1..N`): `u` on x-faces,
`v` on y-faces, `dye`, `pressure`, `divergence`, `curl` and `solid` at cell
centres, plus ping-pong `u/v/dye` and a `dye_tmp` buffer for MacCormack. One frame
is built into a single `CommandList`:

1. `splat_kernel` — brush injection (dye + force), paint/erase solid obstacle
   (only the brush path touches `solid` after reset).
2. `advect_velocity_kernel` — semi-Lagrangian RK2 backtrace at each face,
   bilinear sampling of the MAC face grids, blocked faces zeroed.
3. `advect_dye_kernel` — semi-Lagrangian RK2 scalar advection; or
   `advect_dye_forward_kernel` + `advect_dye_correct_kernel`, a MacCormack pass
   whose corrected value is clamped to the min/max of the four source cells
   around the backtraced point.
4. `buoyancy_kernel` — `v += (buoyancy·dye − gravity)·dt`, drag and speed clamp.
5. `curl_kernel` + `vorticity_kernel` — cell-centre curl, then
   `ε·(N × ω)` confinement force applied to faces.
6. `divergence_kernel` → red-black `pressure_kernel` (`2 × iterations`
   dispatches, warm-started, SOR factor 1.9, Neumann at solid/wall neighbours) →
   `project_kernel` (subtract pressure gradient, clamp) → `boundary_kernel`
   (provable zero normal velocity on walls and solid-adjacent faces).
7. `display2d_kernel` — maps the selected field view (`Dye`, `Speed`, `Pressure`,
   `Vorticity`, `Divergence`) through a palette and draws solid cells dark grey.

`reset` uploads a deterministic host-built state (wall ring, a floating obstacle
bar, seeded dye puffs). The headless 2D run injects a small oscillating buoyant
source for the first frames, stops, then validates.

### 2D cellular automata (`ca2d.cpp`)

Compact `N×N` material/life buffers (`uint` + `float`, double-buffered). Each step
is one `Kernel2D` gather pass: a cell's next state depends only on the current
material/life buffers, so the update is race-free without atomics and bit-reproducible
on a backend. Movable materials (sand, water, smoke, steam) compute a deterministic
preferred target from their neighbourhood and hash; an empty cell scans its eight
neighbours in fixed priority order and accepts the first source whose preferred
target points at it. Reactions: fire consumes its life (faster next to water),
ignites adjacent plants with a hashed probability, and turns into smoke; water
next to fire can flash into steam; smoke/steam decay. `brush_kernel` paints the
selected material (`FIRE` gets life 24), `display_kernel` maps material and life
through the palette with nearest-cell sampling. The headless run checks exact
conservation of wall/sand/water/plant before ignition, then ignites the plant
stalks and requires all fire to burn out.

### 3D gas volume (`grid3d.cpp`)

Compact 64×128×64 grid (`--res3d XxYxZ`, Y is up). Velocity and scalars are
`float4` buffers at cell centres: `(vx, vy, vz, 0)` and
`(density, temperature, fuel, 0)`; `pressure`, `divergence`, `curl` are scratch
fields. A substep builds one `CommandList`:

1. `emitter_kernel` — smooth box mask at the bottom centre, hashed time-varying
   noise, adds density/temperature/fuel and upward velocity.
2. `forces_kernel` — buoyancy from temperature, weight from density, wind, drag,
   speed clamp.
3. `curl_kernel` + `vorticity_kernel` — 3D curl of the velocity field and
   `ε·(N × ω)` confinement force.
4. `advect_velocity_kernel` — semi-Lagrangian RK2 backtrace with manual trilinear
   7-neighbour sampling (8 taps); normal velocity zeroed on the closed box walls.
5. `advect_scalar_kernel` (or `advect_scalar_forward_kernel` +
   `advect_scalar_correct_kernel` for MacCormack with a per-channel min/max limiter).
6. `combustion_kernel` — cooling, fuel ignition above `ignition` temperature
   (`burn = min(fuel, burn_rate·dt)`, adds `burn·heat` to temperature and
   `burn·soot` to density), density dissipation and clamping.
7. `divergence_kernel` → red-black SOR `pressure_kernel` (warm-started, Neumann
   walls, SOR factor 1.9) → `project_kernel` (subtract pressure gradient, enforce
   boundary normal velocities, speed clamp).
8. `curl` is recomputed each substep; `p` is kept warm-started between frames.

`reset` zeroes all buffers with one `clear_volume_kernel`; the optional occupancy
skip is not implemented in v1 (the ray marcher samples density directly).

### 3D ray marching (`raymarch.cpp`)

`render_volume_kernel` (`Kernel2D`, 16×16 block) renders to any output resolution
with a host-computed perspective camera (`OrbitCamera` yaw/pitch/distance/fov →
eye/target/forward/right/up/tan half-angles). Per pixel:

- Ray-box slab intersection against `[0,1]³`; misses get a dark gradient.
- `march_steps` samples with deterministic per-pixel hash jitter (dithering),
  early-out when transmittance `< 0.01`, manual trilinear scalar sampling.
- Fire emission from the temperature ramp; smoke extinction `σ = extinction·density`;
  optional two-octave procedural 3D fBm detail modulation.
- Optional single scattering toward a normalized directional light with a
  `shadow_steps` march toward the light (`shade = exp(-τ·extinction)`), plus ambient.
- Front-to-back integration `C += T·(emission + albedo·light·density·0.9)·ds`,
  `T *= exp(-σ·ds)`; exposure tonemap `1 − exp(−C·exposure)` and gamma 1/2.2.

### GUI (`ui.cpp`)

One `ImGuiWindow` (1440×900, no vsync) hosts both panels; the scenes render into
`FLOAT4` images registered with `register_texture(..., Sampler::linear_linear_zero())`
and drawn with `ImGui::Image`.

- **2D Lab**: canvas with LMB = dye + force, RMB = force-only paddle, Ctrl+LMB /
  Ctrl+RMB = paint / erase solid obstacle (Ctrl+RMB also erases CA material),
  LMB/RMB = paint/erase selected material in CA mode. Controls: method combo
  (Navier-Stokes / Cellular Automata), Play/Pause, Step, Reset, Clear Dye, view and
  palette combos, advection combo, pressure iterations/substeps and all physics
  sliders, brush radius/dye.
- **3D Volume**: ray-marched canvas; LMB drag orbit, RMB/middle drag pan, wheel
  zoom; Play/Pause/Step/Reset; collapsible Physics and Render sections
  (iterations, substeps, advection, buoyancy, weight, vorticity, drag, cooling,
  dissipation, burn rate, heat, ignition, soot, emitter intensity/inflow, wind;
  march steps, shadow steps, shadows, detail noise amp/scale, emission, extinction,
  exposure, ambient, sun intensity and direction).

Global keys: `Space` pause/resume, `.` single step, `R` reset active scenes,
`C` clear 2D dye, `Esc` close.

## Usage

```bash
# interactive: both scenes (needs a window and the gui module)
example_eulerian_grid dx

# headless (deterministic; validation runs before exit)
example_eulerian_grid dx --headless                         # 3D, 48 frames, 1024x1024 capture
example_eulerian_grid dx --headless --scene 2d --frames 120 --capture eulerian_2d.jpg
example_eulerian_grid dx --headless --scene 2d --method ca --capture eulerian_ca.jpg
example_eulerian_grid dx --headless --scene 3d --frames 48 --capture eulerian_3d.jpg
example_eulerian_grid vk --headless --scene 3d --res 512x512 --steps 64 --output-dir out
example_eulerian_grid cuda --headless --scene 2d --res2d 128 --seed 7 --output-dir out
example_eulerian_grid dx --headless --scene both --frames 48 --output-dir out
```

| Option | Meaning |
|---|---|
| `--headless`, `--offline` | no window, no swapchain; bounded run + validation + image |
| `--scene 2d\|3d\|both` | scene selection (default `both` in GUI, `3d` headless) |
| `--method ns\|ca` | 2D method: Stable Fluids (`ns`, default) or cellular automata (`ca`) |
| `--res2d N` | 2D grid resolution (default 256, clamped 64–512) |
| `--res3d XxYxZ` | 3D grid dims (default `64x128x64`, clamped 16–256, max 4M cells) |
| `--seed N` | deterministic seed for both scenes (default 42) |
| `--frames N`, `--iterations N` | frame count (default 120 for 2D/CA, 48 for 3D) |
| `--res WxH` | 3D ray-march output resolution (default `1024x1024` headless) |
| `--steps N` | ray-march samples (default 96, clamped 8–256) |
| `--shadow-steps N` | single-scattering shadow samples (default 8) |
| `--no-shadows`, `--no-detail` | disable shadowed scattering / procedural detail noise |
| `--capture <file>` | write the primary image to exactly this file (`.png`/`.jpg`/`.bmp`/`.tga`); implies offline |
| `--output-dir <dir>` | where default `eulerian_2d.png` / `eulerian_3d.png` go |
| `-c`, `--compare <ref.png>` | compare the primary rendered image against a reference with the shared PSNR/correlation gate |

## Result

`dx` capture, 1024×1024, 64×128×64 volume, 48 frames, 96 march steps, 8 shadow
steps, on an NVIDIA GeForce RTX 4080 SUPER:

```text
Headless 3D: 48 frames in 44.0 ms (0.92 ms/frame)
3D validation: PASSED (div max 14.91->8.797 @(23, 40, 37) rms 0.5854->0.3713,
                        max speed=1.38, max density=1.1, max temp=2.1,
                        total density=8824.7 @f2=309.6, boundary |v|=0)
3D ray march: 1024x1024, 96 steps, shadows=on, detail=on in 1.9 ms
3D image stats: coverage=0.039 mean_lum=0.0866 max=243
3D shadow comparison: mean_lum shadows_on=0.0866 shadows_off=0.0871
3D shadow changed pixel fraction: 0.0286
3D emitter-off fuel probe: fuel 485.247->232.342
3D decay probe: density 9177.054->9102.331 temp 13740.197->12836.112 fuel 234.881->236.320
Headless 3D finished: 48 frames, wrote '...'
```

2D Stable Fluids (`--scene 2d --frames 120`): 120 frames in about 22 ms;
`max|div| 469 → 5.5` (RMS `13.95 → 0.75`), `max|u| = 1.21`, `max|v| = 1.54`,
total dye stays bounded; pressure convergence probe residual drops from 55.4
(10 iterations) to 3.9 (60 iterations). 2D cellular automata (`--method ca`,
default 160 frames): 160 frames in about 8 ms; conserved materials unchanged
before ignition, fire count reaches 0 after burning the plant stalks.

![example_eulerian_grid 2D Stable Fluids](../images/example_eulerian_grid_2d.jpg)

![example_eulerian_grid cellular automata](../images/example_eulerian_grid_ca.jpg)

Validation probes on the headless path:

| Probe | What is checked |
|---|---|
| 2D NS / 3D gas numerics | finite fields, velocity/speed bounds, density/temperature/fuel bounds, zero normal velocity on walls/solid faces, dye zero inside solid, pressure projection reduces both RMS and peak divergence (10× / 1.6× on the reference run), dye total bounded after injection stops |
| 2D pressure convergence | deterministic divergent velocity field overwritten, residual after 10 vs 60 red-black SOR iterations must drop |
| CA | wall/sand/water/plant counts identical before ignition, fire count zero at the end |
| 3D emitter / combustion | total density grows after frame 2; with the emitter off, fuel total does not grow; with combustion disabled, density and temperature totals decay monotonically |
| Rendering | no black/brightless image, minimum coverage, shadowed vs unshadowed render must darken and change pixels, identical renders hash-equal |
| Repeatability | reset + rerun with the same seed produces the same FNV-1a state hash (checked for both scenes and CA) |
| CLI | `test_eulerian_grid` mirror forces offline; `vk` and `cuda` runs pass the same probes |

## Notes and limitations

- **3D grid projection**: the 3D solver uses a collocated grid with central
  differences and a compact 7-point pressure stencil. The composition of central
  gradient and divergence does not equal that compact Laplacian (the classic
  collocated-grid decoupling), so projection reduces divergence substantially
  (RMS 0.59 → 0.37 and peak 14.9 → 8.8 with 48 red-black SOR iterations) but does
  not drive the discrete divergence to machine precision. The 2D solver uses a
  true staggered MAC layout, where divergence drops by ~20×. Semi-Lagrangian
  scalar advection is likewise non-conservative (percent-level total drift is
  tolerated by the decay/bounds probes).
- **Closed box**: the 3D domain is a closed box with homogeneous Neumann pressure
  and zero normal velocity on all six walls (an open top Dirichlet boundary was
  tried and removed during validation because the collocated boundary stencil was
  inconsistent).
- **Memory**: 64×128×64 = 524 288 cells; six `float4` buffers (48 MiB) + two float
  buffers (4 MiB) ≈ 52 MiB, far below the report's 256 MB budget (which would be
  exceeded by a dense 256³ fp32 volume, ~537 MB for four double-buffered fields).
- **Not implemented (report §4.3, §5.2, §6.2 stretch items)**: free-surface
  liquids / level sets / marching cubes, FLIP/MPM hybrids, sparse grids, FP16
  storage, multigrid, learned pressure solvers, advection-reflection, heightfield
  shallow water, mobile/WebGPU.
- **Cross-backend**: each backend is repeatable run-to-run, but dx/vk/cuda results
  differ by floating-point rounding (2D dx vs vk/cuda differ slightly in the
  reported divergence); validation therefore uses tolerances and aggregate
  probes, never bitwise cross-backend comparisons.

## See also

`example_fire_simulation` (Lagrangian particles with a temperature ramp),
`example_game_of_life` (the simplest stencil ping-pong automaton),
`example_wave_equation` (finite-difference ripples), `example_voxel_raytracer`
(3D grid traversal and camera controls).
