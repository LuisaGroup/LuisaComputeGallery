# Implementation Plan: `example_eulerian_grid`

**Eulerian grid methods from `Eulerian_Grid_Methods_in_Gaming_Report.md`, implemented as one
LuisaComputeGallery example with**

1. a **2D interactive GUI window** (Navier–Stokes "Stable Fluids" lab + optional 2D
   cellular-automata material mode), and
2. a **3D Eulerian smoke/fire volume** rendered by **volumetric ray marching** in an
   interactive window (orbit camera + quality/physics controls), plus a deterministic
   headless capture path for CI and the gallery docs.

Target name: `example_eulerian_grid` (mirror `test_eulerian_grid`), group `simulation`,
sources under `src/simulation/eulerian_grid/`, backends `dx`, `vk`, `cuda` (headless path
also buildable/runnable without the GUI module).

---

## 1. Scope

### In scope (v1)

| Feature | Report source | v1 |
|---|---|---|
| 2D incompressible Eulerian solver on a staggered MAC grid: advection, buoyancy, vorticity confinement, pressure projection, pressure gradient subtraction | §1.1, §2.1 | yes |
| Accuracy ladder knob: semi-Lagrangian advection (default) and MacCormack advection with min/max limiter | §2.2 | yes (MacCormack on scalars first, then velocity) |
| 2D **interactive GUI window**: mouse paints forces/dye/obstacles, live sliders for physics, field visualisation modes, pause/step/reset, timing readout | §3.2, §7.2 | yes |
| 2D **cellular automata** material mode (sand/water/plant/fire/smoke/steam, burnable cells), selectable inside the 2D window | §3.1, §3.2 | yes (simplified rule set, see §5) |
| 3D gas solver on 64×64×128 cells: velocity, density, temperature, fuel, emitter, buoyancy, vorticity confinement, cooling/dissipation, combustion, pressure projection | §4.1 | yes |
| 3D **ray-marched volume renderer**: emission-absorption integration, fire colour ramp, optional single-scattering shadow march, per-pixel dithering, exposure/tonemap, procedural detail noise, empty-space skip | §5.1 | yes |
| 3D interactive window: ray-marched image, orbit/zoom camera, physics + render sliders, pause/step/reset | §5.1, §8.2 | yes |
| Headless path: bounded frame loop, deterministic seed, host-side numeric validation, `--capture` image output, `--output-dir`, `--compare` (opt-in) | gallery convention | yes |
| Docs page, build registration, capture/smoke integration, multi-backend verification | AGENTS.md | yes |

### Explicit non-goals (documented in the docs page, listed as stretch items in §11)

- Full 3D free-surface Eulerian liquid (level set/VOF), marching-cubes isosurface extraction,
  tall-cell grids, shallow-water heightfield, FLIP/MPM or particle hybrids (report §4.2–4.3,
  §5.2, §7): the report itself concludes these are separate reduced/hybrid architectures, not
  part of a dense gas grid example.
- Sparse/block grids, FP16 storage, learned Poisson solvers, WebGPU/mobile targets
  (report §6.1, §6.2, §8.2): each is noted as a stretch/future item; v1 is a dense FP32
  reference implementation that fits comfortably in the 256 MB budget of report Fig. 3.
- Cross-backend bitwise determinism (per-backend repeatability is validated; cross-backend
  images are compared only structurally/tolerance-wise).

### Decisions locked up front

1. **One target, two scenes.** `example_eulerian_grid` hosts the 2D lab and the 3D volume
   scene behind one `ImGuiWindow` (dockspace with a "2D Lab" panel and a "3D Volume"
   panel); `--scene 2d|3d|both` selects what runs, default `both` in GUI, `3d` in headless.
2. **2D solver is MAC staggered** (velocity on faces, pressure/dye at cell centres) — the
   report's canonical layout (§1.1), giving exact face divergence and no checkerboard
   pressure modes. **3D solver is collocated** (velocities and scalars at cell centres,
   central differences, red-black Gauss–Seidel projection): simpler 3D code and enough
   accuracy for a ray-marched smoke volume; the trade-off is written in the docs.
3. **All simulation fields are `Buffer<float>` / `Buffer<float4>`**, not textures/samplers.
   Kernel-arg-only parameter passing (no recompiles when sliders move), manual bilinear /
   trilinear sampling in device `Callable`s, works identically on dx/vk/cuda and leaves the
   door open for FP16 packing. Only the final display/ray-march target is an
   `Image<float>`.
4. **Ping-pong every field** (no in-place cross-cell read/write), red-black (`(x+y)&1` /
   `(x+y+z)&1`) pressure iterations to avoid intra-dispatch races, and **one chained
   submission per frame** (`stream << a(...).dispatch(...) << b(...).dispatch(...) ...;`)
   per the submission-boundary rule in the `lc_api` skill.
5. **Parameters travel as kernel arguments** (a few floats/uint3s, or a small
   `LUISA_STRUCT` params block), so dragging a slider only re-dispatches.

---

## 2. Skills read and repo conventions applied

Skills consulted before planning:

- **`lc_api`** — DSL syntax (`Kernel1D/2D/3D`, `Callable`, `LUISA_STRUCT`, `$if/$for/$while`,
  `set_block_size`, `dispatch_id()`), resource API (`create_buffer`, `create_image`,
  `copy_from/copy_to` with `luisa::span`), stream batching semantics, `Clock`, logging/no
  exceptions, VSTL containers (`luisa::vector`, `luisa::string_view`), pick/select math.
- **`project_structure`** — where DSL/runtime/gui live, `luisa/luisa-compute.h`,
  `luisa/gui/imgui_window.h`, `luisa/dsl/sugar.h`, backend plugin names (`dx`, `vk`, `cuda`,
  `fallback`; CLI name is `vk`, never `vulkan`).
- **`cmake`** — gallery targets are generated; never hand-edit `CMakeLists.txt`/`xmake.lua`.
- **`test`** — device test conventions translate into the example's built-in offline
  validation style (finite/range checks, `expect`-like pass/fail logs, no `throw`), plus the
  opt-in reference comparison contract (`--compare`, never regenerate refs implicitly).

Gallery-specific conventions (from `AGENTS.md` and existing sources examined):

- `scripts/gallery_targets.json` is the single source of truth → `python scripts/gen_build.py`
  regenerates `src/simulation/{CMakeLists.txt,xmake.lua}`; `--check` gates drift.
- Headless convention: every example runs as
  `<exe> <backend> --headless [--frames N] [--output-dir DIR] [--capture file]` and exits 0.
  Simulation examples use `luisa::ref::ExampleOptions` (`src/common/reference_compare.h`),
  which parses `--offline/--headless`, `--frames/--iterations N`, `--output-dir`,
  `--capture/--screenshot`, `--compare/-c`, leaves unknown flags in `argv` for the example,
  and sets `offline = true` for capture/compare. Images go through `src/common/image_io.h`.
- GUI code is guarded by `#if ENABLE_DISPLAY` (defined from `LUISA_ENABLE_GUI`), and a
  `test_*` mirror binary must force offline from `argv[0]` (pattern in
  `src/simulation/mpm88.cpp`, `src/rendering/voxel_raytracer.cpp`) so CMake/xmake test
  targets never open a window.
- Existing patterns copied, not reinvented:
  - `src/gui/imgui.cpp` — `ImGuiWindow{device, stream, title, {.vsync=false}}`,
    `prepare_frame/render_frame`, `register_texture(image, Sampler::…)`, `ImGui::Image`,
    framebuffer-invalid check when minimised.
  - `src/simulation/game_of_life.cpp` — ping-pong image pair + display kernel + headless
    loop + capture.
  - `src/simulation/fire_simulation.cpp` — offline state validation probes and structured
    `Usage / Options / Result` docs page layout.
  - `src/rendering/voxel_raytracer.cpp` — 64³ grid, camera controls, `ExampleOptions`,
    `test_*` forced offline, headless capture.
  - `src/gui/procedural_tex/` — multi-file example in a subdirectory, PIMPL/`luisa::unique_ptr`
    object that compiles kernels once in its `.cpp` and exposes `draw_ui/generate/validate`.
- Language rules: C++23, `luisa::` containers in device-facing code, no RTTI, no `throw`
  (`LUISA_ERROR`/`LUISA_ASSERT`/status returns), `luisa::span` for host transfers.

---

## 3. File layout and build registration

```
src/simulation/eulerian_grid/
  main.cpp            CLI parse, backend/device/stream setup, GUI loop, headless loop,
                      capture, exit codes
  options.h           Options struct + parse(argc, argv) on top of ExampleOptions
  common_dsl.h        shared device callables: hash/IGN dither, bilinear/trilinear sample,
                      clamping, palettes
  grid2d.h/.cpp       Solver2D (MAC Stable Fluids) + headless numeric validation; PIMPL
                      holds compiled shaders
  ca2d.h/.cpp         CellularAutomaton2D material mode + mass-conservation checks
  grid3d.h/.cpp       Solver3D (collocated gas/smoke/fire) + numeric validation
  raymarch.h/.cpp     RayMarchRenderer (camera, emission-absorption, shadows, detail noise)
  ui.h/.cpp           ImGui panels for both scenes (compiled only under ENABLE_DISPLAY)
  validation.h        shared host-side checks: finite, bounds, divergence, hashing
scripts/gallery_targets.json   one new target entry (group "simulation")
docs/examples/example_eulerian_grid.md   one new docs page (+ two images)
```

**Build registration** — add to `scripts/gallery_targets.json` (group `"simulation"`):

```json
{
  "name": "example_eulerian_grid",
  "kind": "binary",
  "sources": [
    "eulerian_grid/main.cpp",
    "eulerian_grid/grid2d.cpp",
    "eulerian_grid/ca2d.cpp",
    "eulerian_grid/grid3d.cpp",
    "eulerian_grid/raymarch.cpp",
    "eulerian_grid/ui.cpp"
  ],
  "deps": [],
  "requires": ["gui"],
  "gui_dep": true,
  "mirror_as_test": true,
  "headless": ["--scene", "3d", "--frames", "48"],
  "headless_hint": "`--scene 2d|3d|both` (headless default 3d), `--method ns|ca`, `--res2d N`, `--res3d XxYxZ`, `--seed N`, `--frames N`; `--capture <file>` picks the container by extension"
}
```

Then run `python scripts/gen_build.py` and verify with `python scripts/gen_build.py --check`.
Notes:

- Sources are listed explicitly in both generated systems (no wildcard drift); verify the
  generated `src/simulation/CMakeLists.txt` and `xmake.lua` show every `.cpp`.
- `requires: ["gui"]` + `gui_dep: true` follows `example_fire_simulation` /
  `example_game_of_life`: xmake builds it only when the GUI module is on, CMake builds it
  outside the GUI guard, the headless path compiled without `LUISA_ENABLE_GUI` still runs
  (`ENABLE_DISPLAY` → 0, GUI code compiled out). `#include` style: `"common/headless.h"`,
  `"common/image_io.h"`, `"common/reference_compare.h"` (src root is on the include path for
  multi-file examples like `gui/procedural_tex`), or `"../common/..."` if needed; pick one
  and keep it consistent.
- No new shared helper is needed in `src/common/`.

### Shader lifetime in multi-file design (C++ detail)

`device.compile(kernel)` returns a strongly typed shader object whose type is awkward to
name in a header. Each scene class is therefore a **PIMPL** (`luisa::unique_ptr<Impl>` in
the header, `struct Impl { auto advect = device.compile(...); ... };` in the `.cpp`), the
same pattern `src/gui/procedural_tex` uses. Public interface:

```cpp
class Solver2D {
  public:
    Solver2D(Device &, uint2 res, const Solver2DParams &);
    void step(Stream &);            // batches all dispatches for one frame in one << chain
    void render(Stream &, Image<float> &display);   // writes the visible image
    void reset();
    void upload_state(Stream &);    // initial condition (seed or blank)
    // headless validation / readback (host vectors)
    [[nodiscard]] ValidationReport validate(Stream &) const;
  private:
    struct Impl; luisa::unique_ptr<Impl> _impl;
};
```

Same for `Solver3D`, `RayMarchRenderer`, `CellularAutomaton2D`. `ui.cpp` only touches the
public parameter structs and the display `Image<float>`.

---

## 4. 2D Navier–Stokes lab (Stable Fluids, report §2.1–2.2)

Default grid **256×256** cells (`--res2d N`, 64–512), domain `[0,1]²`, **padded layout**
`(nx+2)×(ny+2)` with one ghost layer so boundary code is uniform.

### Fields (all `Buffer<float>`, each with A/B ping-pong where advected)

| Field | Placement | Size | Notes |
|---|---|---|---|
| `u` | x-faces `(i, j)` for `i∈[0..nx]`, `j∈[1..ny]` | padded | normal velocity at vertical faces |
| `v` | y-faces `(i, j)` for `i∈[1..nx]`, `j∈[0..ny]` | padded | normal velocity at horizontal faces |
| `p` | cell centres | padded | warm-started every frame |
| `dye` | cell centres | padded | smoke/ink density |
| `div`, `curl` | cell centres | padded | scratch |
| `solid` | cell centres | padded | 0 = fluid, 1 = obstacle; ghost ring treated as solid walls |

Initial state: no-slip/free-slip walls on the outer ring; obstacle brush can paint the
`solid` mask (and zeroes adjacent face velocities in the same dispatch chain). Default
seed: empty domain + a few pre-placed soft dye puffs (deterministic from `--seed`) so the
first frames are not blank in headless capture.

### Per-frame pass list (each pass = one dispatch, all chained in one `stream << ...;`)

Fixed `dt = 1/60`, `substeps` slider 1–4 (CFL guard clamps `|u|` and dt); parameters passed
by value (no recompile).

1. **`splat_kernel`** (only when the brush is active / headless initial impulses):
   Gaussian falloff around brush world position adds `(fx, fy)` to face velocities,
   `dye += amount`, and paints/erases `solid`. Single-cell ownership → plain read-modify-write,
   no race; dispatched before the projection chain so it is immediately projected.
2. **Velocity advection** `advect_velocity_kernel` — semi-Lagrangian backtrace (midpoint
   RK2 via bilinear sampling of the velocity field) at each face location; clamp to domain;
   solid faces forced to 0. Optional MacCormack variant (later milestone): forward advect →
   back-advect → residual-corrected result clamped to the min/max of the 4-tap source
   neighbourhood (report §2.2).
3. **Scalar advection** `advect_scalar_kernel` — dye (and optional temperature channel
   packed in the same dispatch when needed) with semi-Lagrangian or MacCormack + limiter.
4. **Body forces** `buoyancy_kernel` — `v += (buoyancy * dye - gravity) * dt` on vertical
   faces (smoke rises); optional wind from the 2D UI.
5. **Vorticity confinement** — `curl_kernel` computes cell-centre curl `ω = ∂v/∂x − ∂u/∂y`;
   `vorticity_kernel` computes `N = ∇|ω| / |∇|ω||`, then adds `ε · (N × ω)` (2D: force
   `(N_y·ω, −N_x·ω)`) to faces. Strength slider `ε` (0 disables).
6. **Divergence** `divergence_kernel` — `div = ((u_R − u_L) + (v_T − v_B)) / dx` from MAC
   faces; solid cells get `div = 0`.
7. **Pressure projection** — `pressure_kernel` run `2 × iterations` times, parity 0 then 1
   (red-black Gauss–Seidel):
   `p = (pL + pR + pD + pU − div·dx²) / 4`, Neumann at solid/wall neighbours (neighbour
   pressure replaced by centre `p`), skip solid cells. `iterations` slider 10–80, default
   32; warm start `p` from the previous frame, reset to 0 on reset. Residual estimate is
   logged in the headless validation (see §7).
8. **Gradient subtraction** `project_kernel` — at each face, subtract the pressure
   difference of its two adjacent cells; faces touching solid get normal velocity 0;
   optional velocity damping `u *= exp(-drag·dt)`.
9. **Boundary pass** `boundary_kernel` — enforce ghost cells and free-slip/no-slip on the
   outer ring and solid neighbours (mostly redundant with 6–8, kept as one cheap pass so
   walls are provably clean in validation).

Substep count > 1 repeats passes 2–9; the brush pass happens once at frame start.

### 2D display kernel & field views

`display2d_kernel` (2D, 16×16 block) writes `Image<float>` (`PixelStorage::BYTE4`) of size
`display_res` (default 512×512, i.e. 2× grid; or the ImGui canvas size):
- palette LUT for dye (ink / fire / ember three presets selectable in UI);
- `view_mode` enum: `dye`, `speed |u|`, `pressure`, `vorticity`, `divergence` (each with a
  simple diverging colour map), plus solid mask drawn as dark grey with a thin border so
  painted obstacles are visible;
- optional subtle grid/cell overlay when upscaled (off by default).

### 2D interactive controls (ImGui "2D Lab" panel, report §3.2 lessons)

- **Canvas**: `ImGui::Image(registered_texture, square_size)`; mouse mapping from the item
  rect to grid coordinates (`ImGui::IsItemHovered/Active`, `GetMouseDragDelta`):
  - **LMB drag** — inject dye + velocity jet along drag direction,
  - **RMB drag** — velocity-only paddle/repel,
  - **Ctrl+LMB** — paint solid obstacle; **Ctrl+RMB** — erase,
  - brush radius & strength sliders.
- **Sim controls**: Play/Pause (`Space`), single Step (`.`), Reset (`R`), Clear dye (`C`);
  combo `Method: Navier–Stokes | Cellular Automata`; combo `Advection: Semi-Lagrangian |
  MacCormack`; `Field view` combo; `Palette` combo.
- **Physics sliders**: `dt scale`, `substeps (1–4)`, `pressure iterations (10–80)`,
  `vorticity ε (0–0.5)`, `buoyancy (−2..4)`, `gravity (0..2)`, `dye dissipation`,
  `velocity drag`.
- **Stats**: grid size, iterations, GPU frame time (`Clock` around a synchronized measurement
  only when paused/benchmark toggled, otherwise CPU frame time + FPS from `Clock`), sim ms,
  display ms.
- Keys: `Space` pause, `R` reset, `C` clear, `Esc` closes window.

---

## 5. 2D cellular-automata material mode (report §3.1–3.2)

Same 2D window, selectable as `Method → Cellular Automata` (and `--method ca`). Grid
**256×256** (same domain), rendered by `display2d_kernel`'s CA palette branch.

- **State**: `Buffer<uint>` materials (1 word/cell, id in low byte, extra bits unused for
  now) + `Buffer<float>` life (burn/steam lifetime) + `Buffer<uint>` claim scratch. Tiny
  state per cell follows the report's Far Cry 2 / Noita lesson (§3.2).
- **Materials**: `EMPTY, WALL, SAND, WATER, PLANT, FIRE, SMOKE, STEAM, ACID` (9 ids; acid is
  a stretch, listed in §11).
- **Rules** (local, evaluated every step, simplified from Noita/Far Cry 2):
  - SAND: falls into EMPTY below; else diagonal-down with a per-cell hash coin; can swap
    with WATER/STEAM/SMOKE (density ordering, implemented only when it does not race — v1
    restricts motion to EMPTY targets, with density-swap as a documented simplification).
  - WATER: falls; else spreads left/right into EMPTY with hash-biased direction; touching
    FIRE → STEAM, extinguishes fire.
  - FIRE: lifetime `life` counts down; ignites adjacent PLANT (randomized by hash, wind
    bias optional); on death → SMOKE or EMPTY.
  - SMOKE/STEAM: rise into EMPTY; decay to EMPTY when life expires; STEAM condenses to
    WATER on top boundary (optional).
  - PLANT: static; WALL: static.
- **Race-free parallel update** (two-phase, works in a single dispatch pair):
  1. `ca_propose_kernel` reads the current material buffer and writes a per-cell proposal
     (target cell index or `0xFFFFFFFF`) into `proposals`.
  2. `ca_resolve_kernel` processes proposals; a per-frame-cleared `claim` buffer
     (`Buffer<uint>`, one word per cell) arbitrates with
     `claim.atomic(target).compare_exchange(0u, 1u)` — only the winner writes the move into
     the double-buffered `materials_next`/`life_next` (source cleared, target filled).
  Clear `claim` between steps with a 1D fill kernel. All randomness from
  `hash(cell_index, seed, step)` so headless runs are deterministic.
- **Interaction**: same brush (LMB paints selected material — material picker combo in the
  panel; RMB erases to EMPTY; brush radius slider).
- **Headless validation**: total count of conservative materials (SAND, WATER, WALL,
  PLANT) is invariant when no brush/plant-burning occurs; fire count reaches 0 after
  burning out; arrays finite in range; deterministic hash repeatability.

---

## 6. 3D Eulerian gas volume + ray marching (report §4.1, §5.1)

Default grid **64×64×128** (`nx=64, ny=64, nz=128`, Z up or Y up — choose **+Y up** for
camera familiarity; grid maps `x→[0,1]`, `y→[0,1.33]`, `z→[0,1]`, smoke rises +Y),
`--res3d XxYxZ`, presets in UI fixed per launch; padded layout `(nx+2)(ny+2)(nz+2)` with
ghost cells. Memory: 524,288 cells; `float4` buffers = 8 MiB each → vel A/B (16 MiB),
scalar A/B (16 MiB), pressure/divergence/curl scratch (~8 MiB) ≈ **40 MiB**, far under the
report's 256 MB budget (§6.1) — quote the report's 128³/256³ numbers in the docs page.

### Fields

| Field | Type | Channels |
|---|---|---|
| `vel[2]` | `Buffer<float4>` | `vx, vy, vz, 0` (cell centres) |
| `scal[2]` | `Buffer<float4>` | `density` (smoke/soot), `temperature`, `fuel`, `0` |
| `pressure`, `divergence` | `Buffer<float>` | warm-started pressure; divergence scratch |
| `curl` | `Buffer<float4>` | `(ωx, ωy, ωz, |ω|)` scratch |
| `occupancy` (optional, M4+) | `Buffer<uint>` | 1 word per 4×4×4 brick, for empty-space skip in the renderer |

Zero-fill at reset (fill kernel), emitter on by default. Deterministic seed drives
emitter turbulence and dithering.

### Per-substep pass list (all chained in one `stream << ...;`)

1. **`emitter_kernel`** — inject `density`, `temperature`, `fuel`, and a noisy upward
   `vy` inside a small bottom-centre source box (params: emitter centre/size, intensity,
   inflow velocity, time `t`); uses a smooth mask and `hash(cell, t)` jet noise so the plume
   breaks up. Disabled by a UI toggle / when intensity = 0.
2. **`forces_kernel`** — buoyancy `vy += buoyancy · (T − T_ambient) · dt`; weight
   `vy −= weight · density · dt`; wind vector `+= wind · dt`; drag `v *= exp(-drag·dt)`;
   clamp speed to `vmax`.
3. **Vorticity confinement** — `curl_kernel` (central differences of `v` → 3D curl +
   magnitude); `vorticity_kernel` computes `N = ∇|ω|/|∇|ω||` and adds
   `ε · (N × ω) · dt`.
4. **`advect_velocity_kernel`** — semi-Lagrangian RK2 backtrace through `vel`, trilinear
   sample (`buf` manual trilinear via 8 taps), clamp to domain, zero normal velocity in
   ghost layer (`x/y/z` wall conditions; top open for outflow or closed — choose **closed
   x/z, open top**: pressure `p = 0` at the top ghost layer, free outflow; walls Neumann).
   Optional MacCormack for scalars only in v1.
5. **`advect_scalars_kernel`** — advect `density`, `temperature`, `fuel` with the same
   backtrace (MacCormack + min/max limiter selectable; default semi-Lagrangian).
6. **`combustion_kernel`** (single dispatch over cells):
   - cooling `T = max(T − cool·dt, T_ambient)`;
   - if `T > T_ignition && fuel > 0`: `burn = min(fuel, burn_rate·dt)`, `fuel -= burn`,
     `T += burn·heat`, `density += burn·soot`;
   - dissipation `density *= exp(-dissipation·dt)` (velocity/ soot fade; smoke density is
     the renderer's extinction).
7. **`divergence3d_kernel`** — central differences of collocated velocity (face-based
   differences over 2 cells), `div = (∂vx/∂x + ∂vy/∂y + ∂vz/∂z)`, solid walls zero normal
   velocity contribution.
8. **Pressure projection** — `pressure3d_kernel` red-black Gauss–Seidel with parity
   `(x+y+z)&1` (two dispatches per iteration), 6-neighbour stencil, Neumann on solid walls,
   Dirichlet `p = 0` on the open top; `iterations` slider 10–80, default 32; warm start.
9. **`project3d_kernel`** — `v -= ∇p · dt / ρ` (central differences), enforce boundary
   normal velocity 0 and top outflow; optional pass to clamp `vmax`.
10. (Optional M4) **`occupancy_kernel`** — reduce density over 4×4×4 bricks into
    `occupancy` for the ray marcher's coarse skip.

Substeps slider 1–2 (default 1). Fixed `dt = 1/60`.

### 3D ray-march renderer (`raymarch.cpp`)

`render_volume_kernel` (`Kernel2D`, 16×16 block) over output image (interactive default
960×540 or window-sized; headless default 1024×1024 via CLI `--res`).

Inputs: `scal` (density, temperature), optionally `vel` (for detail modulation), `occupancy`,
output `Image<float>` (`PixelStorage::FLOAT4` for UI texture / `BYTE4` conversion for
capture), camera (eye, right/up/forward basis or yaw/pitch/dist/fov/target derived on host),
light dir/color, grid dims, marching parameters (steps, step size, shadow steps, jitter,
exposure, detail noise scale/amp, shadow enable).

Per pixel:
1. Ray from pixel (`uv → NDC → camera`) using the camera basis; intersect the unit-box AABB
   (slab test); miss → dark background gradient (deterministic, no bands).
2. March `march_steps` samples (`t0 + jitter·dt`, default 96–128, UI 32–256): jitter from a
   per-pixel interleaved-gradient-noise / hash of `(pixel, frame_parity)` — **blue-noise-like
   dithering to hide banding** (report §5.1). Step size `dt = box_diagonal / march_steps`.
   Early-out when transmittance `T < 0.01` or ray exits the box.
3. Trilinear sample `scal` at the sample position (manual 8-tap trilinear on `Buffer`;
   outside = 0); if `density < 1e-4` skip to next step (empty-space skip always on;
   optional coarse `occupancy` skip in M4).
4. Emission-absorption (front-to-back):
   - fire emission `Le = fire_ramp(T) · emission_strength · smoothstep(T_ignition, T_max, T)`
     with a black→red→orange→yellow→white ramp approximating blackbody;
   - smoke extinction `σ = extinction · density`; albedo grey-ish tinted by density;
   - **single scattering** (shadow toggle): march `shadow_steps` (default 8, UI 4–16) toward
     the directional light accumulating density → transmittance `Ts = exp(-τ)`; lighting
     `L = ambient + sun_color · Ts · phase(cosθ)` (simplified isotropic or Henyey–Greenstein
     `g=0.3`); `L += smoke_albedo · density · lighting`;
   - **procedural detail** (toggle): modulate sampled density by
     `1 + detail_amp · (fbm3(world_pos · detail_scale) − 0.5)` (hash-based value noise,
     deterministic) or offset sample by small curl noise advected by local speed — report
     §5.1 flow-aligned detail;
   - integrate `C += T · L · dt; T *= exp(-σ · dt)`.
5. Tonemap: exposure → simple `c/(1+c)` (or ACES fit) → gamma 1/2.2; alpha = 1. Background
   gradient pre-multiplied where the ray missed.

Headless capture: render into a `PixelStorage::BYTE4` image (or FLOAT4 + a tiny conversion
dispatch) and copy with `luisa::span` → `image_io::write(opts.image_path("eulerian_3d.png"), …)`.
Interactive: render into an `Image<float>` (`FLOAT4`) registered with the ImGui window's
`register_texture` and displayed via `ImGui::Image`.

### 3D interactive controls (ImGui "3D Volume" panel)

- **Canvas**: ray-marched image `ImGui::Image`; **LMB drag** = orbit (yaw/pitch), **wheel**
  = zoom (distance 0.8–4.0), **RMB/Middle drag** = pan camera target; camera params are host
  floats passed to the render kernel each frame (no recompile).
- **Physics sliders**: buoyancy, weight, vorticity ε, drag, cooling, dissipation,
  burn rate/heat/ignition temp, emitter intensity + inflow + emitter position (x,z), wind
  (x,y,z), pressure iterations, substeps.
- **Render sliders/toggles**: march steps, shadow steps, shadows on/off, detail noise
  on/off + scale/amp, exposure, emission strength, extinction, light azimuth/elevation,
  ambient, wireframe box on/off (draw AABB bounds as overlay), background.
- **Transport buttons**: Play/Pause (`Space`), Step (`.`), Reset (`R`), `Reseed emitter`.
- **Stats**: grid dims, sim ms, render ms, frame ms/FPS, memory estimate (MiB) computed on
  host from grid dims, active grid volume fraction (computed by an optional reduction kernel
  in M4).

### UI shell (`ui.cpp`)

One `ImGuiWindow` named "Eulerian Grid Methods — LuisaCompute" with
`Config{.size={1280, 800}, .resizable=true, .vsync=false, .docking=true}`.
Inside `window.with_frame([&]{ ... })`:
- docked panels "2D Lab" and "3D Volume" (which scene is stepped/rendered is governed by
  `--scene` and per-scene pause flags, so `--scene 2d` doesn't pay for 3D);
- optional "About" window with a short text map of report sections → features and key
  bindings;
- guard minimized window: `if (window.framebuffer())` before rendering/presenting;
- register textures once, unregister on shutdown/resize; `Sampler::linear_linear_zero()`
  for the canvas display (no mip sampling needed).
When the build has no GUI (`ENABLE_DISPLAY == 0`) and the user did not pass
`--headless/--offline/--capture` and the binary isn't `test_*`, log the same error style as
`mpm88.cpp` ("GUI support is disabled. Use --offline.") and return non-zero.

---

## 7. Validation and verification plan

### Built-in offline validation (host readback of the device buffers)

Headless path runs the bounded loop, then copies fields to host with
`buf.copy_to(luisa::span{host})`, synchronizes, and runs checks; every failure logs
`LUISA_ERROR`-style diagnostics and returns non-zero. All checks use tolerances, never
cross-backend bitwise equality.

**2D NS** (`grid2d.cpp`):
- finite: every field entry is finite;
- bounds: `|u|,|v| ≤ vmax`, `0 ≤ dye ≤ dye_cap`, `0 ≤ p ≤ p_cap`;
- incompressibility: after the final projection, `max |div|` over fluid cells `< 5e-3`
  (normalized by `1/dx`);
- boundary/obstacle: normal velocity on solid-adjacent faces `≈ 0`; dye painted into solid
  cells remains 0;
- dye decay: with brush off, total dye is non-increasing across the last N frames;
- projection convergence probe (one extra host-visible test at startup or `--self-test`):
  divergence residual after 60 iterations is lower than after 10 on the same pre-projection
  velocity field;
- repeatability: two headless runs with the same seed and frame count on the same backend
  produce the same FNV-1a hash of `u,v,dye` host arrays.

**2D CA** (`ca2d.cpp`):
- material ids in range; `life` within `[0, life_max]`;
- conserved material counts (SAND, WATER, WALL, PLANT) invariant when no brush used and no
  plant adjacent to fire; fire count reaches 0 after max lifetime; repeatable hash.

**3D gas** (`grid3d.cpp`):
- finite + bounds: `0 ≤ density ≤ density_cap`, `0 ≤ temperature ≤ temp_cap`,
  `0 ≤ fuel ≤ 1`, `|v| ≤ vmax`;
- after projection: `max |div|` over interior cells below tolerance; wall-normal velocity
  ≈ 0; top layer behaves as outflow;
- emitter check: total density increases over the first K frames with emitter on;
- combustion monotonicity: without emitter/fuel, temperature and density are non-increasing
  (cooling/dissipation); fuel never increases;
- repeatability hash of scalars+velocity across two runs (same backend/seed).

**Ray-marcher** (`raymarch.cpp`):
- output contains no NaN/Inf; mean luminance and non-background pixel coverage inside
  expected ranges (non-black, not fully saturated);
- shadow toggle check: mean luminance with shadows off is strictly greater than with
  shadows on for the same grid/camera (light is occluded);
- repeatability: same grid + camera + params → identical image hash across two runs
  (deterministic jitter uses only pixel index + an integer frame/fixed seed, not wall-clock
  time);
- optional `--compare <ref.png>` goes through `luisa::ref::compare_with_reference_file`
  (opt-in only; never auto-generate refs).

### Build/run verification commands (acceptance)

```powershell
python scripts/gen_build.py --check
xmake build example_eulerian_grid
xmake build test_eulerian_grid

# headless, deterministic, all backends
build/windows/x64/release/example_eulerian_grid.exe dx --headless --scene 2d --frames 120 --capture out/eulerian_2d.png
build/windows/x64/release/example_eulerian_grid.exe dx --headless --scene 3d --frames 48  --capture out/eulerian_3d.jpg
build/windows/x64/release/example_eulerian_grid.exe vk --headless --scene 3d --frames 48  --output-dir out
build/windows/x64/release/example_eulerian_grid.exe cuda --headless --scene 2d --frames 120 --output-dir out
# mirror test binary must never open a window
build/windows/x64/release/test_eulerian_grid.exe dx

# gallery integration
python scripts/headless_smoke.py --backend dx --filter example_eulerian_grid -k 1
python scripts/capture_gallery.py --backend dx --filter simulation
python scripts/make_doc_images.py
python scripts/gen_docs_index.py
```

Validation-layer runs while developing: `LUISA_VULKAN_VALIDATION=1` for vk and the DX
validation device config if available; `LUISA_DUMP_SOURCE=1` once to inspect generated code
when a backend miscompiles.

### Manual GUI checklist

- Window opens, panels dock; 2D canvas shows a live fluid; LMB drag injects dye + jet;
  RMB drag deflects; Ctrl+drag paints/erases obstacle; sliders change behaviour without
  recompiling; field-view combo shows speed/pressure/vorticity/divergence; pause/step/reset
  work; CA mode paints materials and fire spreads through plants; 3D panel shows a smoke
  plume, orbit/zoom/pan work, shadow and detail toggles visibly change the image; window
  resize/minimise doesn't crash; Esc closes; frame timing readout is sane.

### Performance targets (design goals, to be measured and recorded in the docs page)

| Workload | Target |
|---|---|
| 2D 256², 32 pressure iterations, 1 substep | < 2 ms GPU frame on RTX 3060-class; 60+ FPS interactive |
| 3D 64×64×128, 32 iterations, 1 substep | sim < 6 ms/frame |
| 3D ray march 960×540, 96 steps, 8 shadow steps | < 8 ms/frame |
| Headless 3D 48 frames + 1024² capture | < 10 s including compile, all of dx/vk/cuda |
| Memory 3D default | ≈ 40 MiB (quote report §6.1: 128³ ≈ 67 MB, 256³ ≈ 537 MB for 4 fp32 double-buffered fields) |

Measure with `luisa::Clock` around a `stream << ... << synchronize()` (interactive timing
with vsync off; report sim ms and render ms separately). Log the numbers in headless mode
too, so the docs page can quote measured anchors.

---

## 8. CLI and headless behaviour

`Options` = `luisa::ref::ExampleOptions` fields + example-specific flags parsed from the
remaining `argv` (ExampleOptions leaves unknown args in place):

| Flag | Meaning |
|---|---|
| `<backend>` (`argv[1]`) | `dx`, `vk`, `cuda` (also `fallback` if built) |
| `--headless`, `--offline` | no window/swapchain; bounded loop; validate; write image |
| `--scene 2d\|3d\|both` | scene selection; GUI default `both`, headless default `3d` |
| `--method ns\|ca` | 2D method; default `ns` |
| `--res2d N` | 2D grid size (default 256, clamp 64–512) |
| `--res3d XxYxZ` | 3D grid dims (default `64x64x128`, clamp each 16–256; total cell cap e.g. 4M) |
| `--frames N` / `--iterations N` | frame count (ExampleOptions `iterations`); default 120 (2D), 48 (3D) |
| `--seed N` | deterministic seed (default 42) |
| `--capture <file>` | write main image to exactly this path (extension picks container) |
| `--output-dir DIR` | where default `eulerian_2d.png` / `eulerian_3d.png` go |
| `--compare <ref.png>` / `-c` | opt-in PSNR/structural compare for the rendered 3D image |
| `--no-shadows`, `--steps N` | optional deterministic render controls for profiling/CI |

Headless behaviour:
- `StreamTag::COMPUTE` stream (no GRAPHICS/swapchain); create device, compile shaders once,
  upload seeds, run the bounded loop (2D: brush/injection schedule if a `--inject-demo` flag
  is added, otherwise seeded puffs + steady default emitter for 3D), run validation, read
  back display image, write via `image_io::write`, log a summary, return 0/1.
- If `argv[0]` filename starts with `test_`, force offline (voxel_raytracer pattern).
- Capture default image names: `eulerian_2d.png` (2D) / `eulerian_3d.png` (3D); `--scene both`
  writes the first through `opts.image_path(...)` (which claims `--capture`) and the other
  to `opts.output_dir`.

---

## 9. Documentation and gallery integration

- `docs/examples/example_eulerian_grid.md` following the existing template (Purpose,
  Architecture, Usage table, Result, See also), with two images:
  `docs/images/example_eulerian_grid_2d.jpg` and
  `docs/images/example_eulerian_grid_3d.jpg` produced by the headless commands above.
  Include the report traceability table (§1 of this plan), the CLI table, GUI controls,
  validation output excerpt, measured timings, and the memory math + report citations
  (Stable Fluids, GPU Gems 3, MacCormack, vorticity confinement, emission-absorption ray
  marching, §6.1 numbers).
- Run `python scripts/gen_docs_index.py` to regenerate `docs/README.md`.
- Update `scripts/capture_gallery.py` only if its manifest expects anything beyond
  `gallery_targets.json` (it is driven by `headless` args; the new entry should be picked up
  automatically).
- Add the target to `scripts/gallery_targets.json`, regenerate build files, never hand-edit
  generated `src/simulation/{CMakeLists.txt,xmake.lua}`.

---

## 10. Milestones (each ends with a buildable, runnable, verifiable state)

| # | Deliverable | Exit gate |
|---|---|---|
| **M0** | Skeleton: `options.h`, `main.cpp`, registration in `gallery_targets.json`, `gen_build.py`, headless stub writing a background image, GUI window with empty canvas + About panel, docs stub | `gen_build.py --check`; `xmake build example_eulerian_grid`; `--headless --capture` writes a valid PNG; `test_eulerian_grid dx` exits 0 offline; GUI opens (manual) |
| **M1** | 2D MAC Stable Fluids: buffers, splat, semi-Lagrangian advection, buoyancy, vorticity, red-black pressure projection, gradient subtraction, boundary pass, display kernel, all 2D ImGui controls + mouse painting, headless validation | 2D headless passes all checks on dx/vk/cuda; interactive 60 FPS target measured; mouse painting works; determinism hash stable |
| **M2** | 2D accuracy + CA: MacCormack advection (scalar first then velocity) with limiter + advection comparison probe; CA materials/propose/resolve kernels, CA palette/brush/UI, mass-conservation validation | MacCormack check improves bump retention vs semi-Lagrangian in the offline probe; CA headless validation passes; GUI method switch works |
| **M3** | 3D gas solver: padded 3D buffers, emitter, forces, 3D vorticity, semi-Lagrangian advection, combustion, red-black projection, boundary/top outflow, 3D validation, headless smoke test | 3D headless validation passes on dx/vk/cuda (`--scene 3d --frames 48`); divergence/finite/emitter checks pass; sim timing logged |
| **M4** | Ray-marched renderer: camera, AABB, jittered stepping, trilinear sampling, emission-absorption, fire ramp, tonemap; then shadow single scattering, detail noise, coarse occupancy skip; 3D ImGui panel (orbit/zoom/pan + all sliders); capture path | 3D capture image is non-black, shadow toggle check passes, deterministic image hash stable; interactive frame target measured; docs images captured |
| **M5** | Hardening + docs: full validation matrix on dx/vk/cuda (and fallback if built), validation layers, CLI polish (`--res3d`, `--seed`, `--no-shadows`, `--steps`), docs page + images + index, `headless_smoke.py` / `capture_gallery.py` runs, manual GUI checklist | all §7 commands green; docs page renders; no warnings/errors in headless logs; measured numbers recorded |
| **M6** | Stretch (only if M0–M5 are green and cheap): geometric multigrid V-cycle pressure option (2D then 3D, report §6.2); FP16 field storage toggle (§6.1); sparse active-region skip / coarse occupancy skip in ray march; advection-reflection; heightfield shallow-water mini-mode; marching-cubes isosurface view for a liquid density field (§5.2) | each stretch item is behind its own UI/CLI flag, validated with the same framework, and documented as optional |

Out of scope for all milestones: FLIP/MPM hybrids, learned Poisson solvers, mobile/WebGPU,
cross-backend pixel-reference gating.

---

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Numerical blow-up / NaN from advection or pressure solve | clamp `|u|`/`vmax`, CFL-scaled `dt`/substeps, MacCormack min/max limiter, warm-started projection, finite checks in headless validation, default conservative parameters |
| Intra-dispatch read/write races | ping-pong every advected field; red-black parity dispatches for Gauss–Seidel; single-owner splat kernel; CA proposal/atomic-claim two-phase update; never read+write the same buffer across neighbours |
| Backend differences (dx/vk/cuda) | fields in `Buffer<float>` (no sampler dependence), manual bilinear/trilinear, no atomics in the NS/Gas solvers (only CA claim), deterministic ordering, tolerance-based validation; test all three backends and validation layers |
| CPU dispatch overhead (80+ dispatches/frame) | chain all per-frame dispatches in one `stream << ...;`; keep default iterations 32; combine small passes where trivially safe; measure with timing hooks |
| GUI build without window / headless CI | `#if ENABLE_DISPLAY` guard everywhere; `test_*` forced offline; CMake build outside GUI guard still compiles the headless path; `--headless` uses `StreamTag::COMPUTE` and no ImGui types |
| ImGui texture/framebuffer lifetime on resize/minimise | follow `src/gui/imgui.cpp`: check `window.framebuffer()` before rendering, register textures once and unregister on shutdown, avoid touching GUI when minimized |
| Scope creep (CA, multigrid, CA materials) | locked v1 scope; CA is a simplified rule set; multigrid/FP16/SWE are M6 stretch items behind flags |
| Determinism regressions | all randomness from device hash of `(index, seed, step)`; no wall-clock or host RNG in headless; repeatability hashes in offline validation; fixed dt |
| Build file drift | only edit `scripts/gallery_targets.json`, regenerate with `gen_build.py`, gate with `--check` |
| Multi-file C++ shader typing / compile times | PIMPL holds `auto` shaders in the `.cpp`; compile once at startup; parameter changes are kernel args, never recompiles |

---

## 12. Traceability: report → plan

| Report section / technique | Where it lands in this plan |
|---|---|
| §1.1 Eulerian grid vs Lagrangian, MAC staggered grid, pressure projection | 2D MAC solver (§4), 3D dense gas grid (§6), non-goals list (§1) |
| §2.1 Stable Fluids loop, GPU Gems five-pass structure | 2D pass list (§4): splat → advect → forces → vorticity → project; docs page architecture |
| §2.2 Accuracy ladder: vorticity confinement, BFECC/MacCormack, advection-reflection | vorticity in M1/M3; MacCormack + limiter in M2; advection-reflection in M6; offline convergence/retention probes (M2) |
| §2.2/§6.2 Poisson bottleneck, red-black GS, multigrid/learned solvers | red-black Gauss–Seidel iterations slider (v1); multigrid V-cycle M6; learned solver explicitly non-goal |
| §3.1 2D cellular automata (Noita/Far Cry 2/Game of Flow lessons) | CA material mode (§5): tiny per-cell state, burnable plants, active rule table, deterministic hashes |
| §3.2 Shipped 2D examples checklist (coarsest grid, small state, render reads grid) | 256² grid, 1-word CA cells, display kernel reads sim buffers directly, brush interaction |
| §4.1 3D gas volumes, 64×64×128 GPU Gems 3 anchor | default 3D grid 64×64×128, collocated solver, smoke/fire combustion |
| §4.2–4.3 Reduced/hybrid liquids, why full 3D liquids are rare | Explicit non-goals; heightfield SWE / marching cubes listed as M6 stretch only |
| §5.1 Volumetric ray marching: emission-absorption, empty-space skip, dithering, shadowed single scattering, flow-aligned detail | ray-march renderer (§6): IGN/hash jitter, early-out, trilinear sample, shadow march, fire ramp, procedural detail noise |
| §5.2 Isosurface extraction / mesh shaders | M6 stretch; documented as out of v1 |
| §6.1 Memory wall numbers (128³≈67 MB, 256³≈537 MB, 256 MB budget) | 3D memory table (~40 MiB at 64×64×128), docs page quotes report numbers; FP16 M6 |
| §7 Decision framework / §8 Tooling checklist & capability checklist | Method switch (NS vs CA) in UI, docs page decision notes, validation matrix (finite/divergence/conservation/determinism/timing) mirrors the capability checklist |
| §9 Outlook (multigrid, hybridization, authoring, CA expansion) | M6 stretch list and future-work section of the docs page |

---

## 13. Definition of done

1. `example_eulerian_grid` builds via both generated xmake and CMake targets; `gen_build.py
   --check` passes.
2. GUI: one window with the interactive 2D lab (NS + CA) and 3D ray-marched volume with
   orbit camera and controls; all manual checklist items pass.
3. Headless: deterministic `--scene 2d|3d` runs with validation pass on `dx`, `vk`, `cuda`;
   `--capture` writes the 2D and 3D doc images; `test_eulerian_grid` mirror never opens a
   window and exits 0.
4. `scripts/headless_smoke.py --filter example_eulerian_grid` and
   `scripts/capture_gallery.py --filter simulation` succeed for dx (and vk/cuda where the
   build provides them).
5. `docs/examples/example_eulerian_grid.md` + two images + regenerated `docs/README.md`
   exist and describe architecture, controls, CLI, validation evidence, measured timings,
   memory numbers, report traceability, and limitations.
6. No `throw`/RTTI in new code, `luisa::span` used for transfers, no edits to generated
   build files by hand, no data/ or build artifacts committed.
