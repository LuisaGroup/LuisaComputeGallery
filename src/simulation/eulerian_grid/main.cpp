// Eulerian Grid Methods example -- entry point.
//
// One target with two scenes:
//   * 2D interactive lab: MAC Stable Fluids (semi-Lagrangian / MacCormack,
//     vorticity confinement, red-black pressure projection) and a deterministic
//     cellular automata material mode (sand / water / plants / fire / smoke).
//   * 3D Eulerian smoke & fire volume (collocated grid, buoyancy, vorticity,
//     combustion, red-black pressure projection) rendered by volumetric ray
//     marching with shadowed single scattering and dithering.
//
// Headless mode (--headless/--offline/--capture/--compare) runs a deterministic
// bounded loop, validates the numerical state from host readbacks and writes
// the captured image. The `test_eulerian_grid` mirror binary is forced offline.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/command_list.h>

#include "../../common/image_io.h"
#include "../../common/reference_compare.h"

#include "ca2d.h"
#include "grid2d.h"
#include "grid3d.h"
#include "options.h"
#include "raymarch.h"
#include "ui.h"
#include "validation.h"

#ifndef ENABLE_DISPLAY
#ifdef LUISA_ENABLE_GUI
#define ENABLE_DISPLAY 1
#endif
#endif

#if ENABLE_DISPLAY
#include <imgui.h>
#include <luisa/gui/imgui_window.h>
#endif

using namespace luisa;
using namespace luisa::compute;
using namespace eulerian;

namespace {

void print_usage(const char *argv0) {
    LUISA_INFO("Usage: {} <backend> [--headless|--offline] [--scene 2d|3d|both] [--method ns|ca]",
               argv0);
    LUISA_INFO("         [--res2d N] [--res3d XxYxZ] [--seed N] [--frames N] [--res WxH]");
    LUISA_INFO("         [--steps N] [--shadow-steps N] [--no-shadows] [--no-detail]");
    LUISA_INFO("         [--capture <file>] [--output-dir <dir>] [--compare <ref.png>]");
    LUISA_INFO("  <backend>: cuda, dx, metal, vk, hip, fallback");
    LUISA_INFO("  --headless/--offline: no window; run bounded validation loop and capture");
    LUISA_INFO("  --scene: 2d, 3d or both (default: both in GUI, 3d in headless)");
    LUISA_INFO("  --method: 2d method, ns (Stable Fluids) or ca (cellular automata)");
}

void maybe_compare(validation::Report &report, const luisa::vector<uint8_t> &rgba,
                   uint32_t width, uint32_t height, const Options &opt) {
    if (!opt.base.compare_path) { return; }
    auto result = luisa::ref::compare_with_reference_file(
        rgba.data(), static_cast<int>(width), static_cast<int>(height), 4,
        *opt.base.compare_path);
    LUISA_INFO("Reference comparison: {} ({})", result.passed ? "PASSED" : "FAILED",
               result.message);
    if (!result.passed) {
        report.ok = false;
        ++report.failures;
    }
}

int run_headless_2d(Device &device, Stream &stream, const Options &opt,
                    const luisa::filesystem::path &output_path, bool do_compare) {
    validation::Report report;
    constexpr uint32_t display_size = 1024u;
    constexpr uint32_t display_pixels = display_size * display_size;

    if (opt.method == Method2D::CellularAutomata) {
        CellularAutomaton2D ca{device, opt.res2d, opt.seed};
        ca.reset(stream);
        const auto frames = opt.frames_explicit ? opt.base.iterations : 160u;
        const auto phase1 = std::max<uint32_t>(8u, frames / 3u);
        const auto early_frame = std::max<uint32_t>(1u, phase1 - 10u);
        CA2DCounts early_counts{}, mid_counts{};
        Clock clock;
        for (uint32_t f = 0u; f < phase1; ++f) {
            ca.step(stream);
            if (f + 1u == early_frame) { early_counts = ca.counts(stream); }
        }
        mid_counts = ca.counts(stream);
        bool conserved_phase1 = early_counts.wall == mid_counts.wall &&
                                early_counts.sand == mid_counts.sand &&
                                early_counts.water == mid_counts.water &&
                                early_counts.plant == mid_counts.plant;
        report.require(conserved_phase1, "CA conserved materials changed before ignition");
        ca.brush(stream, make_float2(0.80f, 0.09f), static_cast<uint32_t>(Material::Fire), 0.055f);
        for (uint32_t f = phase1; f < frames; ++f) { ca.step(stream); }
        auto val = ca.validate(stream, mid_counts);
        if (!val.ok) {
            report.ok = false;
            ++report.failures;
        }
        auto hash_first = val.state_hash;
        stream << synchronize();
        auto sim_ms = clock.toc();
        LUISA_INFO("Headless 2D CA: {} frames in {:.1f} ms", frames, sim_ms);

        Image<float> display = device.create_image<float>(PixelStorage::BYTE4,
                                                          make_uint2(display_size, display_size));
        ca.render(stream, display);
        luisa::vector<uint8_t> host(static_cast<size_t>(display_pixels) * 4u);
        stream << display.copy_to(luisa::span{host}) << synchronize();
        auto stats = validation::image_stats(host.data(), display_size, display_size, 20u);
        LUISA_INFO("2D CA image stats: coverage={:.3f} mean_lum={:.4f} max={}",
                   stats.coverage, stats.mean_luminance, int(stats.max_channel));
        report.require(stats.coverage > 0.06, "CA image has too little foreground");
        report.require(stats.mean_luminance > 0.01, "CA image is too dark");
        report.require(stats.max_channel > 60, "CA image has no bright pixels");
        if (!luisa::gallery::image_io::write(output_path, host.data(), display_size,
                                             display_size, 4u)) {
            report.require(false, "CA image write failed");
        }
        if (do_compare) { maybe_compare(report, host, display_size, display_size, opt); }

        // Repeatability: rerun the exact same schedule and compare the state hash.
        ca.reset(stream);
        for (uint32_t f = 0u; f < phase1; ++f) { ca.step(stream); }
        ca.brush(stream, make_float2(0.80f, 0.09f), static_cast<uint32_t>(Material::Fire), 0.055f);
        for (uint32_t f = phase1; f < frames; ++f) { ca.step(stream); }
        auto hash_second = ca.state_hash(stream);
        report.require(hash_first == hash_second, "CA run is not repeatable");
        LUISA_INFO("Headless 2D CA finished: {} frames, wrote '{}'", frames, output_path.string());
        return report.ok ? 0 : 1;
    }

    // 2D Navier-Stokes.
    Solver2D solver{device, opt.res2d, opt.seed};
    solver.reset(stream);
    const auto frames = opt.frames_explicit ? opt.base.iterations : 120u;
    const auto inject_frames = std::min<uint32_t>(frames / 2u, 24u);
    const auto mid_frame = inject_frames + std::max<uint32_t>(1u, (frames - inject_frames) / 2u);
    auto inject = [&](uint32_t f) {
        if (f >= inject_frames) { return; }
        float t = static_cast<float>(f);
        Brush2D brush;
        brush.center = make_float2(0.5f + 0.07f * std::sin(t * 0.23f), 0.075f);
        brush.radius = 0.036f;
        brush.force = make_float2(0.35f * std::cos(t * 0.19f), 1.6f);
        brush.dye = 0.35f;
        brush.mode = 0u;
        solver.splat(stream, brush);
    };
    Clock clock;
    float total_dye_mid = 0.0f;
    const auto mid_capture_frame = std::min(mid_frame, frames);
    for (uint32_t f = 0u; f < frames; ++f) {
        inject(f);
        solver.step(stream);
        if (f + 1u == mid_capture_frame) { total_dye_mid = solver.total_dye(stream); }
    }
    stream << synchronize();
    auto sim_ms = clock.toc();
    LUISA_INFO("Headless 2D NS: {} frames in {:.1f} ms", frames, sim_ms);
    auto val = solver.validate(stream, frames > inject_frames + 2u ? total_dye_mid : 0.0f);
    if (!val.ok) {
        report.ok = false;
        ++report.failures;
    }

    Image<float> display = device.create_image<float>(PixelStorage::BYTE4,
                                                      make_uint2(display_size, display_size));
    solver.params().field_view = 0u;
    solver.params().palette = 1u;
    solver.render(stream, display);
    luisa::vector<uint8_t> host(static_cast<size_t>(display_pixels) * 4u);
    stream << display.copy_to(luisa::span{host}) << synchronize();
    auto stats = validation::image_stats(host.data(), display_size, display_size, 18u);
    LUISA_INFO("2D NS image stats: coverage={:.3f} mean_lum={:.4f} max={}",
               stats.coverage, stats.mean_luminance, int(stats.max_channel));
    report.require(stats.coverage > 0.01, "2D image has too little dye coverage");
    report.require(stats.mean_luminance > 0.002, "2D image is nearly black");
    report.require(stats.max_channel > 80, "2D image has no bright pixels");
    if (!luisa::gallery::image_io::write(output_path, host.data(), display_size,
                                         display_size, 4u)) {
        report.require(false, "2D image write failed");
    }
    if (do_compare) { maybe_compare(report, host, display_size, display_size, opt); }

    // Repeatability: rerun the same schedule and compare the state hash.
    solver.reset(stream);
    for (uint32_t f = 0u; f < frames; ++f) {
        inject(f);
        solver.step(stream);
    }
    auto hash_second = solver.state_hash(stream);
    report.require(val.state_hash == hash_second, "2D NS run is not repeatable");

    // Pressure solver convergence probe (10 vs 60 red-black Gauss-Seidel iterations).
    float residual_10 = 0.0f, residual_60 = 0.0f;
    solver.pressure_convergence_probe(stream, residual_10, residual_60);
    report.require(std::isfinite(residual_10) && std::isfinite(residual_60),
                   "2D pressure residual is non-finite");
    report.require(residual_60 < residual_10 * 0.75f,
                   "2D pressure solver did not reduce the residual with more iterations");
    LUISA_INFO("Headless 2D NS finished: {} frames, wrote '{}'", frames, output_path.string());
    return report.ok ? 0 : 1;
}

int run_headless_3d(Device &device, Stream &stream, const Options &opt,
                    const luisa::filesystem::path &output_path, bool do_compare) {
    validation::Report report;
    Solver3D solver{device, opt.res3d, opt.seed};
    auto &p = solver.params();
    p.advection = 0u;
    const auto frames = opt.frames_explicit ? opt.base.iterations : 48u;
    solver.reset(stream);
    Clock clock;
    float density_at_frame_2 = 0.0f;
    const auto frame2 = std::min<uint32_t>(2u, frames);
    for (uint32_t f = 0u; f < frames; ++f) {
        solver.step(stream);
        if (f + 1u == frame2) {
            double d = 0.0, t = 0.0, fu = 0.0;
            solver.totals(stream, d, t, fu);
            density_at_frame_2 = static_cast<float>(d);
        }
    }
    stream << synchronize();
    auto sim_ms = clock.toc();
    LUISA_INFO("Headless 3D: {} frames in {:.1f} ms ({:.2f} ms/frame)", frames, sim_ms,
               sim_ms / static_cast<double>(std::max(1u, frames)));
    auto val = solver.validate(stream, frames > frame2 ? density_at_frame_2 : 0.0f);
    if (!val.ok) {
        report.ok = false;
        ++report.failures;
    }

    const auto rw = opt.render_res.x;
    const auto rh = opt.render_res.y;
    RayMarchRenderer renderer{device, make_uint2(rw, rh), opt.seed};
    Image<float> display = device.create_image<float>(PixelStorage::BYTE4, make_uint2(rw, rh));
    auto make_params = [&]() {
        RayMarchParams rp;
        OrbitCamera cam;
        rp.eye = cam.eye();
        rp.target = cam.target;
        rp.fov = cam.fov;
        rp.march_steps = opt.march_steps;
        rp.shadow_steps = opt.shadow_steps;
        rp.shadows = opt.shadows;
        rp.detail = opt.detail;
        return rp;
    };
    auto rp = make_params();
    Clock render_clock;
    renderer.render(stream, display, solver.scalars(), solver.dims(), rp);
    luisa::vector<uint8_t> host(static_cast<size_t>(rw) * rh * 4u);
    stream << display.copy_to(luisa::span{host}) << synchronize();
    auto render_ms = render_clock.toc();
    LUISA_INFO("3D ray march: {}x{}, {} steps, shadows={}, detail={} in {:.1f} ms",
               rw, rh, rp.march_steps, rp.shadows ? "on" : "off",
               rp.detail ? "on" : "off", render_ms);
    auto stats = validation::image_stats(host.data(), rw, rh, 30u);
    LUISA_INFO("3D image stats: coverage={:.3f} mean_lum={:.4f} max={}",
               stats.coverage, stats.mean_luminance, int(stats.max_channel));
    report.require(stats.coverage > 0.008, "3D image has too little volume coverage");
    report.require(stats.mean_luminance > 0.005, "3D image is nearly black");
    report.require(stats.max_channel > 100, "3D image has no bright fire pixels");
    if (!luisa::gallery::image_io::write(output_path, host.data(), rw, rh, 4u)) {
        report.require(false, "3D image write failed");
    }
    if (do_compare) { maybe_compare(report, host, rw, rh, opt); }

    // Render repeatability.
    Image<float> display_repeat = device.create_image<float>(PixelStorage::BYTE4, make_uint2(rw, rh));
    renderer.render(stream, display_repeat, solver.scalars(), solver.dims(), rp);
    luisa::vector<uint8_t> host_repeat(host.size());
    stream << display_repeat.copy_to(luisa::span{host_repeat}) << synchronize();
    report.require(validation::hash_vector(host_repeat) == validation::hash_vector(host),
                   "3D render is not repeatable");

    // Shadows on versus off: shadowing can only reduce scattered light, so the
    // shadowed render must not be brighter than the unshadowed one (and the
    // directional light must actually reach the smoke). Both renders always use
    // explicit flags independent of the command line --no-shadows switch.
    auto rp_shadow_on = rp;
    rp_shadow_on.shadows = true;
    auto rp_shadow_off = rp;
    rp_shadow_off.shadows = false;
    Image<float> display_shadow_on = device.create_image<float>(PixelStorage::BYTE4, make_uint2(rw, rh));
    Image<float> display_shadow_off = device.create_image<float>(PixelStorage::BYTE4, make_uint2(rw, rh));
    renderer.render(stream, display_shadow_on, solver.scalars(), solver.dims(), rp_shadow_on);
    renderer.render(stream, display_shadow_off, solver.scalars(), solver.dims(), rp_shadow_off);
    luisa::vector<uint8_t> host_shadow_on(host.size());
    luisa::vector<uint8_t> host_shadow_off(host.size());
    stream << display_shadow_on.copy_to(luisa::span{host_shadow_on})
           << display_shadow_off.copy_to(luisa::span{host_shadow_off}) << synchronize();
    auto stats_shadow_on = validation::image_stats(host_shadow_on.data(), rw, rh, 30u);
    auto stats_shadow_off = validation::image_stats(host_shadow_off.data(), rw, rh, 30u);
    LUISA_INFO("3D shadow comparison: mean_lum shadows_on={:.4f} shadows_off={:.4f}",
               stats_shadow_on.mean_luminance, stats_shadow_off.mean_luminance);
    auto changed = validation::count_changed_pixels(host_shadow_on.data(), host_shadow_off.data(), rw, rh, 1);
    auto changed_fraction = static_cast<double>(changed) / (static_cast<double>(rw) * rh);
    LUISA_INFO("3D shadow changed pixel fraction: {:.4f}", changed_fraction);
    report.require(stats_shadow_off.mean_luminance > stats_shadow_on.mean_luminance + 1e-6,
                   "3D shadows did not darken the image");
    report.require(changed_fraction > 0.002, "3D shadows did not change any pixels");

    // Solver state repeatability.
    solver.reset(stream);
    for (uint32_t f = 0u; f < frames; ++f) { solver.step(stream); }
    auto hash_second = solver.state_hash(stream);
    report.require(val.state_hash == hash_second, "3D solver run is not repeatable");

    // Combustion monotonicity probe: emitter off first, fuel must not grow.
    p.emitter_intensity = 0.0f;
    double fuel_before = 0.0, fuel_after = 0.0;
    {
        double d = 0.0, t = 0.0;
        solver.totals(stream, d, t, fuel_before);
        for (uint32_t f = 0u; f < 20u; ++f) { solver.step(stream); }
        solver.totals(stream, d, t, fuel_after);
    }
    LUISA_INFO("3D emitter-off fuel probe: fuel {:.3f}->{:.3f}", fuel_before, fuel_after);
    report.require(fuel_after <= fuel_before + 1e-3,
                   "3D fuel increased with emitter disabled");
    // Pure cooling/dissipation probe: disable combustion and buoyancy so the
    // density and temperature totals must decay monotonically.
    p.burn_rate = 0.0f;
    p.buoyancy = 0.0f;
    p.weight = 0.0f;
    p.vorticity = 0.0f;
    p.wind = make_float3(0.0f);
    p.drag = 4.0f;
    p.emitter_intensity = 0.0f;
    for (uint32_t f = 0u; f < 10u; ++f) { solver.step(stream); }
    double d0 = 0.0, t0 = 0.0, f0 = 0.0;
    solver.totals(stream, d0, t0, f0);
    for (uint32_t f = 0u; f < 8u; ++f) { solver.step(stream); }
    double d1 = 0.0, t1 = 0.0, f1 = 0.0;
    solver.totals(stream, d1, t1, f1);
    LUISA_INFO("3D decay probe: density {:.3f}->{:.3f} temp {:.3f}->{:.3f} fuel {:.3f}->{:.3f}",
               d0, d1, t0, t1, f0, f1);
    report.require(f1 <= f0 * 1.01 + 1e-2, "3D fuel increased with combustion disabled");
    report.require(d1 <= d0 * 1.005 + 1e-3, "3D density increased with combustion disabled");
    report.require(t1 <= t0 * 1.005 + 1e-3, "3D temperature increased with combustion disabled");

    LUISA_INFO("Headless 3D finished: {} frames, wrote '{}'", frames, output_path.string());
    return report.ok ? 0 : 1;
}

#if ENABLE_DISPLAY
int run_gui(Device &device, Stream &stream, const Options &opt, bool run2d, bool run3d) {
    luisa::unique_ptr<Solver2D> solver2d;
    luisa::unique_ptr<CellularAutomaton2D> ca2d;
    luisa::unique_ptr<Solver3D> solver3d;
    luisa::unique_ptr<RayMarchRenderer> renderer;
    Image<float> display2d;
    Image<float> display3d;
    if (run2d) {
        solver2d = luisa::make_unique<Solver2D>(device, opt.res2d, opt.seed);
        ca2d = luisa::make_unique<CellularAutomaton2D>(device, opt.res2d, opt.seed);
        solver2d->reset(stream);
        ca2d->reset(stream);
        display2d = device.create_image<float>(PixelStorage::FLOAT4, make_uint2(1024u, 1024u));
    }
    if (run3d) {
        solver3d = luisa::make_unique<Solver3D>(device, opt.res3d, opt.seed);
        renderer = luisa::make_unique<RayMarchRenderer>(device, make_uint2(960u, 540u), opt.seed);
        solver3d->reset(stream);
        display3d = device.create_image<float>(PixelStorage::FLOAT4, make_uint2(960u, 540u));
    }
    OrbitCamera camera;
    RayMarchParams render_params;
    render_params.march_steps = opt.march_steps;
    render_params.shadow_steps = opt.shadow_steps;
    render_params.shadows = opt.shadows;
    render_params.detail = opt.detail;
    Ui2DState ui2d;
    Ui3DState ui3d;
    stream << synchronize();

    ImGuiWindow window{device, stream, "Eulerian Grid Methods - LuisaCompute",
                       {.size = make_uint2(1440u, 900u), .vsync = false}};
    window.with_context([&] {
        ImGui::StyleColorsDark();
    });
    uint64_t texture2d = 0u;
    uint64_t texture3d = 0u;
    if (run2d) { texture2d = window.register_texture(display2d, Sampler::linear_linear_zero()); }
    if (run3d) { texture3d = window.register_texture(display3d, Sampler::linear_linear_zero()); }

    auto clear_background = device.compile<2>([](ImageFloat image) noexcept {
        image.write(dispatch_id().xy(), make_float4(0.018f, 0.022f, 0.032f, 1.0f));
    });
    Clock frame_clock;
    while (!window.should_close()) {
        window.prepare_frame();
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) { window.set_should_close(); }
        if (ImGui::IsKeyPressed(ImGuiKey_Space)) {
            if (run2d) { ui2d.paused = !ui2d.paused; }
            if (run3d) { ui3d.paused = !ui3d.paused; }
        }
        if (ImGui::IsKeyPressed(ImGuiKey_R)) {
            if (run2d) {
                if (ui2d.method == 0u) {
                    solver2d->reset(stream);
                } else {
                    ca2d->reset(stream);
                }
            }
            if (run3d) { solver3d->reset(stream); }
        }
        if (ImGui::IsKeyPressed(ImGuiKey_C) && run2d && ui2d.method == 0u) {
            solver2d->clear_dye(stream);
        }
        bool step_all = ImGui::IsKeyPressed(ImGuiKey_Period);

        if (run2d) {
            bool advance = !ui2d.paused || ui2d.step_once || step_all;
            if (ui2d.method == 0u) {
                if (advance) { solver2d->step(stream); }
                solver2d->render(stream, display2d);
            } else {
                if (advance) { ca2d->step(stream); }
                ca2d->render(stream, display2d);
            }
            ui2d.step_once = false;
        }
        if (run3d) {
            bool advance = !ui3d.paused || ui3d.step_once || step_all;
            if (advance) { solver3d->step(stream); }
            render_params.eye = camera.eye();
            render_params.target = camera.target;
            render_params.fov = camera.fov;
            renderer->render(stream, display3d, solver3d->scalars(), solver3d->dims(),
                             render_params);
            ui3d.step_once = false;
        }
        if (window.framebuffer()) {
            stream << clear_background(window.framebuffer()).dispatch(window.framebuffer().size());
        }
        if (run2d) { draw_2d_panel(texture2d, *solver2d, *ca2d, stream, ui2d); }
        if (run3d) { draw_3d_panel(texture3d, *solver3d, camera, render_params, stream, ui3d); }
        window.render_frame();
        auto ms = static_cast<float>(frame_clock.toc());
        ui2d.frame_ms = ms;
        ui3d.frame_ms = ms;
        frame_clock.tic();
    }
    stream << synchronize();
    return 0;
}
#endif

}// namespace

int main(int argc, char *argv[]) {
    Context context{argv[0]};
    if (argc <= 1) {
        print_usage(argv[0]);
        return 1;
    }
    auto opt = parse_options(argc, argv);
    if (!opt.valid) {
        LUISA_WARNING("Invalid command line: {}", opt.error);
        return 1;
    }
    auto executable_name = luisa::filesystem::path{argv[0]}.filename().string();
    if (luisa::string_view{executable_name}.starts_with("test_")) {
        opt.base.offline = true;
    }
#if !ENABLE_DISPLAY
    if (!opt.base.offline) {
        LUISA_ERROR("GUI support is disabled. Use --offline.");
        return 1;
    }
#else
    static_cast<void>(executable_name);
#endif

    Device device = context.create_device(argv[1]);
    Stream stream = device.create_stream(opt.base.offline ? StreamTag::COMPUTE
                                                          : StreamTag::GRAPHICS);
    bool run2d = opt.scene == SceneMode::Scene2D || opt.scene == SceneMode::Both;
    bool run3d = opt.scene == SceneMode::Scene3D || opt.scene == SceneMode::Both;

    if (opt.base.offline) {
        std::string scene_name;
        if (opt.scene == SceneMode::Scene2D) {
            scene_name = opt.method == Method2D::CellularAutomata ? "2d CA" : "2d NS";
        } else if (opt.scene == SceneMode::Scene3D) {
            scene_name = "3d";
        } else {
            scene_name = "both";
        }
        LUISA_INFO("Headless eulerian grid: scene={}, seed={}", scene_name, opt.seed);
        bool ok = true;
        if (run2d) {
            auto path = opt.base.image_path("eulerian_2d.png");
            bool compare_here = opt.scene == SceneMode::Scene2D && opt.base.compare_path.has_value();
            ok &= run_headless_2d(device, stream, opt, path, compare_here) == 0;
        }
        if (run3d) {
            auto path = opt.base.image_path("eulerian_3d.png");
            bool compare_here = opt.scene != SceneMode::Scene2D && opt.base.compare_path.has_value();
            ok &= run_headless_3d(device, stream, opt, path, compare_here) == 0;
        }
        if (opt.base.compare_path && !run2d && !run3d) {
            LUISA_WARNING("Nothing to compare: no scene was run.");
        }
        if (ok) {
            LUISA_INFO("Headless eulerian grid finished: PASSED.");
        } else {
            LUISA_WARNING("Headless eulerian grid finished: FAILED.");
        }
        return ok ? 0 : 1;
    }

#if ENABLE_DISPLAY
    return run_gui(device, stream, opt, run2d, run3d);
#else
    LUISA_ERROR("GUI support is disabled. Use --offline.");
    return 1;
#endif
}
