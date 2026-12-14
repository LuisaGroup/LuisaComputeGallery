// Eulerian Grid Methods example -- ImGui panels for the 2D lab and 3D volume.
#include "ui.h"

#include <algorithm>
#include <cmath>

#ifndef ENABLE_DISPLAY
#ifdef LUISA_ENABLE_GUI
#define ENABLE_DISPLAY 1
#endif
#endif

#if ENABLE_DISPLAY

#include <imgui.h>

namespace eulerian {

namespace {

const char *kFieldViews = "Dye\0Speed\0Pressure\0Vorticity\0Divergence\0";
const char *kPalettes = "Ink\0Fire\0Ember\0";
const char *kAdvection = "Semi-Lagrangian\0MacCormack\0";
const char *kMaterials = "Empty\0Wall\0Sand\0Water\0Plant\0Fire\0Smoke\0Steam\0";

}// namespace

void draw_2d_panel(uint64_t texture_id, Solver2D &solver, CellularAutomaton2D &ca,
                   Stream &stream, Ui2DState &state) {
    ImGui::SetNextWindowPos(ImVec2(16.0f, 16.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(560.0f, 820.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("2D Lab");

    auto &io = ImGui::GetIO();
    auto avail = ImGui::GetContentRegionAvail().x;
    auto canvas = std::clamp(avail, 220.0f, 520.0f);
    ImGui::Image(texture_id, ImVec2(canvas, canvas));
    auto hovered = ImGui::IsItemHovered();
    auto rect_min = ImGui::GetItemRectMin();
    auto rect_max = ImGui::GetItemRectMax();
    auto mx = (io.MousePos.x - rect_min.x) / (rect_max.x - rect_min.x);
    auto my = 1.0f - (io.MousePos.y - rect_min.y) / (rect_max.y - rect_min.y);
    bool inside = hovered && mx >= 0.0f && mx <= 1.0f && my >= 0.0f && my <= 1.0f;
    if (inside) {
        bool left = ImGui::IsMouseDown(ImGuiMouseButton_Left);
        bool right = ImGui::IsMouseDown(ImGuiMouseButton_Right);
        if (left || right) {
            float2 center = make_float2(std::clamp(mx, 0.0f, 1.0f), std::clamp(my, 0.0f, 1.0f));
            float2 delta = make_float2(0.0f);
            if (state.has_last_mouse) { delta = center - state.last_mouse; }
            if (state.method == 0u) {
                Brush2D brush;
                brush.center = center;
                brush.radius = state.brush_radius;
                if (left && io.KeyCtrl) {
                    brush.mode = 1u;
                    solver.splat(stream, brush);
                } else if (right && io.KeyCtrl) {
                    brush.mode = 2u;
                    solver.splat(stream, brush);
                } else {
                    auto strength = left ? 18.0f : 10.0f;
                    auto fx = delta.x * strength;
                    auto fy = delta.y * strength;
                    auto len = std::sqrt(fx * fx + fy * fy);
                    if (len > 2.5f) {
                        fx *= 2.5f / len;
                        fy *= 2.5f / len;
                    }
                    brush.mode = 0u;
                    brush.force = make_float2(fx, fy);
                    brush.dye = left ? state.brush_dye : 0.0f;
                    solver.splat(stream, brush);
                }
            } else {
                uint32_t material = 0u;
                if (left && !io.KeyCtrl) {
                    material = state.ca_material;
                } else if (right || io.KeyCtrl) {
                    material = 0u;
                }
                if (left && io.KeyCtrl) { material = 0u; }
                ca.brush(stream, center, material, state.brush_radius);
            }
            state.last_mouse = center;
            state.has_last_mouse = true;
        } else {
            state.has_last_mouse = false;
        }
    } else {
        state.has_last_mouse = false;
    }

    ImGui::Separator();
    int method = static_cast<int>(state.method);
    if (ImGui::Combo("Method", &method, "Navier-Stokes\0Cellular Automata\0")) {
        state.method = static_cast<uint32_t>(method);
        if (state.method == 0u) {
            solver.reset(stream);
        } else {
            ca.reset(stream);
        }
    }
    if (ImGui::Button(state.paused ? "Play" : "Pause")) { state.paused = !state.paused; }
    ImGui::SameLine();
    if (ImGui::Button("Step")) {
        state.paused = true;
        state.step_once = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset")) {
        if (state.method == 0u) {
            solver.reset(stream);
        } else {
            ca.reset(stream);
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Clear Dye")) { solver.clear_dye(stream); }

    ImGui::SliderFloat("Brush radius", &state.brush_radius, 0.015f, 0.12f, "%.3f");
    if (state.method == 0u) {
        auto &p = solver.params();
        int view = static_cast<int>(p.field_view);
        if (ImGui::Combo("View", &view, kFieldViews)) { p.field_view = static_cast<uint32_t>(view); }
        int palette = static_cast<int>(p.palette);
        if (ImGui::Combo("Palette", &palette, kPalettes)) { p.palette = static_cast<uint32_t>(palette); }
        int advection = static_cast<int>(p.advection);
        if (ImGui::Combo("Advection", &advection, kAdvection)) { p.advection = static_cast<uint32_t>(advection); }
        int iters = static_cast<int>(p.pressure_iterations);
        if (ImGui::SliderInt("Pressure iters", &iters, 10, 80)) { p.pressure_iterations = static_cast<uint32_t>(iters); }
        int substeps = static_cast<int>(p.substeps);
        if (ImGui::SliderInt("Substeps", &substeps, 1, 4)) { p.substeps = static_cast<uint32_t>(substeps); }
        ImGui::SliderFloat("Vorticity", &p.vorticity, 0.0f, 0.5f, "%.3f");
        ImGui::SliderFloat("Buoyancy", &p.buoyancy, -2.0f, 4.0f, "%.2f");
        ImGui::SliderFloat("Gravity", &p.gravity, 0.0f, 2.0f, "%.2f");
        ImGui::SliderFloat("Dye dissipation", &p.dye_dissipation, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("Drag", &p.drag, 0.0f, 0.5f, "%.2f");
        ImGui::SliderFloat("Brush dye", &state.brush_dye, 0.0f, 1.0f, "%.2f");
    } else {
        int material = static_cast<int>(state.ca_material);
        if (ImGui::Combo("Material", &material, kMaterials)) {
            state.ca_material = static_cast<uint32_t>(material);
        }
        ImGui::TextUnformatted("LMB paints the material, RMB erases.");
    }
    ImGui::Separator();
    ImGui::TextUnformatted("LMB: dye + force   RMB: force only");
    ImGui::TextUnformatted("Ctrl+LMB / Ctrl+RMB: paint / erase obstacle");
    ImGui::Text("Grid %u x %u | method %s | frame build %.2f ms | FPS %.0f",
                solver.resolution(), solver.resolution(),
                state.method == 0u ? "NS" : "CA", state.frame_ms, io.Framerate);
    ImGui::End();
}

void draw_3d_panel(uint64_t texture_id, Solver3D &solver, OrbitCamera &camera,
                   RayMarchParams &render_params, Stream &stream, Ui3DState &state) {
    ImGui::SetNextWindowPos(ImVec2(596.0f, 16.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(780.0f, 860.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("3D Volume");

    auto &io = ImGui::GetIO();
    auto avail = ImGui::GetContentRegionAvail().x;
    auto height = avail * 540.0f / 960.0f;
    ImGui::Image(texture_id, ImVec2(avail, height));
    auto hovered = ImGui::IsItemHovered();
    auto active = ImGui::IsItemActive();
    if (hovered || active) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            camera.yaw -= io.MouseDelta.x * 0.008f;
            camera.pitch = std::clamp(camera.pitch + io.MouseDelta.y * 0.006f, -1.15f, 1.15f);
        }
        if (ImGui::IsMouseDown(ImGuiMouseButton_Right) || ImGui::IsMouseDown(ImGuiMouseButton_Middle)) {
            camera.target.x -= io.MouseDelta.x * 0.002f * camera.distance;
            camera.target.y += io.MouseDelta.y * 0.002f * camera.distance;
            camera.target.x = std::clamp(camera.target.x, 0.2f, 0.8f);
            camera.target.y = std::clamp(camera.target.y, 0.2f, 0.85f);
        }
        if (hovered && io.MouseWheel != 0.0f) {
            camera.distance = std::clamp(camera.distance * (1.0f - io.MouseWheel * 0.08f), 0.9f, 6.0f);
        }
    }

    ImGui::Separator();
    if (ImGui::Button(state.paused ? "Play" : "Pause")) { state.paused = !state.paused; }
    ImGui::SameLine();
    if (ImGui::Button("Step")) {
        state.paused = true;
        state.step_once = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset")) {
        solver.reset(stream);
    }

    auto &p = solver.params();
    if (ImGui::CollapsingHeader("Physics", ImGuiTreeNodeFlags_DefaultOpen)) {
        int iters = static_cast<int>(p.pressure_iterations);
        if (ImGui::SliderInt("Pressure iters", &iters, 16, 160)) { p.pressure_iterations = static_cast<uint32_t>(iters); }
        int substeps = static_cast<int>(p.substeps);
        if (ImGui::SliderInt("Substeps", &substeps, 1, 2)) { p.substeps = static_cast<uint32_t>(substeps); }
        int advection = static_cast<int>(p.advection);
        if (ImGui::Combo("Advection", &advection, kAdvection)) { p.advection = static_cast<uint32_t>(advection); }
        ImGui::SliderFloat("Buoyancy", &p.buoyancy, -1.0f, 5.0f, "%.2f");
        ImGui::SliderFloat("Weight", &p.weight, 0.0f, 2.0f, "%.2f");
        ImGui::SliderFloat("Vorticity", &p.vorticity, 0.0f, 1.5f, "%.2f");
        ImGui::SliderFloat("Drag", &p.drag, 0.0f, 0.5f, "%.2f");
        ImGui::SliderFloat("Cooling", &p.cooling, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("Dissipation", &p.dissipation, 0.0f, 0.5f, "%.2f");
        ImGui::SliderFloat("Burn rate", &p.burn_rate, 1.0f, 10.0f, "%.2f");
        ImGui::SliderFloat("Heat", &p.heat, 0.0f, 3.0f, "%.2f");
        ImGui::SliderFloat("Ignition temp", &p.ignition, 0.1f, 1.0f, "%.2f");
        ImGui::SliderFloat("Soot", &p.soot, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("Emitter intensity", &p.emitter_intensity, 0.0f, 3.0f, "%.2f");
        ImGui::SliderFloat("Emitter inflow", &p.emitter_inflow, 0.0f, 2.0f, "%.2f");
        ImGui::SliderFloat3("Wind", &p.wind.x, -1.0f, 1.0f, "%.2f");
    }
    if (ImGui::CollapsingHeader("Render", ImGuiTreeNodeFlags_DefaultOpen)) {
        int steps = static_cast<int>(render_params.march_steps);
        if (ImGui::SliderInt("March steps", &steps, 16, 256)) { render_params.march_steps = static_cast<uint32_t>(steps); }
        int shadow_steps = static_cast<int>(render_params.shadow_steps);
        if (ImGui::SliderInt("Shadow steps", &shadow_steps, 2, 24)) { render_params.shadow_steps = static_cast<uint32_t>(shadow_steps); }
        ImGui::Checkbox("Shadows", &render_params.shadows);
        ImGui::SameLine();
        ImGui::Checkbox("Detail noise", &render_params.detail);
        ImGui::SliderFloat("Detail amp", &render_params.detail_amp, 0.0f, 1.5f, "%.2f");
        ImGui::SliderFloat("Detail scale", &render_params.detail_scale, 1.0f, 12.0f, "%.2f");
        ImGui::SliderFloat("Emission", &render_params.emission, 0.0f, 20.0f, "%.2f");
        ImGui::SliderFloat("Extinction", &render_params.extinction, 0.0f, 8.0f, "%.2f");
        ImGui::SliderFloat("Exposure", &render_params.exposure, 0.2f, 4.0f, "%.2f");
        ImGui::SliderFloat("Ambient", &render_params.ambient, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("Sun intensity", &render_params.sun_intensity, 0.0f, 5.0f, "%.2f");
        ImGui::SliderFloat3("Sun direction", &render_params.sun_dir.x, -1.0f, 1.0f, "%.2f");
    }
    ImGui::Separator();
    ImGui::TextUnformatted("LMB drag: orbit   RMB/Middle drag: pan   Wheel: zoom");
    ImGui::Text("Grid %u x %u x %u | frame build %.2f ms | FPS %.0f",
                solver.dims().x, solver.dims().y, solver.dims().z, state.frame_ms, io.Framerate);
    ImGui::End();
}

}// namespace eulerian

#else

namespace eulerian {

void draw_2d_panel(uint64_t, Solver2D &, CellularAutomaton2D &, Stream &, Ui2DState &) {}
void draw_3d_panel(uint64_t, Solver3D &, OrbitCamera &, RayMarchParams &, Stream &, Ui3DState &) {}

}// namespace eulerian

#endif
