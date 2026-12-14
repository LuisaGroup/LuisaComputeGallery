// Eulerian Grid Methods example -- command line options.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

#include <luisa/core/basic_types.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/string.h>

#include "../../common/reference_compare.h"

namespace eulerian {

enum class SceneMode : uint32_t {
    Scene2D = 0u,
    Scene3D = 1u,
    Both = 2u,
};

enum class Method2D : uint32_t {
    NavierStokes = 0u,
    CellularAutomata = 1u,
};

struct Options {
    luisa::ref::ExampleOptions base;
    SceneMode scene{SceneMode::Scene3D};
    bool scene_explicit{false};
    Method2D method{Method2D::NavierStokes};
    uint32_t res2d{256u};
    uint3 res3d{64u, 128u, 64u};
    uint32_t seed{42u};
    uint2 render_res{1024u, 1024u};
    bool shadows{true};
    bool detail{true};
    uint32_t march_steps{96u};
    uint32_t shadow_steps{8u};
    uint32_t frames{0u};
    bool frames_explicit{false};
    bool valid{true};
    std::string error;
};

[[nodiscard]] inline bool parse_u32_value(const char *text, uint32_t &out) noexcept {
    if (text == nullptr || *text == '\0') { return false; }
    char *end = nullptr;
    auto value = std::strtoul(text, &end, 10);
    if (end == text || (end != nullptr && *end != '\0')) { return false; }
    out = static_cast<uint32_t>(value);
    return true;
}

[[nodiscard]] inline bool parse_dims2_value(const char *text, uint32_t &a, uint32_t &b) noexcept {
    if (text == nullptr) { return false; }
    auto *sep = std::strchr(text, 'x');
    if (sep == nullptr) { sep = std::strchr(text, 'X'); }
    if (sep == nullptr) { return false; }
    auto left = std::string{text, static_cast<size_t>(sep - text)};
    auto right = std::string{sep + 1};
    return parse_u32_value(left.c_str(), a) && parse_u32_value(right.c_str(), b);
}

[[nodiscard]] inline bool parse_dims3_value(const char *text, uint3 &dims) noexcept {
    if (text == nullptr) { return false; }
    auto s = std::string{text};
    auto p1 = s.find_first_of("xX");
    if (p1 == std::string::npos) { return false; }
    auto p2 = s.find_first_of("xX", p1 + 1u);
    if (p2 == std::string::npos) { return false; }
    auto a = s.substr(0u, p1);
    auto b = s.substr(p1 + 1u, p2 - p1 - 1u);
    auto c = s.substr(p2 + 1u);
    return parse_u32_value(a.c_str(), dims.x) &&
           parse_u32_value(b.c_str(), dims.y) &&
           parse_u32_value(c.c_str(), dims.z);
}

[[nodiscard]] inline Options parse_options(int argc, char *argv[]) {
    Options opt;
    opt.base = luisa::ref::ExampleOptions::parse(argc, argv);
    if (!opt.base.valid()) {
        opt.valid = false;
        opt.error = opt.base.error_message;
        return opt;
    }
    opt.frames = opt.base.iterations;

    auto fail = [&opt](std::string message) {
        opt.valid = false;
        opt.error = std::move(message);
    };
    auto missing = [&](const char *flag) {
        fail(std::string{"Missing or invalid value for "} + flag + ".");
    };

    for (int i = 2; i < argc; ++i) {
        if (argv[i] == nullptr) { break; }
        luisa::string_view arg{argv[i]};
        // Base options parsed by ExampleOptions (consume their values so they
        // are not mistaken for our flags).
        if (arg == "--output-dir" || arg == "--capture" || arg == "--screenshot" ||
            arg == "--compare" || arg == "-c" || arg == "--spp" ||
            arg == "--iterations" || arg == "--frames" ||
            arg == "--max-spp-per-dispatch") {
            if (arg == "--iterations" || arg == "--frames") { opt.frames_explicit = true; }
            if (i + 1 < argc) { ++i; }
            continue;
        }
        if (arg == "--out_ref") {
            i += 2;
            continue;
        }
        if (arg == "--offline" || arg == "--headless") { continue; }

        // Example specific options.
        if (arg == "--scene") {
            if (i + 1 >= argc || argv[i + 1] == nullptr) { missing("--scene"); return opt; }
            luisa::string_view value{argv[++i]};
            if (value == "2d") {
                opt.scene = SceneMode::Scene2D;
            } else if (value == "3d") {
                opt.scene = SceneMode::Scene3D;
            } else if (value == "both") {
                opt.scene = SceneMode::Both;
            } else {
                fail("Invalid --scene value; expected 2d, 3d or both.");
                return opt;
            }
            opt.scene_explicit = true;
        } else if (arg == "--method") {
            if (i + 1 >= argc || argv[i + 1] == nullptr) { missing("--method"); return opt; }
            luisa::string_view value{argv[++i]};
            if (value == "ns") {
                opt.method = Method2D::NavierStokes;
            } else if (value == "ca") {
                opt.method = Method2D::CellularAutomata;
            } else {
                fail("Invalid --method value; expected ns or ca.");
                return opt;
            }
        } else if (arg == "--res2d") {
            if (i + 1 >= argc || argv[i + 1] == nullptr) { missing("--res2d"); return opt; }
            uint32_t n = 0u;
            if (!parse_u32_value(argv[++i], n)) { missing("--res2d"); return opt; }
            opt.res2d = n;
        } else if (arg == "--res3d") {
            if (i + 1 >= argc || argv[i + 1] == nullptr) { missing("--res3d"); return opt; }
            uint3 dims{};
            if (!parse_dims3_value(argv[++i], dims)) { missing("--res3d"); return opt; }
            opt.res3d = dims;
        } else if (arg == "--seed") {
            if (i + 1 >= argc || argv[i + 1] == nullptr) { missing("--seed"); return opt; }
            uint32_t value = 0u;
            if (!parse_u32_value(argv[++i], value)) { missing("--seed"); return opt; }
            opt.seed = value;
        } else if (arg == "--res") {
            if (i + 1 >= argc || argv[i + 1] == nullptr) { missing("--res"); return opt; }
            uint32_t w = 0u, h = 0u;
            if (!parse_dims2_value(argv[++i], w, h)) { missing("--res"); return opt; }
            opt.render_res = make_uint2(w, h);
        } else if (arg == "--steps") {
            if (i + 1 >= argc || argv[i + 1] == nullptr) { missing("--steps"); return opt; }
            uint32_t value = 0u;
            if (!parse_u32_value(argv[++i], value)) { missing("--steps"); return opt; }
            opt.march_steps = value;
        } else if (arg == "--shadow-steps") {
            if (i + 1 >= argc || argv[i + 1] == nullptr) { missing("--shadow-steps"); return opt; }
            uint32_t value = 0u;
            if (!parse_u32_value(argv[++i], value)) { missing("--shadow-steps"); return opt; }
            opt.shadow_steps = value;
        } else if (arg == "--no-shadows") {
            opt.shadows = false;
        } else if (arg == "--no-detail") {
            opt.detail = false;
        } else {
            LUISA_WARNING("Ignoring unknown argument: {}", arg);
        }
    }

    opt.res2d = std::clamp(opt.res2d, 64u, 512u);
    opt.res3d.x = std::clamp(opt.res3d.x, 16u, 256u);
    opt.res3d.y = std::clamp(opt.res3d.y, 16u, 256u);
    opt.res3d.z = std::clamp(opt.res3d.z, 16u, 256u);
    constexpr uint64_t max_cells = 4u * 1024u * 1024u;
    auto cells = static_cast<uint64_t>(opt.res3d.x) * opt.res3d.y * opt.res3d.z;
    if (cells > max_cells) {
        fail("3D grid resolution exceeds 4M cells.");
        return opt;
    }
    opt.render_res.x = std::clamp(opt.render_res.x, 64u, 2048u);
    opt.render_res.y = std::clamp(opt.render_res.y, 64u, 2048u);
    opt.march_steps = std::clamp(opt.march_steps, 8u, 256u);
    opt.shadow_steps = std::clamp(opt.shadow_steps, 1u, 32u);
    if (!opt.scene_explicit) {
        opt.scene = opt.base.offline ? SceneMode::Scene3D : SceneMode::Both;
    }
    return opt;
}

}// namespace eulerian
