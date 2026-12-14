// Eulerian Grid Methods example -- 2D cellular automata material mode.
//
// Deterministic gather-based update: every cell computes its next state purely
// from the current material/life buffers, so two dispatches per step (in fact
// one, with double buffering) are race-free without atomics and the run is
// bit-reproducible across launches on the same backend.
#include "ca2d.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include <luisa/core/logging.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/sugar.h>

#include "common_dsl.h"
#include "validation.h"

namespace eulerian {

using namespace luisa;
using namespace luisa::compute;

namespace {

constexpr uint32_t kBlockCA = 16u;
constexpr uint32_t kInvalid = 0xffffffffu;

[[nodiscard]] auto make_ca_step_kernel() noexcept {
    auto hash = make_hash01();
    return Kernel2D{[hash](BufferUInt mat_in, BufferFloat life_in, BufferUInt mat_out,
                           BufferFloat life_out, UInt step, UInt seed) noexcept {
        set_block_size(kBlockCA, kBlockCA, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            UInt H = size.y;
            Int nx = cast<int>(W);
            Int ny = cast<int>(H);
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            auto cell_index = [&](Int x, Int y) noexcept {
                return cast<uint>(y) * W + cast<uint>(x);
            };
            auto mat_at = [&](Int x, Int y) noexcept {
                Int cx = clamp(x, 0, nx - 1);
                Int cy = clamp(y, 0, ny - 1);
                return mat_in.read(cast<uint>(cy) * W + cast<uint>(cx));
            };
            auto rnd_at = [&](Int x, Int y) noexcept {
                UInt ux = cast<uint>(clamp(x, 0, nx - 1));
                UInt uy = cast<uint>(clamp(y, 0, ny - 1));
                return hash(ux + step * 4099u + seed * 131u, uy + step * 7919u + seed * 17u);
            };
            // Deterministic preferred target of a movable source cell.
            auto preferred_target = [&](Int x, Int y) noexcept {
                UInt target = def(kInvalid);
                UInt m = mat_at(x, y);
                $if (m == 2u) {// SAND
                    $if (mat_at(x, y - 1) == 0u) {
                        target = cell_index(x, y - 1);
                    } $else {
                        Float r = rnd_at(x, y);
                        $if (r < 0.5f) {
                            $if (mat_at(x - 1, y - 1) == 0u & x > 0) {
                                target = cell_index(x - 1, y - 1);
                            } $elif (mat_at(x + 1, y - 1) == 0u & x + 1 < nx) {
                                target = cell_index(x + 1, y - 1);
                            };
                        } $else {
                            $if (mat_at(x + 1, y - 1) == 0u & x + 1 < nx) {
                                target = cell_index(x + 1, y - 1);
                            } $elif (mat_at(x - 1, y - 1) == 0u & x > 0) {
                                target = cell_index(x - 1, y - 1);
                            };
                        };
                    };
                } $elif (m == 3u) {// WATER
                    $if (mat_at(x, y - 1) == 0u) {
                        target = cell_index(x, y - 1);
                    } $else {
                        Bool moved = def(false);
                        Float r = rnd_at(x, y);
                        $if (r < 0.5f) {
                            $if (mat_at(x - 1, y - 1) == 0u & x > 0) {
                                target = cell_index(x - 1, y - 1);
                                moved = true;
                            } $elif (mat_at(x + 1, y - 1) == 0u & x + 1 < nx) {
                                target = cell_index(x + 1, y - 1);
                                moved = true;
                            };
                        } $else {
                            $if (mat_at(x + 1, y - 1) == 0u & x + 1 < nx) {
                                target = cell_index(x + 1, y - 1);
                                moved = true;
                            } $elif (mat_at(x - 1, y - 1) == 0u & x > 0) {
                                target = cell_index(x - 1, y - 1);
                                moved = true;
                            };
                        };
                        $if (!moved) {
                            Float rh = rnd_at(x, y + 31);
                            $if (rh < 0.5f) {
                                $if (mat_at(x - 1, y) == 0u & x > 0) {
                                    target = cell_index(x - 1, y);
                                } $elif (mat_at(x + 1, y) == 0u & x + 1 < nx) {
                                    target = cell_index(x + 1, y);
                                };
                            } $else {
                                $if (mat_at(x + 1, y) == 0u & x + 1 < nx) {
                                    target = cell_index(x + 1, y);
                                } $elif (mat_at(x - 1, y) == 0u & x > 0) {
                                    target = cell_index(x - 1, y);
                                };
                            };
                        };
                    };
                } $elif (m == 6u | m == 7u) {// SMOKE / STEAM rise
                    $if (mat_at(x, y + 1) == 0u) {
                        target = cell_index(x, y + 1);
                    } $else {
                        Bool moved = def(false);
                        Float r = rnd_at(x, y + 13);
                        $if (r < 0.5f) {
                            $if (mat_at(x - 1, y + 1) == 0u & x > 0) {
                                target = cell_index(x - 1, y + 1);
                                moved = true;
                            } $elif (mat_at(x + 1, y + 1) == 0u & x + 1 < nx) {
                                target = cell_index(x + 1, y + 1);
                                moved = true;
                            };
                        } $else {
                            $if (mat_at(x + 1, y + 1) == 0u & x + 1 < nx) {
                                target = cell_index(x + 1, y + 1);
                                moved = true;
                            } $elif (mat_at(x - 1, y + 1) == 0u & x > 0) {
                                target = cell_index(x - 1, y + 1);
                                moved = true;
                            };
                        };
                        $if (!moved) {
                            Float rh = rnd_at(x, y + 47);
                            $if (rh < 0.5f) {
                                $if (mat_at(x - 1, y) == 0u & x > 0) {
                                    target = cell_index(x - 1, y);
                                } $elif (mat_at(x + 1, y) == 0u & x + 1 < nx) {
                                    target = cell_index(x + 1, y);
                                };
                            } $else {
                                $if (mat_at(x + 1, y) == 0u & x + 1 < nx) {
                                    target = cell_index(x + 1, y);
                                } $elif (mat_at(x - 1, y) == 0u & x > 0) {
                                    target = cell_index(x - 1, y);
                                };
                            };
                        };
                    };
                };
                return target;
            };
            // Deterministic source accepted by the empty cell (x, y).
            auto accepted_source = [&](Int x, Int y) noexcept {
                UInt me = cell_index(x, y);
                UInt src = def(kInvalid);
                auto try_candidate = [&](Int sx, Int sy) noexcept {
                    $if (src == kInvalid) {
                        $if (preferred_target(sx, sy) == me) {
                            src = cell_index(sx, sy);
                        };
                    };
                };
                try_candidate(x, y - 1);
                try_candidate(x - 1, y - 1);
                try_candidate(x + 1, y - 1);
                try_candidate(x - 1, y);
                try_candidate(x + 1, y);
                try_candidate(x, y + 1);
                try_candidate(x - 1, y + 1);
                try_candidate(x + 1, y + 1);
                return src;
            };

            UInt idx = cell_index(ix, iy);
            UInt m = mat_in.read(idx);
            Float l = life_in.read(idx);
            UInt out_m = def(m);
            Float out_l = def(l);
            $if (m == 5u) {// FIRE
                Float nl = l - 1.0f;
                Bool wet = (mat_at(ix - 1, iy) == 3u) | (mat_at(ix + 1, iy) == 3u) |
                           (mat_at(ix, iy - 1) == 3u) | (mat_at(ix, iy + 1) == 3u);
                $if (wet) { nl = nl - 4.0f; };
                $if (nl <= 0.0f) {
                    $if (rnd_at(ix, iy) < 0.6f) {
                        out_m = 6u;
                        out_l = 30.0f;
                    } $else {
                        out_m = 0u;
                        out_l = 0.0f;
                    };
                } $else {
                    out_l = nl;
                };
            } $elif (m == 4u) {// PLANT
                Bool near_fire = (mat_at(ix - 1, iy) == 5u) | (mat_at(ix + 1, iy) == 5u) |
                                 (mat_at(ix, iy - 1) == 5u) | (mat_at(ix, iy + 1) == 5u);
                $if (near_fire) {
                    $if (rnd_at(ix, iy) < 0.15f) {
                        out_m = 5u;
                        out_l = 24.0f;
                    };
                };
            } $elif (m == 3u) {// WATER
                Bool near_fire = (mat_at(ix - 1, iy) == 5u) | (mat_at(ix + 1, iy) == 5u) |
                                 (mat_at(ix, iy - 1) == 5u) | (mat_at(ix, iy + 1) == 5u);
                $if (near_fire & (rnd_at(ix, iy) < 0.04f)) {
                    out_m = 7u;
                    out_l = 60.0f;
                } $else {
                    UInt t = preferred_target(ix, iy);
                    $if (t != kInvalid) {
                        Int tx = cast<int>(t % W);
                        Int ty = cast<int>(t / W);
                        $if (accepted_source(tx, ty) == idx) {
                            out_m = 0u;
                            out_l = 0.0f;
                        };
                    };
                };
            } $elif (m == 2u) {// SAND
                UInt t = preferred_target(ix, iy);
                $if (t != kInvalid) {
                    Int tx = cast<int>(t % W);
                    Int ty = cast<int>(t / W);
                    $if (accepted_source(tx, ty) == idx) {
                        out_m = 0u;
                        out_l = 0.0f;
                    };
                };
            } $elif (m == 6u | m == 7u) {// SMOKE / STEAM
                Float nl = l - 1.0f;
                $if (nl <= 0.0f) {
                    out_m = 0u;
                    out_l = 0.0f;
                } $else {
                    out_l = nl;
                    UInt t = preferred_target(ix, iy);
                    $if (t != kInvalid) {
                        Int tx = cast<int>(t % W);
                        Int ty = cast<int>(t / W);
                        $if (accepted_source(tx, ty) == idx) {
                            out_m = 0u;
                            out_l = 0.0f;
                        };
                    };
                };
            } $elif (m == 0u) {// EMPTY
                UInt src = accepted_source(ix, iy);
                $if (src != kInvalid) {
                    out_m = mat_in.read(src);
                    out_l = life_in.read(src);
                };
            };
            mat_out.write(idx, out_m);
            life_out.write(idx, out_l);
        };
    }};
}

[[nodiscard]] auto make_ca_brush_kernel() noexcept {
    return Kernel2D{[](BufferUInt mat, BufferFloat life, Float2 center, Float radius,
                       UInt material, Float life_value) noexcept {
        set_block_size(kBlockCA, kBlockCA, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = size.x;
            UInt H = size.y;
            Int nx = cast<int>(W);
            Int ny = cast<int>(H);
            Int ix = cast<int>(uv.x);
            Int iy = cast<int>(uv.y);
            // Keep the outer wall ring intact when painting.
            $if (ix >= 2 & ix < nx - 2 & iy >= 2 & iy < ny - 2) {
                Float px = (cast<float>(ix) + 0.5f) / cast<float>(nx);
                Float py = (cast<float>(iy) + 0.5f) / cast<float>(ny);
                Float dx = px - center.x;
                Float dy = py - center.y;
                $if (dx * dx + dy * dy <= radius * radius) {
                    UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
                    mat.write(idx, material);
                    life.write(idx, life_value);
                };
            };
        };
    }};
}

[[nodiscard]] auto make_ca_display_kernel() noexcept {
    auto material_color = make_material_color();
    return Kernel2D{[material_color](BufferUInt mat, BufferFloat life, ImageFloat out,
                                     UInt grid_n) noexcept {
        set_block_size(kBlockCA, kBlockCA, 1u);
        UInt2 uv = dispatch_id().xy();
        UInt2 size = dispatch_size().xy();
        $if (uv.x < size.x & uv.y < size.y) {
            UInt W = grid_n;
            Int nx = cast<int>(grid_n);
            Int ny = cast<int>(grid_n);
            Float ux = (cast<float>(uv.x) + 0.5f) / cast<float>(size.x);
            Float uy = 1.0f - (cast<float>(uv.y) + 0.5f) / cast<float>(size.y);
            Int ix = clamp(cast<int>(floor(ux * cast<float>(nx))), 0, nx - 1);
            Int iy = clamp(cast<int>(floor(uy * cast<float>(ny))), 0, ny - 1);
            UInt idx = cast<uint>(iy) * W + cast<uint>(ix);
            Float3 col = material_color(mat.read(idx), life.read(idx));
            out.write(uv, make_float4(col, 1.0f));
        };
    }};
}

}// namespace

struct CellularAutomaton2D::Impl {
    Device &device;
    uint32_t res;
    uint32_t seed;
    CA2DParams params;
    uint32_t step_index{0u};

    Buffer<uint> mat;
    Buffer<uint> mat_next;
    Buffer<float> life;
    Buffer<float> life_next;

    using StepShader = Shader2D<Buffer<uint>, Buffer<float>, Buffer<uint>, Buffer<float>, uint, uint>;
    using BrushShader = Shader2D<Buffer<uint>, Buffer<float>, float2, float, uint, float>;
    using DisplayShader = Shader2D<Buffer<uint>, Buffer<float>, Image<float>, uint>;

    StepShader step_shader;
    BrushShader brush_shader;
    DisplayShader display_shader;

    Impl(Device &d, uint32_t resolution, uint32_t seed_) noexcept
        : device{d},
          res{resolution},
          seed{seed_},
          mat{d.create_buffer<uint>(static_cast<size_t>(resolution) * resolution)},
          mat_next{d.create_buffer<uint>(static_cast<size_t>(resolution) * resolution)},
          life{d.create_buffer<float>(static_cast<size_t>(resolution) * resolution)},
          life_next{d.create_buffer<float>(static_cast<size_t>(resolution) * resolution)},
          step_shader{d.compile(make_ca_step_kernel())},
          brush_shader{d.compile(make_ca_brush_kernel())},
          display_shader{d.compile(make_ca_display_kernel())} {}

    [[nodiscard]] size_t cell_count() const noexcept {
        return static_cast<size_t>(res) * res;
    }
};

CellularAutomaton2D::CellularAutomaton2D(Device &device, uint32_t resolution, uint32_t seed)
    : _impl{luisa::make_unique<Impl>(device, resolution, seed)} {}

CellularAutomaton2D::~CellularAutomaton2D() = default;
CellularAutomaton2D::CellularAutomaton2D(CellularAutomaton2D &&) noexcept = default;
CellularAutomaton2D &CellularAutomaton2D::operator=(CellularAutomaton2D &&) noexcept = default;

uint32_t CellularAutomaton2D::resolution() const noexcept { return _impl->res; }
CA2DParams &CellularAutomaton2D::params() noexcept { return _impl->params; }
const CA2DParams &CellularAutomaton2D::params() const noexcept { return _impl->params; }
uint32_t CellularAutomaton2D::step_index() const noexcept { return _impl->step_index; }

void CellularAutomaton2D::reset(Stream &stream) {
    auto &I = *_impl;
    const auto W = static_cast<int>(I.res);
    const auto H = static_cast<int>(I.res);
    const auto total = I.cell_count();
    luisa::vector<uint> hmat(total, 0u);
    luisa::vector<float> hlife(total, 0.0f);
    auto at = [W](int x, int y) noexcept { return static_cast<size_t>(y) * W + static_cast<size_t>(x); };

    // Outer wall ring.
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (x < 2 || x >= W - 2 || y < 2 || y >= H - 2) {
                hmat[at(x, y)] = static_cast<uint>(Material::Wall);
            }
        }
    }
    // Ground.
    for (int y = 2; y < 6; ++y) {
        for (int x = 2; x < W - 2; ++x) { hmat[at(x, y)] = static_cast<uint>(Material::Wall); }
    }
    // Sand pile on the left (triangular).
    for (int x = 28; x <= 96; ++x) {
        int height = static_cast<int>(34.0f - std::abs(static_cast<float>(x - 62)) * 0.78f);
        for (int y = 6; y < 6 + height; ++y) {
            hmat[at(x, y)] = static_cast<uint>(Material::Sand);
        }
    }
    // Water pool in the middle.
    for (int y = 6; y < 38; ++y) {
        for (int x = 114; x < 168; ++x) {
            hmat[at(x, y)] = static_cast<uint>(Material::Water);
        }
    }
    // Plant stalks on the right (deterministic heights).
    const int stalks[] = {184, 190, 196, 202, 208, 214, 220};
    for (int s = 0; s < 7; ++s) {
        int x = stalks[s];
        int height = 18 + ((s * 7 + static_cast<int>(I.seed)) % 11);
        for (int y = 6; y < 6 + height; ++y) {
            hmat[at(x, y)] = static_cast<uint>(Material::Plant);
            hmat[at(x + 1, y)] = static_cast<uint>(Material::Plant);
        }
    }
    I.step_index = 0u;
    stream << I.mat.copy_from(luisa::span{hmat})
           << I.life.copy_from(luisa::span{hlife})
           << I.mat_next.copy_from(luisa::span{hmat})
           << I.life_next.copy_from(luisa::span{hlife});
}

void CellularAutomaton2D::step(Stream &stream) {
    auto &I = *_impl;
    stream << I.step_shader(I.mat, I.life, I.mat_next, I.life_next,
                            I.step_index, I.seed)
                  .dispatch(I.res, I.res);
    std::swap(I.mat, I.mat_next);
    std::swap(I.life, I.life_next);
    ++I.step_index;
}

void CellularAutomaton2D::brush(Stream &stream, float2 center, uint32_t material, float radius) {
    auto &I = *_impl;
    float life_value = 0.0f;
    if (material == static_cast<uint32_t>(Material::Fire)) { life_value = 24.0f; }
    if (material == static_cast<uint32_t>(Material::Smoke)) { life_value = 40.0f; }
    if (material == static_cast<uint32_t>(Material::Steam)) { life_value = 60.0f; }
    stream << I.brush_shader(I.mat, I.life, center, radius, material, life_value)
                  .dispatch(I.res, I.res);
}

void CellularAutomaton2D::render(Stream &stream, Image<float> &output) {
    auto &I = *_impl;
    stream << I.display_shader(I.mat, I.life, output, I.res).dispatch(output.size());
}

CA2DCounts CellularAutomaton2D::counts(Stream &stream) {
    auto &I = *_impl;
    luisa::vector<uint> hmat(I.cell_count());
    stream << I.mat.copy_to(luisa::span{hmat}) << synchronize();
    CA2DCounts c;
    for (auto m : hmat) {
        switch (m) {
            case 0u: ++c.empty; break;
            case 1u: ++c.wall; break;
            case 2u: ++c.sand; break;
            case 3u: ++c.water; break;
            case 4u: ++c.plant; break;
            case 5u: ++c.fire; break;
            case 6u: ++c.smoke; break;
            case 7u: ++c.steam; break;
            default: break;
        }
    }
    return c;
}

uint64_t CellularAutomaton2D::state_hash(Stream &stream) {
    auto &I = *_impl;
    luisa::vector<uint> hmat(I.cell_count());
    luisa::vector<float> hlife(I.cell_count());
    stream << I.mat.copy_to(luisa::span{hmat})
           << I.life.copy_to(luisa::span{hlife}) << synchronize();
    auto h = validation::hash_vector(hmat);
    h ^= validation::hash_vector(hlife) + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
    return h;
}

CA2DValidation CellularAutomaton2D::validate(Stream &stream, const CA2DCounts &mid_counts) {
    CA2DValidation result;
    auto final_counts = counts(stream);
    result.mid_counts = mid_counts;
    result.final_counts = final_counts;
    // Conservation candidates: wall/sand must match exactly; water may become
    // steam around fire and plants may burn, so those only have to not grow.
    result.conserved = mid_counts.wall == final_counts.wall &&
                       mid_counts.sand == final_counts.sand &&
                       final_counts.water <= mid_counts.water &&
                       final_counts.plant <= mid_counts.plant;
    result.fire_burned_out = final_counts.fire == 0u;
    result.state_hash = state_hash(stream);
    result.ok = result.conserved && result.fire_burned_out;
    LUISA_INFO("CA validation: {} (conserved={}, fire_burned_out={}, counts sand={} water={} plant={} fire={} smoke={} steam={})",
               result.ok ? "PASSED" : "FAILED", result.conserved, result.fire_burned_out,
               final_counts.sand, final_counts.water, final_counts.plant,
               final_counts.fire, final_counts.smoke, final_counts.steam);
    return result;
}

}// namespace eulerian
