#include "train/kernels/kernels_gemm_bwd.h"

#include "train/kernels/common.h"

#include <array>

namespace luisa::qwen::train::kernels {

using namespace luisa::compute;
namespace {

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kTile = 16u;

[[nodiscard]] Var<float> weight_at(const BufferFloat &w, Var<uint> index) noexcept {
    return w.read(index);
}
[[nodiscard]] Var<float> weight_at(const BufferUInt &w, Var<uint> index) noexcept {
    return detail::bf16_at(w, index);
}

template<typename WeightBuffer>
void fwd_body(const BufferFloat &x, const WeightBuffer &w, const BufferFloat &residual,
              const BufferFloat &y, Var<uint> m, Var<uint> n, Var<uint> k,
              Var<uint> column_blocks, bool has_residual,
              Shared<float> &a, Shared<float> &b) noexcept {
    const auto block = detail::linear_id() / kThreads;
    const auto col0 = (block % column_blocks) * kTile;
    const auto row0 = (block / column_blocks) * kTile;
    const auto tid = thread_x();
    const auto tx = tid % kTile;
    const auto ty = tid / kTile;
    const auto row = row0 + ty;
    const auto col = col0 + tx;
    $if (row0 < m & col0 < n & k > 0u) {
        Var<float> acc = def(0.0f);
        $for (k0, 0u, k, kTile) {
            a[ty * kTile + tx] = 0.0f;
            b[ty * kTile + tx] = 0.0f;
            const auto kk = k0 + tx;
            const auto wn = col0 + ty;
            $if (row < m & kk < k) { a[ty * kTile + tx] = x.read(row * k + kk); };
            $if (wn < n & kk < k) { b[ty * kTile + tx] = weight_at(w, wn * k + kk); };
            sync_block();
            for (uint32_t j = 0u; j < kTile; ++j) {
                acc += a.read(ty * kTile + j) * b.read(tx * kTile + j);
            }
            sync_block();
        };
        $if (row < m & col < n) {
            const auto index = row * n + col;
            if (has_residual) { acc += residual.read(index); }
            y.write(index, acc);
        };
    };
}

template<typename WeightBuffer>
void dgrad_body(const BufferFloat &dy, const WeightBuffer &w, const BufferFloat &dx,
                Var<uint> m, Var<uint> n, Var<uint> k, Var<uint> column_blocks,
                Var<uint> accumulate, Shared<float> &a, Shared<float> &b) noexcept {
    const auto block = detail::linear_id() / kThreads;
    const auto col0 = (block % column_blocks) * kTile;
    const auto row0 = (block / column_blocks) * kTile;
    const auto tid = thread_x();
    const auto tx = tid % kTile;
    const auto ty = tid / kTile;
    const auto row = row0 + ty;
    const auto col = col0 + tx;
    $if (row0 < m & col0 < k & n > 0u) {
        Var<float> acc = def(0.0f);
        $if (accumulate != 0u & row < m & col < k) { acc = dx.read(row * k + col); };
        $for (n0, 0u, n, kTile) {
            a[ty * kTile + tx] = 0.0f;
            b[ty * kTile + tx] = 0.0f;
            const auto dn = n0 + tx;
            const auto wn = n0 + ty;
            $if (row < m & dn < n) { a[ty * kTile + tx] = dy.read(row * n + dn); };
            $if (wn < n & col < k) { b[ty * kTile + tx] = weight_at(w, wn * k + col); };
            sync_block();
            for (uint32_t j = 0u; j < kTile; ++j) {
                acc += a.read(ty * kTile + j) * b.read(j * kTile + tx);
            }
            sync_block();
        };
        $if (row < m & col < k) { dx.write(row * k + col, acc); };
    };
}

void wgrad_tile(const BufferFloat &dy, const BufferFloat &x, Shared<float> &a,
                Shared<float> &b, Var<float> &acc, Var<uint> row0, Var<uint> col0,
                Var<uint> m_begin, Var<uint> m_end, Var<uint> m_span,
                Var<uint> n, Var<uint> k, Var<uint> tx, Var<uint> ty) noexcept {
    $for (moff, 0u, m_span, kTile) {
        const auto mt = m_begin + moff;
        a[ty * kTile + tx] = 0.0f;
        b[ty * kTile + tx] = 0.0f;
        const auto am = mt + tx;
        const auto bm = mt + ty;
        const auto nn = row0 + ty;
        const auto kk = col0 + tx;
        $if (am < m_end & nn < n) { a[ty * kTile + tx] = dy.read(am * n + nn); };
        $if (bm < m_end & kk < k) { b[ty * kTile + tx] = x.read(bm * k + kk); };
        sync_block();
        for (uint32_t j = 0u; j < kTile; ++j) {
            acc += a.read(ty * kTile + j) * b.read(j * kTile + tx);
        }
        sync_block();
    };
}

// P2: one CTA computes 64x64 outputs. The shared tiles are K-major so the
// compile-time register fragments read without dynamically indexed local arrays.
// This is the same schedule proven by the P1 LM-head kernels, with dense GEMM
// strides and an optional accumulating epilogue.
constexpr uint32_t kTiledM = 64u;
constexpr uint32_t kTiledN = 64u;
constexpr uint32_t kTiledK = 16u;
constexpr uint32_t kTiledR = 4u;
constexpr uint32_t kTiledStageSteps = kTiledM * kTiledK / kThreads;

template<typename WeightBuffer>
void tiled_fwd_body(const BufferFloat &x, const WeightBuffer &w,
                    const BufferFloat &residual, const BufferFloat &y,
                    Var<uint> out_m, Var<uint> out_n, Var<uint> inner_k,
                    Var<uint> column_blocks, bool has_residual,
                    Shared<float> &sa, Shared<float> &sb) noexcept {
    const auto block = detail::linear_id() / kThreads;
    const auto col0 = (block % column_blocks) * kTiledN;
    const auto row0 = (block / column_blocks) * kTiledM;
    const auto tid = thread_x();
    const auto tx = tid & 15u;
    const auto ty = tid >> 4u;
    $if (row0 < out_m & col0 < out_n & inner_k > 0u) {
        std::array<Var<float>, 16> acc{};
        for (auto &v : acc) { v = 0.0f; }
        $for (k0, 0u, inner_k, kTiledK) {
            for (uint32_t i = 0u; i < kTiledStageSteps; ++i) {
                const auto index = tid + i * kThreads;
                const auto tile_row = index / kTiledK;
                const auto tile_k = index % kTiledK;
                const auto kk = k0 + tile_k;
                const auto row = row0 + tile_row;
                const auto col = col0 + tile_row;
                Var<float> a = def(0.0f);
                Var<float> b = def(0.0f);
                $if (row < out_m & kk < inner_k) { a = x.read(row * inner_k + kk); };
                $if (col < out_n & kk < inner_k) { b = weight_at(w, col * inner_k + kk); };
                sa[tile_k * kTiledM + tile_row] = a;
                sb[tile_k * kTiledN + tile_row] = b;
            }
            sync_block();
            for (uint32_t kk = 0u; kk < kTiledK; ++kk) {
                std::array<Var<float>, kTiledR> a{};
                std::array<Var<float>, kTiledR> b{};
                for (uint32_t r = 0u; r < kTiledR; ++r) {
                    a[r] = sa.read(kk * kTiledM + ty * kTiledR + r);
                    b[r] = sb.read(kk * kTiledN + tx * kTiledR + r);
                }
                for (uint32_t r = 0u; r < kTiledR; ++r) {
                    for (uint32_t c = 0u; c < kTiledR; ++c) {
                        acc[r * kTiledR + c] += a[r] * b[c];
                    }
                }
            }
            sync_block();
        };
        for (uint32_t r = 0u; r < kTiledR; ++r) {
            const auto row = row0 + ty * kTiledR + r;
            for (uint32_t c = 0u; c < kTiledR; ++c) {
                const auto col = col0 + tx * kTiledR + c;
                $if (row < out_m & col < out_n) {
                    const auto index = row * out_n + col;
                    Var<float> value = acc[r * kTiledR + c];
                    if (has_residual) { value += residual.read(index); }
                    y.write(index, value);
                };
            }
        }
    };
}

template<typename WeightBuffer>
void tiled_dgrad_body(const BufferFloat &dy, const WeightBuffer &w,
                      const BufferFloat &dx, Var<uint> out_m, Var<uint> inner_n,
                      Var<uint> out_k, Var<uint> column_blocks, Var<uint> accumulate,
                      Shared<float> &sa, Shared<float> &sb) noexcept {
    const auto block = detail::linear_id() / kThreads;
    const auto col0 = (block % column_blocks) * kTiledN;
    const auto row0 = (block / column_blocks) * kTiledM;
    const auto tid = thread_x();
    const auto tx = tid & 15u;
    const auto ty = tid >> 4u;
    $if (row0 < out_m & col0 < out_k & inner_n > 0u) {
        std::array<Var<float>, 16> acc{};
        for (uint32_t r = 0u; r < kTiledR; ++r) {
            const auto row = row0 + ty * kTiledR + r;
            for (uint32_t c = 0u; c < kTiledR; ++c) {
                const auto col = col0 + tx * kTiledR + c;
                const auto i = r * kTiledR + c;
                acc[i] = 0.0f;
                $if (accumulate != 0u & row < out_m & col < out_k) {
                    acc[i] = dx.read(row * out_k + col);
                };
            }
        }
        $for (n0, 0u, inner_n, kTiledK) {
            for (uint32_t i = 0u; i < kTiledStageSteps; ++i) {
                const auto index = tid + i * kThreads;
                const auto tile_row = index / kTiledK;
                const auto tile_n = index % kTiledK;
                const auto nn = n0 + tile_n;
                const auto row = row0 + tile_row;
                const auto col = col0 + tile_row;
                Var<float> a = def(0.0f);
                Var<float> b = def(0.0f);
                $if (row < out_m & nn < inner_n) { a = dy.read(row * inner_n + nn); };
                $if (nn < inner_n & col < out_k) { b = weight_at(w, nn * out_k + col); };
                sa[tile_n * kTiledM + tile_row] = a;
                sb[tile_n * kTiledN + tile_row] = b;
            }
            sync_block();
            for (uint32_t nn = 0u; nn < kTiledK; ++nn) {
                std::array<Var<float>, kTiledR> a{};
                std::array<Var<float>, kTiledR> b{};
                for (uint32_t r = 0u; r < kTiledR; ++r) {
                    a[r] = sa.read(nn * kTiledM + ty * kTiledR + r);
                    b[r] = sb.read(nn * kTiledN + tx * kTiledR + r);
                }
                for (uint32_t r = 0u; r < kTiledR; ++r) {
                    for (uint32_t c = 0u; c < kTiledR; ++c) {
                        acc[r * kTiledR + c] += a[r] * b[c];
                    }
                }
            }
            sync_block();
        };
        for (uint32_t r = 0u; r < kTiledR; ++r) {
            const auto row = row0 + ty * kTiledR + r;
            for (uint32_t c = 0u; c < kTiledR; ++c) {
                const auto col = col0 + tx * kTiledR + c;
                $if (row < out_m & col < out_k) {
                    dx.write(row * out_k + col, acc[r * kTiledR + c]);
                };
            }
        }
    };
}

void tiled_wgrad_body(const BufferFloat &dy, const BufferFloat &x,
                      const BufferFloat &dw, Var<uint> inner_m, Var<uint> out_n,
                      Var<uint> out_k, Var<uint> column_blocks, Var<uint> accumulate,
                      Shared<float> &sa, Shared<float> &sb) noexcept {
    const auto block = detail::linear_id() / kThreads;
    const auto col0 = (block % column_blocks) * kTiledN;
    const auto row0 = (block / column_blocks) * kTiledM;
    const auto tid = thread_x();
    const auto tx = tid & 15u;
    const auto ty = tid >> 4u;
    $if (row0 < out_n & col0 < out_k & inner_m > 0u) {
        std::array<Var<float>, 16> acc{};
        for (uint32_t r = 0u; r < kTiledR; ++r) {
            const auto row = row0 + ty * kTiledR + r;
            for (uint32_t c = 0u; c < kTiledR; ++c) {
                const auto col = col0 + tx * kTiledR + c;
                const auto i = r * kTiledR + c;
                acc[i] = 0.0f;
                $if (accumulate != 0u & row < out_n & col < out_k) {
                    acc[i] = dw.read(row * out_k + col);
                };
            }
        }
        $for (m0, 0u, inner_m, kTiledK) {
            for (uint32_t i = 0u; i < kTiledStageSteps; ++i) {
                const auto index = tid + i * kThreads;
                const auto tile_row = index / kTiledK;
                const auto tile_m = index % kTiledK;
                const auto mm = m0 + tile_m;
                const auto row = row0 + tile_row;
                const auto col = col0 + tile_row;
                Var<float> a = def(0.0f);
                Var<float> b = def(0.0f);
                $if (mm < inner_m & row < out_n) { a = dy.read(mm * out_n + row); };
                $if (mm < inner_m & col < out_k) { b = x.read(mm * out_k + col); };
                sa[tile_m * kTiledM + tile_row] = a;
                sb[tile_m * kTiledN + tile_row] = b;
            }
            sync_block();
            for (uint32_t mm = 0u; mm < kTiledK; ++mm) {
                std::array<Var<float>, kTiledR> a{};
                std::array<Var<float>, kTiledR> b{};
                for (uint32_t r = 0u; r < kTiledR; ++r) {
                    a[r] = sa.read(mm * kTiledM + ty * kTiledR + r);
                    b[r] = sb.read(mm * kTiledN + tx * kTiledR + r);
                }
                for (uint32_t r = 0u; r < kTiledR; ++r) {
                    for (uint32_t c = 0u; c < kTiledR; ++c) {
                        acc[r * kTiledR + c] += a[r] * b[c];
                    }
                }
            }
            sync_block();
        };
        for (uint32_t r = 0u; r < kTiledR; ++r) {
            const auto row = row0 + ty * kTiledR + r;
            for (uint32_t c = 0u; c < kTiledR; ++c) {
                const auto col = col0 + tx * kTiledR + c;
                $if (row < out_n & col < out_k) {
                    dw.write(row * out_k + col, acc[r * kTiledR + c]);
                };
            }
        }
    };
}

}// namespace

TrainGemmFwdF32Kernel make_train_gemm_f32_fwd_kernel(bool has_residual) noexcept {
    TrainGemmFwdF32Kernel kernel = [has_residual](BufferFloat x, BufferFloat w, BufferFloat residual,
                                                  BufferFloat y, Var<uint> m, Var<uint> n,
                                                  Var<uint> k, Var<uint> column_blocks) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name(has_residual ? "qwen_train_gemm_f32_fwd_residual" : "qwen_train_gemm_f32_fwd");
        Shared<float> a{kTile * kTile};
        Shared<float> b{kTile * kTile};
        fwd_body(x, w, residual, y, m, n, k, column_blocks, has_residual, a, b);
    };
    return kernel;
}

TrainGemmFwdBf16Kernel make_train_gemm_bf16_fwd_kernel(bool has_residual) noexcept {
    TrainGemmFwdBf16Kernel kernel = [has_residual](BufferFloat x, BufferUInt w, BufferFloat residual,
                                                   BufferFloat y, Var<uint> m, Var<uint> n,
                                                   Var<uint> k, Var<uint> column_blocks) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name(has_residual ? "qwen_train_gemm_bf16_fwd_residual" : "qwen_train_gemm_bf16_fwd");
        Shared<float> a{kTile * kTile};
        Shared<float> b{kTile * kTile};
        fwd_body(x, w, residual, y, m, n, k, column_blocks, has_residual, a, b);
    };
    return kernel;
}

TrainGemmDgradF32Kernel make_gemm_dgrad_f32_kernel() noexcept {
    TrainGemmDgradF32Kernel kernel = [](BufferFloat dy, BufferFloat w, BufferFloat dx,
                                        Var<uint> m, Var<uint> n, Var<uint> k,
                                        Var<uint> column_blocks, Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gemm_dgrad_f32");
        Shared<float> a{kTile * kTile};
        Shared<float> b{kTile * kTile};
        dgrad_body(dy, w, dx, m, n, k, column_blocks, accumulate, a, b);
    };
    return kernel;
}

TrainGemmDgradBf16Kernel make_gemm_dgrad_bf16_kernel() noexcept {
    TrainGemmDgradBf16Kernel kernel = [](BufferFloat dy, BufferUInt w, BufferFloat dx,
                                         Var<uint> m, Var<uint> n, Var<uint> k,
                                         Var<uint> column_blocks, Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gemm_dgrad_bf16");
        Shared<float> a{kTile * kTile};
        Shared<float> b{kTile * kTile};
        dgrad_body(dy, w, dx, m, n, k, column_blocks, accumulate, a, b);
    };
    return kernel;
}

TrainGemmWgradKernel make_gemm_wgrad_f32_kernel() noexcept {
    TrainGemmWgradKernel kernel = [](BufferFloat dy, BufferFloat x, BufferFloat dw,
                                     Var<uint> m, Var<uint> n, Var<uint> k,
                                     Var<uint> column_blocks, Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gemm_wgrad_f32");
        Shared<float> a{kTile * kTile};
        Shared<float> b{kTile * kTile};
        const auto block = detail::linear_id() / kThreads;
        const auto col0 = (block % column_blocks) * kTile;
        const auto row0 = (block / column_blocks) * kTile;
        const auto tid = thread_x();
        const auto tx = tid % kTile;
        const auto ty = tid / kTile;
        const auto row = row0 + ty;
        const auto col = col0 + tx;
        $if (row0 < n & col0 < k & m > 0u) {
            Var<float> acc = def(0.0f);
            $if (accumulate != 0u & row < n & col < k) { acc = dw.read(row * k + col); };
            wgrad_tile(dy, x, a, b, acc, row0, col0, 0u, m, m, n, k, tx, ty);
            $if (row < n & col < k) { dw.write(row * k + col, acc); };
        };
    };
    return kernel;
}

TrainGemmFwdF32Kernel make_train_gemm_tiled_fwd_f32_kernel(bool has_residual) noexcept {
    TrainGemmFwdF32Kernel kernel = [has_residual](BufferFloat x, BufferFloat w, BufferFloat residual,
                                                  BufferFloat y, Var<uint> m, Var<uint> n,
                                                  Var<uint> k, Var<uint> column_blocks) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name(has_residual ? "qwen_train_gemm_tiled_f32_fwd_residual" : "qwen_train_gemm_tiled_f32_fwd");
        Shared<float> sa{kTiledM * kTiledK};
        Shared<float> sb{kTiledN * kTiledK};
        tiled_fwd_body(x, w, residual, y, m, n, k, column_blocks, has_residual, sa, sb);
    };
    return kernel;
}

TrainGemmFwdBf16Kernel make_train_gemm_tiled_fwd_bf16_kernel(bool has_residual) noexcept {
    TrainGemmFwdBf16Kernel kernel = [has_residual](BufferFloat x, BufferUInt w, BufferFloat residual,
                                                   BufferFloat y, Var<uint> m, Var<uint> n,
                                                   Var<uint> k, Var<uint> column_blocks) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name(has_residual ? "qwen_train_gemm_tiled_bf16_fwd_residual" : "qwen_train_gemm_tiled_bf16_fwd");
        Shared<float> sa{kTiledM * kTiledK};
        Shared<float> sb{kTiledN * kTiledK};
        tiled_fwd_body(x, w, residual, y, m, n, k, column_blocks, has_residual, sa, sb);
    };
    return kernel;
}

TrainGemmDgradF32Kernel make_train_gemm_tiled_dgrad_f32_kernel() noexcept {
    TrainGemmDgradF32Kernel kernel = [](BufferFloat dy, BufferFloat w, BufferFloat dx,
                                        Var<uint> m, Var<uint> n, Var<uint> k,
                                        Var<uint> column_blocks, Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_gemm_tiled_dgrad_f32");
        Shared<float> sa{kTiledM * kTiledK};
        Shared<float> sb{kTiledN * kTiledK};
        tiled_dgrad_body(dy, w, dx, m, n, k, column_blocks, accumulate, sa, sb);
    };
    return kernel;
}

TrainGemmDgradBf16Kernel make_train_gemm_tiled_dgrad_bf16_kernel() noexcept {
    TrainGemmDgradBf16Kernel kernel = [](BufferFloat dy, BufferUInt w, BufferFloat dx,
                                         Var<uint> m, Var<uint> n, Var<uint> k,
                                         Var<uint> column_blocks, Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_gemm_tiled_dgrad_bf16");
        Shared<float> sa{kTiledM * kTiledK};
        Shared<float> sb{kTiledN * kTiledK};
        tiled_dgrad_body(dy, w, dx, m, n, k, column_blocks, accumulate, sa, sb);
    };
    return kernel;
}

TrainGemmWgradKernel make_train_gemm_tiled_wgrad_f32_kernel() noexcept {
    TrainGemmWgradKernel kernel = [](BufferFloat dy, BufferFloat x, BufferFloat dw,
                                     Var<uint> m, Var<uint> n, Var<uint> k,
                                     Var<uint> column_blocks, Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_gemm_tiled_wgrad_f32");
        Shared<float> sa{kTiledM * kTiledK};
        Shared<float> sb{kTiledN * kTiledK};
        tiled_wgrad_body(dy, x, dw, m, n, k, column_blocks, accumulate, sa, sb);
    };
    return kernel;
}

TrainGemmWgradSplitPartialKernel make_gemm_wgrad_split_m_partial_kernel() noexcept {
    TrainGemmWgradSplitPartialKernel kernel = [](BufferFloat dy, BufferFloat x, BufferFloat partial,
                                                 Var<uint> m, Var<uint> n, Var<uint> k,
                                                 Var<uint> split_m, Var<uint> rows_per_slice,
                                                 Var<uint> column_blocks, Var<uint> tiles_per_slice) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gemm_wgrad_split_m_partial");
        Shared<float> a{kTile * kTile};
        Shared<float> b{kTile * kTile};
        const auto block = detail::linear_id() / kThreads;
        const auto slice = block / tiles_per_slice;
        const auto tile = block % tiles_per_slice;
        const auto col0 = (tile % column_blocks) * kTile;
        const auto row0 = (tile / column_blocks) * kTile;
        const auto tid = thread_x();
        const auto tx = tid % kTile;
        const auto ty = tid / kTile;
        const auto row = row0 + ty;
        const auto col = col0 + tx;
        $if (slice < split_m & row0 < n & col0 < k & rows_per_slice > 0u) {
            const auto begin = slice * rows_per_slice;
            const auto end = min(m, begin + rows_per_slice);
            Var<float> acc = def(0.0f);
            wgrad_tile(dy, x, a, b, acc, row0, col0, begin, end, rows_per_slice, n, k, tx, ty);
            $if (row < n & col < k) { partial.write((slice * n + row) * k + col, acc); };
        };
    };
    return kernel;
}

TrainGemmWgradSplitReduceKernel make_gemm_wgrad_split_m_reduce_kernel() noexcept {
    TrainGemmWgradSplitReduceKernel kernel = [](BufferFloat partial, BufferFloat dw,
                                                Var<uint> n, Var<uint> k, Var<uint> split_m,
                                                Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gemm_wgrad_split_m_reduce");
        const auto id = detail::linear_id();
        const auto count = n * k;
        $if (id < count) {
            Var<float> sum = def(0.0f);
            $for (s, split_m) { sum += partial.read(s * count + id); };
            $if (accumulate != 0u) { sum += dw.read(id); };
            dw.write(id, sum);
        };
    };
    return kernel;
}

TrainAddInplaceKernel make_add_inplace_f32_kernel() noexcept {
    TrainAddInplaceKernel kernel = [](BufferFloat dst, BufferFloat src, Var<uint> count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_add_inplace_f32");
        const auto id = detail::linear_id();
        $if (id < count) { dst.write(id, dst.read(id) + src.read(id)); };
    };
    return kernel;
}

namespace {

[[nodiscard]] Var<float> dequant_fp8_e4m3(Var<uint32_t> code) noexcept {
    // Exact, table-free E4M3FN decode (same integer construction as inference).
    constexpr auto magic = 0x3C800000u; // 2^-6
    const auto sign = code >> 7u;
    const auto sign_bits = sign << 31u;
    const auto exponent = (code >> 3u) & 0xFu;
    const auto mantissa = code & 0x7u;
    const auto magnitude = as<float>(magic | (mantissa << 20u)) - as<float>(magic);
    const auto subnormal = ite(sign != 0u, -magnitude, magnitude);
    const auto normal = as<float>(sign_bits | ((exponent + 120u) << 23u) | (mantissa << 20u));
    const auto finite = ite(exponent == 0u, subnormal, normal);
    return ite(exponent == 0xFu & mantissa == 0x7u,
               as<float>(sign_bits | 0x7FC00000u), finite);
}

[[nodiscard]] TrainDequantToBf16Kernel make_dequant_to_bf16_kernel(bool q8) noexcept {
    TrainDequantToBf16Kernel kernel = [q8](BufferUInt packed, BufferFloat scales,
                                           BufferUInt output, Var<uint> n, Var<uint> k,
                                           Var<uint> groups_per_row, Var<uint> group) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name(q8 ? "qwen_train_dequant_q8_0_to_bf16" : "qwen_train_dequant_fp8_to_bf16");
        const auto id = detail::linear_id();
        const auto elements = n * k;
        $if (id < (elements + 1u) / 2u) {
            Var<uint32_t> word = def(0u);
            for (uint32_t half = 0u; half < 2u; ++half) {
                const auto index = id * 2u + half;
                $if (index < elements) {
                    const auto row = index / k;
                    const auto col = index % k;
                    const auto packed_word = packed.read(index >> 2u);
                    const auto code = (packed_word >> ((index & 3u) * 8u)) & 0xffu;
                    Var<float> value = def(0.0f);
                    if (q8) {
                        value = cast<float>(cast<int>(code ^ 0x80u) - 128);
                    } else {
                        value = dequant_fp8_e4m3(code);
                    }
                    value *= scales.read(row * groups_per_row + col / group);
                    word |= detail::f32_to_bf16_rne(value) << (half * 16u);
                };
            }
            output.write(id, word);
        };
    };
    return kernel;
}

}// namespace

TrainDequantToBf16Kernel make_dequant_q8_0_to_bf16_kernel() noexcept {
    return make_dequant_to_bf16_kernel(true);
}

TrainDequantToBf16Kernel make_dequant_fp8_to_bf16_kernel() noexcept {
    return make_dequant_to_bf16_kernel(false);
}

TrainScaleF32Kernel make_scale_f32_kernel() noexcept {
    TrainScaleF32Kernel kernel = [](BufferFloat values, Var<float> scale, Var<uint> count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_scale_f32");
        const auto id = detail::linear_id();
        $if (id < count) { values.write(id, values.read(id) * scale); };
    };
    return kernel;
}

}// namespace luisa::qwen::train::kernels
