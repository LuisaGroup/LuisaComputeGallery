#include "train/kernels/kernels_gemm_bwd.h"

#include "train/kernels/common.h"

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

}// namespace luisa::qwen::train::kernels
