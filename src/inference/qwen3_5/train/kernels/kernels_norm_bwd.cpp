#include "train/kernels/kernels_norm_bwd.h"

#include "train/kernels/common.h"

namespace luisa::qwen::train::kernels {

using namespace luisa::compute;
namespace {
constexpr uint32_t kThreads = 256u;

void reduce_dw_body(const BufferFloat &partial, const BufferFloat &dw,
                    Var<uint> dim, Var<uint> num_row_blocks,
                    Var<uint> accumulate) noexcept {
    const auto d = detail::linear_id();
    $if (d < dim) {
        Var<float> sum = def(0.0f);
        $for (block, num_row_blocks) { sum += partial.read(block * dim + d); };
        $if (accumulate != 0u) { sum += dw.read(d); };
        dw.write(d, sum);
    };
}
}// namespace

TrainRmsNormFwdKernel make_rmsnorm_train_fwd_kernel() noexcept {
    TrainRmsNormFwdKernel kernel = [](BufferFloat x, BufferFloat w, BufferFloat y,
                                      BufferFloat rstd_out, Var<uint> rows,
                                      Var<uint> dim, Var<float> eps) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_rmsnorm_fwd");
        Shared<float> ss_partial{kThreads / 32u};
        const auto row = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (row < rows & dim > 0u) {
            const auto base = row * dim;
            Var<float> ss = def(0.0f);
            $for (d, tid, dim, kThreads) {
                const auto xv = x.read(base + d);
                ss += xv * xv;
            };
            ss = detail::block_sum<kThreads>(ss, ss_partial);
            const auto rstd = rsqrt(ss / cast<float>(dim) + eps);
            $if (tid == 0u) { rstd_out.write(row, rstd); };
            $for (d, tid, dim, kThreads) {
                y.write(base + d, x.read(base + d) * rstd * w.read(d));
            };
        };
    };
    return kernel;
}

TrainRmsNormDxKernel make_rmsnorm_dx_bwd_kernel(bool has_d_sum_out) noexcept {
    TrainRmsNormDxKernel kernel = [has_d_sum_out](BufferFloat x, BufferFloat w, BufferFloat dy,
                                                  BufferFloat d_sum_out, BufferFloat dx,
                                                  BufferFloat rstd_out, Var<uint> rows,
                                                  Var<uint> dim, Var<float> eps) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name(has_d_sum_out ? "qwen_train_rmsnorm_dx_dsum" : "qwen_train_rmsnorm_dx");
        Shared<float> ss_partial{kThreads / 32u};
        Shared<float> dot_partial{kThreads / 32u};
        const auto row = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (row < rows & dim > 0u) {
            const auto base = row * dim;
            Var<float> ss = def(0.0f);
            Var<float> dot = def(0.0f);
            $for (d, tid, dim, kThreads) {
                const auto xv = x.read(base + d);
                ss += xv * xv;
                dot += dy.read(base + d) * w.read(d) * xv;
            };
            ss = detail::block_sum<kThreads>(ss, ss_partial);
            dot = detail::block_sum<kThreads>(dot, dot_partial);
            const auto rstd = rsqrt(ss / cast<float>(dim) + eps);
            const auto c = dot / cast<float>(dim) * rstd * rstd;
            $if (tid == 0u) { rstd_out.write(row, rstd); };
            $for (d, tid, dim, kThreads) {
                const auto xv = x.read(base + d);
                Var<float> grad = def(rstd * (dy.read(base + d) * w.read(d) - xv * c));
                if (has_d_sum_out) { grad += d_sum_out.read(base + d); }
                dx.write(base + d, grad);
            };
        };
    };
    return kernel;
}

TrainRmsNormDwPartialKernel make_rmsnorm_dw_partial_kernel() noexcept {
    TrainRmsNormDwPartialKernel kernel = [](BufferFloat x, BufferFloat dy, BufferFloat rstd,
                                            BufferFloat partial, Var<uint> rows, Var<uint> dim,
                                            Var<uint> num_row_blocks, Var<uint> rows_per_tile) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_rmsnorm_dw_partial");
        const auto block = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (block < num_row_blocks & dim > 0u) {
            const auto row0 = block * rows_per_tile;
            const auto row1 = min(rows, row0 + rows_per_tile);
            $for (d, tid, dim, kThreads) {
                Var<float> sum = def(0.0f);
                $for (row, row0, row1) {
                    const auto index = row * dim + d;
                    sum += dy.read(index) * x.read(index) * rstd.read(row);
                };
                partial.write(block * dim + d, sum);
            };
        };
    };
    return kernel;
}

TrainRmsNormDwFusedKernel make_rmsnorm_dw_fused_kernel() noexcept {
    TrainRmsNormDwFusedKernel kernel = [](BufferFloat x, BufferFloat dy, BufferFloat rstd,
                                          BufferFloat dw, Var<uint> rows, Var<uint> dim,
                                          Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_rmsnorm_dw_fused");
        const auto d = detail::linear_id();
        $if (d < dim) {
            Var<float> sum = def(0.0f);
            $for (row, rows) {
                const auto index = row * dim + d;
                sum += dy.read(index) * x.read(index) * rstd.read(row);
            };
            $if (accumulate != 0u) { sum += dw.read(d); };
            dw.write(d, sum);
        };
    };
    return kernel;
}

TrainNormDwReduceKernel make_rmsnorm_dw_reduce_kernel() noexcept {
    TrainNormDwReduceKernel kernel = [](BufferFloat partial, BufferFloat dw, Var<uint> dim,
                                        Var<uint> num_row_blocks, Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_rmsnorm_dw_reduce");
        reduce_dw_body(partial, dw, dim, num_row_blocks, accumulate);
    };
    return kernel;
}

TrainGdnGatedNormFwdKernel make_gdn_gated_norm_train_fwd_kernel() noexcept {
    TrainGdnGatedNormFwdKernel kernel = [](BufferFloat o, BufferFloat z, BufferFloat w,
                                           BufferFloat y, BufferFloat rstd_out,
                                           Var<uint> rows, Var<uint> dim,
                                           Var<float> eps) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_gdn_gated_norm_fwd");
        Shared<float> ss_partial{kThreads / 32u};
        const auto row = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (row < rows & dim > 0u) {
            const auto base = row * dim;
            Var<float> ss = def(0.0f);
            $for (d, tid, dim, kThreads) {
                const auto ov = o.read(base + d);
                ss += ov * ov;
            };
            ss = detail::block_sum<kThreads>(ss, ss_partial);
            const auto rstd = rsqrt(ss / cast<float>(dim) + eps);
            $if (tid == 0u) { rstd_out.write(row, rstd); };
            $for (d, tid, dim, kThreads) {
                const auto index = base + d;
                const auto norm_value = o.read(index) * rstd * w.read(d);
                y.write(index, norm_value * detail::silu(z.read(index)));
            };
        };
    };
    return kernel;
}

TrainGdnGatedNormDxDzKernel make_gdn_gated_norm_bwd_dx_dz_kernel() noexcept {
    TrainGdnGatedNormDxDzKernel kernel = [](BufferFloat o, BufferFloat z, BufferFloat w,
                                            BufferFloat dy, BufferFloat dout, BufferFloat dz,
                                            BufferFloat rstd_out, Var<uint> rows,
                                            Var<uint> dim, Var<float> eps) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_gdn_gated_norm_dx_dz");
        Shared<float> ss_partial{kThreads / 32u};
        Shared<float> dot_partial{kThreads / 32u};
        const auto row = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (row < rows & dim > 0u) {
            const auto base = row * dim;
            Var<float> ss = def(0.0f);
            Var<float> dot = def(0.0f);
            $for (d, tid, dim, kThreads) {
                const auto ov = o.read(base + d);
                const auto dn = dy.read(base + d) * detail::silu(z.read(base + d));
                ss += ov * ov;
                dot += dn * w.read(d) * ov;
            };
            ss = detail::block_sum<kThreads>(ss, ss_partial);
            dot = detail::block_sum<kThreads>(dot, dot_partial);
            const auto rstd = rsqrt(ss / cast<float>(dim) + eps);
            const auto c = dot / cast<float>(dim) * rstd * rstd;
            $if (tid == 0u) { rstd_out.write(row, rstd); };
            $for (d, tid, dim, kThreads) {
                const auto ov = o.read(base + d);
                const auto zv = z.read(base + d);
                const auto dyv = dy.read(base + d);
                const auto dn = dyv * detail::silu(zv);
                const auto norm_value = ov * rstd * w.read(d);
                dz.write(base + d, dyv * norm_value * detail::silu_grad(zv));
                dout.write(base + d, rstd * (dn * w.read(d) - ov * c));
            };
        };
    };
    return kernel;
}

TrainGdnGatedNormDwPartialKernel make_gdn_gated_norm_bwd_dw_partial_kernel() noexcept {
    TrainGdnGatedNormDwPartialKernel kernel = [](BufferFloat o, BufferFloat z, BufferFloat dy,
                                                 BufferFloat rstd, BufferFloat partial,
                                                 Var<uint> rows, Var<uint> dim,
                                                 Var<uint> num_row_blocks,
                                                 Var<uint> rows_per_tile) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_gated_norm_dw_partial");
        const auto block = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (block < num_row_blocks & dim > 0u) {
            const auto row0 = block * rows_per_tile;
            const auto row1 = min(rows, row0 + rows_per_tile);
            $for (d, tid, dim, kThreads) {
                Var<float> sum = def(0.0f);
                $for (row, row0, row1) {
                    const auto index = row * dim + d;
                    const auto dn = dy.read(index) * detail::silu(z.read(index));
                    sum += dn * o.read(index) * rstd.read(row);
                };
                partial.write(block * dim + d, sum);
            };
        };
    };
    return kernel;
}

TrainGdnGatedNormDwFusedKernel make_gdn_gated_norm_bwd_dw_fused_kernel() noexcept {
    TrainGdnGatedNormDwFusedKernel kernel = [](BufferFloat o, BufferFloat z, BufferFloat dy,
                                               BufferFloat rstd, BufferFloat dw,
                                               Var<uint> rows, Var<uint> dim,
                                               Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_gated_norm_dw_fused");
        $for (d, thread_x(), dim, kThreads) {
            Var<float> sum = def(0.0f);
            $for (row, rows) {
                const auto index = row * dim + d;
                const auto dn = dy.read(index) * detail::silu(z.read(index));
                sum += dn * o.read(index) * rstd.read(row);
            };
            $if (accumulate != 0u) { sum += dw.read(d); };
            dw.write(d, sum);
        };
    };
    return kernel;
}

TrainNormDwReduceKernel make_gdn_gated_norm_bwd_dw_reduce_kernel() noexcept {
    TrainNormDwReduceKernel kernel = [](BufferFloat partial, BufferFloat dw, Var<uint> dim,
                                        Var<uint> num_row_blocks, Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_gated_norm_dw_reduce");
        reduce_dw_body(partial, dw, dim, num_row_blocks, accumulate);
    };
    return kernel;
}

}// namespace luisa::qwen::train::kernels
