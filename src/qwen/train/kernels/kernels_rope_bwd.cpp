#include "train/kernels/kernels_rope_bwd.h"

#include "train/kernels/common.h"

namespace luisa::qwen::train::kernels {

using namespace luisa::compute;
namespace {
constexpr uint32_t kThreads = 256u;

void prepare_fwd_row(const BufferFloat &proj, const BufferFloat &norm_w,
                     const BufferInt &positions, const BufferFloat &out,
                     const BufferFloat &rstd_out, Shared<float> &partial,
                     Var<uint> row, Var<uint> heads, Var<uint> head_dim,
                     Var<uint> rope_dim, Var<float> theta, Var<float> eps,
                     Var<uint> raw_stride) noexcept {
    const auto tid = thread_x();
    const auto raw_base = row * raw_stride;
    const auto out_base = row * head_dim;
    Var<float> ss = def(0.0f);
    $for (d, tid, head_dim, kThreads) {
        const auto v = proj.read(raw_base + d);
        ss += v * v;
    };
    ss = detail::block_sum<kThreads>(ss, partial);
    const auto rstd = rsqrt(ss / cast<float>(head_dim) + eps);
    $if (tid == 0u) { rstd_out.write(row, rstd); };
    const auto pos = cast<float>(positions.read(row / heads));
    $for (d, tid, head_dim, kThreads) {
        out.write(out_base + d, detail::norm_rope_fwd_at(proj, norm_w, raw_base, d,
                                                         rstd, pos, rope_dim, theta));
    };
}

template<bool IsQ>
void prepare_bwd_row(const BufferFloat &proj, const BufferFloat &norm_w,
                     const BufferInt &positions, const BufferFloat &dout,
                     const BufferFloat &dgate, const BufferFloat &draw,
                     const BufferFloat &rstd_out, Shared<float> &ss_partial,
                     Shared<float> &dot_partial, Var<uint> row, Var<uint> heads,
                     Var<uint> head_dim, Var<uint> rope_dim, Var<float> theta,
                     Var<float> eps) noexcept {
    const auto tid = thread_x();
    constexpr uint32_t raw_factor = IsQ ? 2u : 1u;
    const auto raw_base = row * (raw_factor * head_dim);
    const auto out_base = row * head_dim;
    const auto pos = cast<float>(positions.read(row / heads));
    Var<float> ss = def(0.0f);
    Var<float> dot = def(0.0f);
    $for (d, tid, head_dim, kThreads) {
        const auto raw = proj.read(raw_base + d);
        const auto dn = detail::rope_bwd_at(dout, out_base, d, pos, rope_dim, theta);
        ss += raw * raw;
        dot += dn * norm_w.read(d) * raw;
    };
    ss = detail::block_sum<kThreads>(ss, ss_partial);
    dot = detail::block_sum<kThreads>(dot, dot_partial);
    const auto rstd = rsqrt(ss / cast<float>(head_dim) + eps);
    const auto c = dot / cast<float>(head_dim) * rstd * rstd;
    $if (tid == 0u) { rstd_out.write(row, rstd); };
    $for (d, tid, head_dim, kThreads) {
        const auto raw = proj.read(raw_base + d);
        const auto dn = detail::rope_bwd_at(dout, out_base, d, pos, rope_dim, theta);
        draw.write(raw_base + d, rstd * (dn * norm_w.read(d) - raw * c));
        if constexpr (IsQ) { draw.write(raw_base + head_dim + d, dgate.read(out_base + d)); }
    };
}

template<bool IsQ>
void prepare_dw_partial_row_tile(const BufferFloat &proj, const BufferInt &positions,
                                 const BufferFloat &dout, const BufferFloat &rstd,
                                 const BufferFloat &partial, Var<uint> block,
                                 Var<uint> rows, Var<uint> heads, Var<uint> head_dim,
                                 Var<uint> rope_dim, Var<float> theta,
                                 Var<uint> rows_per_tile) noexcept {
    const auto tid = thread_x();
    const auto row0 = block * rows_per_tile;
    const auto row1 = min(rows, row0 + rows_per_tile);
    $for (d, tid, head_dim, kThreads) {
        Var<float> sum = def(0.0f);
        $for (row, row0, row1) {
            const auto pos = cast<float>(positions.read(row / heads));
            const auto out_base = row * head_dim;
            const auto dn = detail::rope_bwd_at(dout, out_base, d, pos, rope_dim, theta);
            constexpr uint32_t raw_factor = IsQ ? 2u : 1u;
            const auto raw = proj.read(row * (raw_factor * head_dim) + d);
            sum += dn * raw * rstd.read(row);
        };
        partial.write(block * head_dim + d, sum);
    };
}
template<bool IsQ>
void prepare_dw_fused_rows(const BufferFloat &proj, const BufferInt &positions,
                           const BufferFloat &dout, const BufferFloat &rstd,
                           const BufferFloat &dw, Var<uint> rows, Var<uint> heads,
                           Var<uint> head_dim, Var<uint> rope_dim, Var<float> theta,
                           Var<uint> accumulate) noexcept {
    $for (d, thread_x(), head_dim, kThreads) {
        Var<float> sum = def(0.0f);
        $for (row, rows) {
            const auto pos = cast<float>(positions.read(row / heads));
            const auto out_base = row * head_dim;
            const auto dn = detail::rope_bwd_at(dout, out_base, d, pos, rope_dim, theta);
            constexpr uint32_t raw_factor = IsQ ? 2u : 1u;
            const auto raw = proj.read(row * (raw_factor * head_dim) + d);
            sum += dn * raw * rstd.read(row);
        };
        $if (accumulate != 0u) { sum += dw.read(d); };
        dw.write(d, sum);
    };
}
}// namespace

TrainRopePartialBwdKernel make_rope_partial_bwd_kernel() noexcept {
    TrainRopePartialBwdKernel kernel = [](BufferFloat dy, BufferInt positions, BufferFloat dx,
                                          Var<uint> tokens, Var<uint> heads, Var<uint> head_dim,
                                          Var<uint> rope_dim, Var<float> theta) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_rope_partial_bwd");
        const auto id = detail::linear_id();
        const auto count = tokens * heads * head_dim;
        $if (id < count & head_dim > 0u) {
            const auto row = id / head_dim;
            const auto d = id % head_dim;
            const auto pos = cast<float>(positions.read(row / heads));
            dx.write(id, detail::rope_bwd_at(dy, row * head_dim, d, pos, rope_dim, theta));
        };
    };
    return kernel;
}

TrainAttnPrepareFwdKernel make_attn_prepare_train_fwd_kernel() noexcept {
    TrainAttnPrepareFwdKernel kernel = [](BufferFloat q_proj, BufferFloat k_proj,
                                          BufferFloat q_norm_w, BufferFloat k_norm_w,
                                          BufferInt positions, BufferFloat q, BufferFloat k,
                                          BufferFloat gate, BufferFloat rstd_q, BufferFloat rstd_k,
                                          Var<uint> tokens, Var<uint> q_heads, Var<uint> kv_heads,
                                          Var<uint> head_dim, Var<uint> rope_dim,
                                          Var<float> theta, Var<float> eps) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_attn_prepare_fwd");
        Shared<float> partial{kThreads / 32u};
        const auto block = detail::linear_id() / kThreads;
        const auto q_rows = tokens * q_heads;
        const auto k_rows = tokens * kv_heads;
        $if (block < q_rows & head_dim > 0u) {
            prepare_fwd_row(q_proj, q_norm_w, positions, q, rstd_q, partial,
                            block, q_heads, head_dim, rope_dim, theta, eps, 2u * head_dim);
            const auto tid = thread_x();
            $for (d, tid, head_dim, kThreads) {
                const auto index = block * head_dim + d;
                gate.write(index, q_proj.read(block * (2u * head_dim) + head_dim + d));
            };
        } $elif (block < q_rows + k_rows & head_dim > 0u) {
            const auto row = block - q_rows;
            prepare_fwd_row(k_proj, k_norm_w, positions, k, rstd_k, partial,
                            row, kv_heads, head_dim, rope_dim, theta, eps, head_dim);
        };
    };
    return kernel;
}

TrainAttnPrepareBwdDxKernel make_attn_prepare_bwd_dx_kernel() noexcept {
    TrainAttnPrepareBwdDxKernel kernel = [](BufferFloat q_proj, BufferFloat k_proj,
                                            BufferFloat q_norm_w, BufferFloat k_norm_w,
                                            BufferInt positions, BufferFloat dq, BufferFloat dk,
                                            BufferFloat dgate, BufferFloat dq_proj, BufferFloat dk_proj,
                                            BufferFloat rstd_q, BufferFloat rstd_k,
                                            Var<uint> tokens, Var<uint> q_heads, Var<uint> kv_heads,
                                            Var<uint> head_dim, Var<uint> rope_dim,
                                            Var<float> theta, Var<float> eps) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_attn_prepare_bwd_dx");
        Shared<float> ss_partial{kThreads / 32u};
        Shared<float> dot_partial{kThreads / 32u};
        const auto block = detail::linear_id() / kThreads;
        const auto q_rows = tokens * q_heads;
        const auto k_rows = tokens * kv_heads;
        $if (block < q_rows & head_dim > 0u) {
            prepare_bwd_row<true>(q_proj, q_norm_w, positions, dq, dgate, dq_proj,
                                  rstd_q, ss_partial, dot_partial, block, q_heads,
                                  head_dim, rope_dim, theta, eps);
        } $elif (block < q_rows + k_rows & head_dim > 0u) {
            const auto row = block - q_rows;
            prepare_bwd_row<false>(k_proj, k_norm_w, positions, dk, dgate, dk_proj,
                                   rstd_k, ss_partial, dot_partial, row, kv_heads,
                                   head_dim, rope_dim, theta, eps);
        };
    };
    return kernel;
}

TrainAttnPrepareBwdDwPartialKernel make_attn_prepare_bwd_dw_partial_kernel() noexcept {
    TrainAttnPrepareBwdDwPartialKernel kernel = [](BufferFloat q_proj, BufferFloat k_proj,
                                                   BufferInt positions, BufferFloat dq, BufferFloat dk,
                                                   BufferFloat rstd_q, BufferFloat rstd_k,
                                                   BufferFloat q_partial, BufferFloat k_partial,
                                                   Var<uint> tokens, Var<uint> q_heads,
                                                   Var<uint> kv_heads, Var<uint> head_dim,
                                                   Var<uint> rope_dim, Var<float> theta,
                                                   Var<uint> num_row_blocks,
                                                   Var<uint> rows_per_tile) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_attn_prepare_bwd_dw_partial");
        const auto block = detail::linear_id() / kThreads;
        $if (block < num_row_blocks & head_dim > 0u) {
            prepare_dw_partial_row_tile<true>(q_proj, positions, dq, rstd_q, q_partial,
                                              block, tokens * q_heads, q_heads, head_dim,
                                              rope_dim, theta, rows_per_tile);
        } $elif (block < 2u * num_row_blocks & head_dim > 0u) {
            const auto k_block = block - num_row_blocks;
            prepare_dw_partial_row_tile<false>(k_proj, positions, dk, rstd_k, k_partial,
                                               k_block, tokens * kv_heads, kv_heads, head_dim,
                                               rope_dim, theta, rows_per_tile);
        };
    };
    return kernel;
}

TrainAttnPrepareBwdDwFusedKernel make_attn_prepare_bwd_dw_fused_kernel() noexcept {
    TrainAttnPrepareBwdDwFusedKernel kernel = [](BufferFloat q_proj, BufferFloat k_proj,
                                                 BufferInt positions, BufferFloat dq, BufferFloat dk,
                                                 BufferFloat rstd_q, BufferFloat rstd_k,
                                                 BufferFloat dq_norm_w, BufferFloat dk_norm_w,
                                                 Var<uint> tokens, Var<uint> q_heads,
                                                 Var<uint> kv_heads, Var<uint> head_dim,
                                                 Var<uint> rope_dim, Var<float> theta,
                                                 Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_attn_prepare_bwd_dw_fused");
        prepare_dw_fused_rows<true>(q_proj, positions, dq, rstd_q, dq_norm_w,
                                    tokens * q_heads, q_heads, head_dim,
                                    rope_dim, theta, accumulate);
        prepare_dw_fused_rows<false>(k_proj, positions, dk, rstd_k, dk_norm_w,
                                     tokens * kv_heads, kv_heads, head_dim,
                                     rope_dim, theta, accumulate);
    };
    return kernel;
}

TrainAttnPrepareBwdDwReduceKernel make_attn_prepare_bwd_dw_reduce_kernel() noexcept {
    TrainAttnPrepareBwdDwReduceKernel kernel = [](BufferFloat q_partial, BufferFloat k_partial,
                                                  BufferFloat dq_norm_w, BufferFloat dk_norm_w,
                                                  Var<uint> head_dim, Var<uint> num_row_blocks,
                                                  Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_attn_prepare_bwd_dw_reduce");
        const auto id = detail::linear_id();
        $if (id < 2u * head_dim) {
            const auto is_q = id < head_dim;
            const auto d = ite(is_q, id, id - head_dim);
            Var<float> sum = def(0.0f);
            $for (block, num_row_blocks) {
                const auto index = block * head_dim + d;
                sum += ite(is_q, q_partial.read(index), k_partial.read(index));
            };
            $if (is_q) {
                $if (accumulate != 0u) { sum += dq_norm_w.read(d); };
                dq_norm_w.write(d, sum);
            } $else {
                $if (accumulate != 0u) { sum += dk_norm_w.read(d); };
                dk_norm_w.write(d, sum);
            };
        };
    };
    return kernel;
}

}// namespace luisa::qwen::train::kernels
