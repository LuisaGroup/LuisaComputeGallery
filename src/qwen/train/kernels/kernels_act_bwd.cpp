#include "train/kernels/kernels_act_bwd.h"

#include "train/kernels/common.h"

namespace luisa::qwen::train::kernels {

using namespace luisa::compute;

TrainSwigluSplitFwdKernel make_swiglu_split_train_fwd_kernel() noexcept {
    TrainSwigluSplitFwdKernel kernel = [](BufferFloat gate, BufferFloat up, BufferFloat out,
                                          Var<uint> count) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("qwen_train_swiglu_split_fwd");
        const auto id = detail::linear_id();
        $if (id < count) {
            out.write(id, detail::silu(gate.read(id)) * up.read(id));
        };
    };
    return kernel;
}

TrainSwigluSplitBwdKernel make_swiglu_split_bwd_kernel() noexcept {
    TrainSwigluSplitBwdKernel kernel = [](BufferFloat gate, BufferFloat up, BufferFloat dy,
                                          BufferFloat dgate, BufferFloat dup,
                                          Var<uint> count) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("qwen_train_swiglu_split_bwd");
        const auto id = detail::linear_id();
        $if (id < count) {
            const auto g = gate.read(id);
            const auto d = dy.read(id);
            dup.write(id, d * detail::silu(g));
            dgate.write(id, d * up.read(id) * detail::silu_grad(g));
        };
    };
    return kernel;
}

TrainSwigluFusedBwdKernel make_swiglu_fused_bwd_kernel() noexcept {
    TrainSwigluFusedBwdKernel kernel = [](BufferFloat proj, BufferFloat dy, BufferFloat dproj,
                                          Var<uint> m, Var<uint> f) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("qwen_train_swiglu_fused_bwd");
        const auto id = detail::linear_id();
        $if (id < m * f & f > 0u) {
            const auto row = id / f;
            const auto col = id % f;
            const auto base = row * (2u * f);
            const auto g = proj.read(base + col);
            const auto d = dy.read(id);
            dproj.write(base + col, d * proj.read(base + f + col) * detail::silu_grad(g));
            dproj.write(base + f + col, d * detail::silu(g));
        };
    };
    return kernel;
}

}// namespace luisa::qwen::train::kernels
