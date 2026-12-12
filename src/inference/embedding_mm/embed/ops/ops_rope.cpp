// embedding_mm engine -- Positional Encoding operators.
// 1D RoPE and 2D Axial RoPE delegate to lc-inference-common; the Conformer
// relative sinusoidal positional table stays model-specific here.
#include "embedding_mm/embed/ops/ops_rope.h"
#include "inference/common/kernels/dense_ops.h"

#include <luisa/dsl/sugar.h>

namespace luisa::embed_mm {

RoPEKernel make_rope_kernel() noexcept {
    return luisa::inference::dsl::make_dense_rope_1d_kernel();
}

AxialRoPEKernel make_axial_rope_kernel() noexcept {
    return luisa::inference::dsl::make_dense_axial_rope_2d_kernel();
}

AudioGenRelPosKernel make_audio_gen_rel_pos_kernel() noexcept {
    using namespace luisa::compute;

    AudioGenRelPosKernel kernel = [](BufferFloat out_pos_embed,
                                     Var<uint> pos_len,
                                     Var<uint> hidden_size) noexcept {
        set_block_size(64u, 1u, 1u);
        set_name("audio_gen_rel_pos");

        Var d = dispatch_x();
        Var p = dispatch_y();

        Var half_dim = hidden_size / 2u;
        $if (d < half_dim & p < pos_len) {
            Var pos_id = (pos_len - 1u - p).cast<float>();
            Var log_inc = log(10000.0f) / (half_dim - 1u).cast<float>();
            Var inv_ts = exp(-d.cast<float>() * log_inc);
            Var scaled = pos_id * inv_ts;

            out_pos_embed.write(p * hidden_size + d, sin(scaled));
            out_pos_embed.write(p * hidden_size + half_dim + d, cos(scaled));
        };
    };
    return kernel;
}

}// namespace luisa::embed_mm
