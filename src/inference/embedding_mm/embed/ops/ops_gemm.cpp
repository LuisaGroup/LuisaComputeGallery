// embedding_mm engine -- GEMM operator delegates to lc-inference-common.
#include "embedding_mm/embed/ops/ops_gemm.h"
#include "inference/common/kernels/dense_ops.h"

namespace luisa::embed_mm {

GemmKernel make_gemm_kernel() noexcept {
    return luisa::inference::dsl::make_gemm_kn_kernel();
}

GemmBiasKernel make_gemm_bias_kernel() noexcept {
    return luisa::inference::dsl::make_gemm_kn_bias_kernel();
}

}// namespace luisa::embed_mm
