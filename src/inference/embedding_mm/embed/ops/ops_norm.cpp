// embedding_mm engine -- Normalization operator delegates to lc-inference-common.
#include "embedding_mm/embed/ops/ops_norm.h"
#include "inference/common/kernels/dense_ops.h"

namespace luisa::embed_mm {

RMSNormKernel make_rmsnorm_kernel() noexcept {
    return luisa::inference::dsl::make_dense_rmsnorm_kernel();
}

RMSNormNoWeightKernel make_rmsnorm_no_weight_kernel() noexcept {
    return luisa::inference::dsl::make_dense_rmsnorm_no_weight_kernel();
}

L2NormalizeKernel make_l2_normalize_kernel() noexcept {
    return luisa::inference::dsl::make_dense_l2_normalize_kernel();
}

}// namespace luisa::embed_mm
