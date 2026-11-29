#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

namespace ops {
static ge::graphStatus InferShape4VqDequantNz(gert::InferShapeContext* context)
{
    const gert::Shape* indices = context->GetInputShape(0);
    const gert::Shape* codebook = context->GetInputShape(1);
    gert::Shape* output = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, indices);
    OP_CHECK_NULL_WITH_CONTEXT(context, codebook);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);
    if (indices->GetDimNum() != 2 || codebook->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t n = indices->GetDim(0);
    const int64_t k = codebook->GetDim(1);
    if (n <= 0 || k <= 0 || n % 32 != 0 || k % 16 != 0) {
        return ge::GRAPH_FAILED;
    }
    output->SetDimNum(4);
    output->SetDim(0, n / 32);
    output->SetDim(1, k / 16);
    output->SetDim(2, 16);
    output->SetDim(3, 32);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(VqDequantNz).InferShape(InferShape4VqDequantNz);
} // namespace ops
