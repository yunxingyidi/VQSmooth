#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

namespace ops {
static ge::graphStatus InferShape4VqDequant(gert::InferShapeContext* context)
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
    // Prepacked indices=[N,G], codebook=[C,K] -> weight=[N,K]
    output->SetDimNum(2);
    output->SetDim(0, indices->GetDim(0));
    output->SetDim(1, codebook->GetDim(1));
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(VqDequant).InferShape(InferShape4VqDequant);
} // namespace ops
