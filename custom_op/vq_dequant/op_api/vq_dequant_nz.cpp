#include "vq_dequant_nz.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(VqDequantNz);

static const aclTensor* VqDequantNzAiCore(const aclTensor* indices,
                                           const aclTensor* codebook,
                                           const aclTensor* output,
                                           aclOpExecutor* executor)
{
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(VqDequantNz,
        OP_INPUT(indices, codebook), OP_OUTPUT(output));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "VqDequantNz launch failed"), return nullptr);
    return output;
}

const aclTensor* VqDequantNz(const aclTensor* indices, const aclTensor* codebook,
                             aclOpExecutor* executor)
{
    const auto& iShape = indices->GetViewShape();
    const auto& cShape = codebook->GetViewShape();
    Shape outShape;
    outShape.AppendDim(iShape.GetDim(0) / 32);
    outShape.AppendDim(cShape.GetDim(1) / 16);
    outShape.AppendDim(16);
    outShape.AppendDim(32);
    auto output = executor->AllocTensor(outShape, DataType::DT_INT8);
    auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK((arch == NpuArch::DAV_2201 || arch == NpuArch::DAV_3510) &&
                 indices->GetDataType() == DataType::DT_UINT8 &&
                 codebook->GetDataType() == DataType::DT_INT8,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "VqDequantNz dtype/platform unsupported"), return nullptr);
    return VqDequantNzAiCore(indices, codebook, output, executor);
}
} // namespace l0op
