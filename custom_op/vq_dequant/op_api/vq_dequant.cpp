#include "vq_dequant.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(VqDequant);

static bool IsAiCoreSupport(const aclTensor* indices, const aclTensor* codebook)
{
    auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
    return (arch == NpuArch::DAV_2201 || arch == NpuArch::DAV_3510) &&
           indices->GetDataType() == DataType::DT_UINT8 &&
           (codebook->GetDataType() == DataType::DT_INT8 ||
            codebook->GetDataType() == DataType::DT_BF16);
}

static const aclTensor* VqDequantAiCore(const aclTensor* indices, const aclTensor* codebook,
                                        const aclTensor* output, aclOpExecutor* executor)
{
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(VqDequant,
        OP_INPUT(indices, codebook), OP_OUTPUT(output));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "VqDequant launch failed"), return nullptr);
    return output;
}

const aclTensor* VqDequant(const aclTensor* indices, const aclTensor* codebook,
                           aclOpExecutor* executor)
{
    const auto& iShape = indices->GetViewShape();
    const auto& cShape = codebook->GetViewShape();
    Shape outShape;
    outShape.AppendDim(iShape.GetDim(0));
    outShape.AppendDim(cShape.GetDim(1));
    auto output = executor->AllocTensor(outShape, codebook->GetDataType());
    OP_CHECK(IsAiCoreSupport(indices, codebook),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "VqDequant dtype/platform unsupported"), return nullptr);
    return VqDequantAiCore(indices, codebook, output, executor);
}
} // namespace l0op
