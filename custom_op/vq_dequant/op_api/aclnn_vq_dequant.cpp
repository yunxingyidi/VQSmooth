#include "aclnn_vq_dequant.h"
#include "vq_dequant.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"

using namespace op;

static aclnnStatus CheckParams(const aclTensor* indices, const aclTensor* codebook,
                               const aclTensor* output)
{
    CHECK_COND(indices != nullptr && codebook != nullptr && output != nullptr,
               ACLNN_ERR_PARAM_NULLPTR, "input/output is null");
    CHECK_COND(indices->GetDataType() == DataType::DT_UINT8,
               ACLNN_ERR_PARAM_INVALID, "indices must be UINT8");
    CHECK_COND(codebook->GetDataType() == DataType::DT_INT8 ||
                   codebook->GetDataType() == DataType::DT_BF16,
               ACLNN_ERR_PARAM_INVALID, "codebook must be INT8 or BF16");
    CHECK_COND(output->GetDataType() == codebook->GetDataType(),
               ACLNN_ERR_PARAM_INVALID, "output dtype must equal codebook dtype");
    const auto& iShape = indices->GetViewShape();
    const auto& cShape = codebook->GetViewShape();
    const auto& oShape = output->GetViewShape();
    CHECK_COND(iShape.GetDimNum() == 2 && cShape.GetDimNum() == 2 && oShape.GetDimNum() == 2,
               ACLNN_ERR_PARAM_INVALID, "all tensors must be rank 2");
    const int64_t groups = iShape.GetDim(1);
    CHECK_COND(groups > 0 && cShape.GetDim(1) % groups == 0,
               ACLNN_ERR_PARAM_INVALID, "K must be divisible by G");
    CHECK_COND(cShape.GetDim(0) > 0 && cShape.GetDim(0) <= 256,
               ACLNN_ERR_PARAM_INVALID, "codebook size must be in [1,256]");
    CHECK_COND(oShape.GetDim(0) == iShape.GetDim(0) && oShape.GetDim(1) == cShape.GetDim(1),
               ACLNN_ERR_PARAM_INVALID, "output shape must be [N,K]");
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnVqDequantGetWorkspaceSize(
    const aclTensor* indices, const aclTensor* codebook, const aclTensor* output,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnVqDequant, DFX_IN(indices, codebook), DFX_OUT(output));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = CheckParams(indices, codebook, output);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    if (output->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    auto indicesContiguous = l0op::Contiguous(indices, uniqueExecutor.get());
    auto codebookContiguous = l0op::Contiguous(codebook, uniqueExecutor.get());
    CHECK_RET(indicesContiguous != nullptr && codebookContiguous != nullptr,
              ACLNN_ERR_INNER_NULLPTR);
    auto result = l0op::VqDequant(indicesContiguous, codebookContiguous, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto copied = l0op::ViewCopy(result, output, uniqueExecutor.get());
    CHECK_RET(copied != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnVqDequant(void* workspace, uint64_t workspaceSize,
                                        aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnVqDequant);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
