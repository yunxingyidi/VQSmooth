#include "aclnn_vq_dequant_nz.h"
#include "vq_dequant_nz.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"

using namespace op;

static aclnnStatus CheckNzParams(const aclTensor* indices, const aclTensor* codebook,
                                 const aclTensor* output)
{
    CHECK_COND(indices != nullptr && codebook != nullptr && output != nullptr,
               ACLNN_ERR_PARAM_NULLPTR, "input/output is null");
    CHECK_COND(indices->GetDataType() == DataType::DT_UINT8 &&
                   codebook->GetDataType() == DataType::DT_INT8 &&
                   output->GetDataType() == DataType::DT_INT8,
               ACLNN_ERR_PARAM_INVALID, "VqDequantNz requires uint8,int8 -> int8");
    const auto& i = indices->GetViewShape();
    const auto& c = codebook->GetViewShape();
    const auto& o = output->GetViewShape();
    CHECK_COND(i.GetDimNum() == 2 && c.GetDimNum() == 2 && o.GetDimNum() == 4,
               ACLNN_ERR_PARAM_INVALID, "expected ranks 2,2,4");
    const int64_t n = i.GetDim(0);
    const int64_t g = i.GetDim(1);
    const int64_t k = c.GetDim(1);
    CHECK_COND(n > 0 && g > 0 && c.GetDim(0) == 256 && k == g * 2 &&
                   n % 32 == 0 && k % 16 == 0 && g % 32 == 0,
               ACLNN_ERR_PARAM_INVALID,
               "requires C=256,D=2,N%32=0,K%16=0,G%32=0");
    CHECK_COND(o.GetDim(0) == n / 32 && o.GetDim(1) == k / 16 &&
                   o.GetDim(2) == 16 && o.GetDim(3) == 32,
               ACLNN_ERR_PARAM_INVALID, "output must be [N/32,K/16,16,32]");
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnVqDequantNzGetWorkspaceSize(
    const aclTensor* indices, const aclTensor* codebook, const aclTensor* output,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnVqDequantNz, DFX_IN(indices, codebook), DFX_OUT(output));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = CheckNzParams(indices, codebook, output);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    auto indicesContiguous = l0op::Contiguous(indices, uniqueExecutor.get());
    auto codebookContiguous = l0op::Contiguous(codebook, uniqueExecutor.get());
    CHECK_RET(indicesContiguous != nullptr && codebookContiguous != nullptr,
              ACLNN_ERR_INNER_NULLPTR);
    auto result = l0op::VqDequantNz(indicesContiguous, codebookContiguous,
                                    uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto copied = l0op::ViewCopy(result, output, uniqueExecutor.get());
    CHECK_RET(copied != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnVqDequantNz(void* workspace, uint64_t workspaceSize,
                                          aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnVqDequantNz);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
