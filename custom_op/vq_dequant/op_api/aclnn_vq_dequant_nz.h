#ifndef ACLNN_VQ_DEQUANT_NZ_H_
#define ACLNN_VQ_DEQUANT_NZ_H_
#include "aclnn/aclnn_base.h"
#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
ACLNN_API aclnnStatus aclnnVqDequantNzGetWorkspaceSize(
    const aclTensor* indices, const aclTensor* codebook, const aclTensor* output,
    uint64_t* workspaceSize, aclOpExecutor** executor);
ACLNN_API aclnnStatus aclnnVqDequantNz(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
#endif
