#ifndef OP_API_INC_LEVEL0_VQ_DEQUANT_NZ_H_
#define OP_API_INC_LEVEL0_VQ_DEQUANT_NZ_H_
#include "opdev/op_executor.h"
namespace l0op {
const aclTensor* VqDequantNz(const aclTensor* indices, const aclTensor* codebook,
                             aclOpExecutor* executor);
}
#endif
