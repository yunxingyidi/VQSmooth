// Registry Invoke entry point.  The implementation is shared with the
// validated direct-launch kernel; only the launch mechanism changes.
#define quant_group_matmul_custom quant_group_matmul
#include "../../common/quant_group_matmul/quant_group_matmul_custom.cpp"
