// Registry Invoke entry point for the INT8-output variant.  The implementation
// is shared with the validated direct-launch kernel; only registration and
// launch dispatch differ.
#define quant_group_matmul_custom_int8 quant_group_matmul_int8
#include "../../common/quant_group_matmul/quant_group_matmul_custom_int8.cpp"
