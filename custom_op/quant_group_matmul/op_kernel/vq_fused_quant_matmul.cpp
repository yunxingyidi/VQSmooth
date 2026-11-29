// Registry Invoke entry point for the production decode-only AIV GEMV path.
#define vq_fused_quant_matmul_custom vq_fused_quant_matmul
#include "../../common/quant_group_matmul/vq_fused_quant_gemv_aiv.cpp"
