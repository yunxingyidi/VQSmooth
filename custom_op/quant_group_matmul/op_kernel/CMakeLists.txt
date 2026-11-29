npu_op_kernel_sources(ascendc_kernels OP_TYPE QuantGroupMatmul
    KERNEL_DIR . KERNEL_FILE quant_group_matmul.cpp)
npu_op_kernel_sources(ascendc_kernels OP_TYPE QuantGroupMatmulInt8
    KERNEL_DIR . KERNEL_FILE quant_group_matmul_int8.cpp)
npu_op_kernel_sources(ascendc_kernels OP_TYPE VqFusedQuantMatmul
    KERNEL_DIR . KERNEL_FILE vq_fused_quant_matmul.cpp)
npu_op_kernel_library(ascendc_kernels SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR} TILING_LIBRARY cust_optiling)
npu_op_package_add(${package_name} LIBRARY ascendc_kernels)
