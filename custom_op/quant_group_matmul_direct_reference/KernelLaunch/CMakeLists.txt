cmake_minimum_required(VERSION 3.16)
project(Ascend_c)

set(RUN_MODE "npu" CACHE STRING "npu/sim")
set(SOC_VERSION "Ascend910B3" CACHE STRING "target SoC")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit")
if(NOT ASCEND_CANN_PACKAGE_PATH)
    message(FATAL_ERROR "Set ASCEND_HOME_PATH or ASCEND_CANN_PACKAGE_PATH")
endif()
if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include")
    include_directories("${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include")
endif()
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(CMAKE_INSTALL_PREFIX STREQUAL "/usr/local")
    set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_LIST_DIR}/out" CACHE PATH "Install path" FORCE)
endif()
if(NOT RUN_MODE MATCHES "^(npu|sim)$")
    message(FATAL_ERROR "Only npu/sim are supported; the obsolete CPU sample was removed")
endif()

# Compile the same source files used by Registry wrappers.
get_filename_component(COMMON_KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../common/quant_group_matmul" ABSOLUTE)
set(KERNEL_FILES
    ${COMMON_KERNEL_DIR}/quant_group_matmul_custom.cpp
    ${COMMON_KERNEL_DIR}/quant_group_matmul_custom_int8.cpp
    ${COMMON_KERNEL_DIR}/vq_fused_quant_gemv_aiv.cpp
)
include(cmake/npu_lib.cmake)
