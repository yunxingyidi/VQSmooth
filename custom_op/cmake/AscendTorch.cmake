include_guard(GLOBAL)
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "Source CANN set_env.sh before configuring")
endif()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE VQSMOOTH_TORCH_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(Torch REQUIRED HINTS ${VQSMOOTH_TORCH_PREFIX})
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import importlib.util; print(next(iter(importlib.util.find_spec('torch_npu').submodule_search_locations)))"
    OUTPUT_VARIABLE VQSMOOTH_TORCH_NPU_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(VQSMOOTH_CANN_ROOT "$ENV{ASCEND_HOME_PATH}")
separate_arguments(VQSMOOTH_TORCH_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")

function(vqsmooth_torch_target target)
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_compile_options(${target} PRIVATE ${VQSMOOTH_TORCH_FLAGS})
    target_include_directories(${target} PRIVATE ${TORCH_INCLUDE_DIRS}
        ${VQSMOOTH_TORCH_NPU_ROOT}/include ${VQSMOOTH_CANN_ROOT}/include)
    target_link_directories(${target} PRIVATE ${VQSMOOTH_CANN_ROOT}/lib64)
    target_link_libraries(${target} PRIVATE ${TORCH_LIBRARIES}
        ${VQSMOOTH_TORCH_NPU_ROOT}/lib/libtorch_npu.so
        ${VQSMOOTH_CANN_ROOT}/lib64/libascendcl.so)
    set_property(TARGET ${target} APPEND PROPERTY BUILD_RPATH
        "${VQSMOOTH_TORCH_NPU_ROOT}/lib" "${VQSMOOTH_CANN_ROOT}/lib64")
endfunction()

function(vqsmooth_registry_adapter target vendor source)
    set(api_root "${VQSMOOTH_CANN_ROOT}/opp/vendors/${vendor}/op_api")
    if(NOT EXISTS "${api_root}/lib/libcust_opapi.so")
        message(FATAL_ERROR "Install ${vendor} before building its PyTorch adapter")
    endif()
    add_library(${target} SHARED ${source})
    vqsmooth_torch_target(${target})
    target_include_directories(${target} PRIVATE ${api_root}/include)
    target_link_libraries(${target} PRIVATE ${VQSMOOTH_CANN_ROOT}/lib64/libopapi.so
        ${VQSMOOTH_CANN_ROOT}/lib64/libnnopbase.so ${api_root}/lib/libcust_opapi.so)
    set_property(TARGET ${target} APPEND PROPERTY BUILD_RPATH "${api_root}/lib")
endfunction()
