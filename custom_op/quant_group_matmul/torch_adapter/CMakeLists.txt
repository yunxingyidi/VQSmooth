cmake_minimum_required(VERSION 3.19)
project(quant_group_matmul_torch_adapter LANGUAGES CXX)
include(../../cmake/AscendTorch.cmake)
vqsmooth_registry_adapter(quant_group_matmul_torch_adapter quant_group_matmul_custom torch_adapter.cpp)
