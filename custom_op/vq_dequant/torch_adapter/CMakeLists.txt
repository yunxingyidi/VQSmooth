cmake_minimum_required(VERSION 3.19)
project(vq_dequant_torch_adapter LANGUAGES CXX)
include(../../cmake/AscendTorch.cmake)
vqsmooth_registry_adapter(torch_adapter vq_dequant_custom torch_adapter.cpp)
