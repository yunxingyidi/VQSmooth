/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file torch_adapter.cpp
 * @brief PyTorch 适配层 - ACLNN 两段式调用 + PyTorch 算子注册
 *
 * 两段式调用架构：
 *   - 主线程：分配所有内存（输出 tensor + workspace tensor）+ GetWorkspace
 *   - lambda：执行算子，通过 OpCommand 入 queue
 *
 * 内存管理：workspace 内存由 PyTorch tensor 管理（torch::empty），不使用 aclrtMalloc
 *
 * 编译：通过 CMake 构建（见 CMakeLists.txt）
 * 使用：
 *   import torch
 *   torch.ops.load_library("libtorch_adapter.so")
 *   indices = torch.zeros(32, 32, dtype=torch.uint8, device="npu")
 *   codebook = torch.ones(256, 64, dtype=torch.int8, device="npu")
 *   weight = torch.ops.vq_dequant.forward(indices, codebook)
 */

#include <vector>

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>

#include "acl/acl.h"
#include "aclnn_vq_dequant.h"
#include "aclnn_vq_dequant_nz.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#ifndef ACLNN_STATUS_DEFINED
typedef int aclnnStatus;
#define ACLNN_STATUS_DEFINED
#endif

namespace {

// ============================================================================
// PyTorch c10::ScalarType -> CANN aclDataType 映射
// Ref: c10/core/ScalarType.h, acl/acl_base_rt.h
// ============================================================================

aclDataType ScalarTypeToAclDType(c10::ScalarType st) {
    switch (st) {
        case c10::ScalarType::Byte:    return ACL_UINT8;
        case c10::ScalarType::Char:    return ACL_INT8;
        case c10::ScalarType::Int:     return ACL_INT32;
        case c10::ScalarType::Long:    return ACL_INT64;
        case c10::ScalarType::Half:    return ACL_FLOAT16;
        case c10::ScalarType::Float:   return ACL_FLOAT;
        case c10::ScalarType::Double:  return ACL_DOUBLE;
        case c10::ScalarType::Bool:    return ACL_BOOL;
        case c10::ScalarType::BFloat16:return ACL_BF16;
        default: return ACL_DT_UNDEFINED;
    }
}

// ============================================================================
// 辅助函数：从裸指针创建 aclTensor
// ============================================================================

static std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

aclTensor* CreateAclTensor(const void* data_ptr,
                           const std::vector<int64_t>& shape,
                           aclDataType dtype) {
    auto strides = ComputeStrides(shape);
    aclTensor* tensor = aclCreateTensor(
        shape.data(),
        shape.size(),
        dtype,
        strides.data(),
        0,
        ACL_FORMAT_ND,
        shape.data(),
        shape.size(),
        const_cast<void*>(data_ptr)
    );
    return tensor;
}

// ============================================================================
// Workspace 封装（不包含内存指针，内存由 PyTorch tensor 管理）
// ============================================================================

struct OpWorkspace {
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclTensor* indices_acl = nullptr;
    aclTensor* codebook_acl = nullptr;
    aclTensor* output_acl = nullptr;

    ~OpWorkspace() {
        if (indices_acl) { aclDestroyTensor(indices_acl); indices_acl = nullptr; }
        if (codebook_acl) { aclDestroyTensor(codebook_acl); codebook_acl = nullptr; }
        if (output_acl) { aclDestroyTensor(output_acl); output_acl = nullptr; }
        executor = nullptr;
    }
};

OpWorkspace* OpGetWorkspace(const void* indices_ptr,
                            const void* codebook_ptr,
                            void* output_ptr,
                            const std::vector<int64_t>& indices_shape,
                            const std::vector<int64_t>& codebook_shape,
                            const std::vector<int64_t>& output_shape,
                            aclDataType codebook_dtype) {
    auto ws = new OpWorkspace();
    ws->indices_acl = CreateAclTensor(indices_ptr, indices_shape, ACL_UINT8);
    ws->codebook_acl = CreateAclTensor(codebook_ptr, codebook_shape, codebook_dtype);
    ws->output_acl = CreateAclTensor(output_ptr, output_shape, codebook_dtype);

    if (!ws->indices_acl || !ws->codebook_acl || !ws->output_acl) {
        TORCH_CHECK(false, "OpGetWorkspace: CreateAclTensor failed");
        delete ws;
        return nullptr;
    }

    aclnnStatus status = aclnnVqDequantGetWorkspaceSize(
        ws->indices_acl, ws->codebook_acl, ws->output_acl,
        &ws->workspace_size, &ws->executor);

    if (status != ACL_SUCCESS) {
        TORCH_CHECK(false,
                    "OpGetWorkspace: GetWorkspaceSize failed, aclnnStatus=", status,
                    ", indices_shape=", indices_shape,
                    ", codebook_shape=", codebook_shape,
                    ", output_shape=", output_shape,
                    ". Check that the matching vq_dequant tiling library is loaded.");
        delete ws;
        return nullptr;
    }

    return ws;
}

OpWorkspace* OpGetWorkspaceNz(const void* indices_ptr,
                              const void* codebook_ptr,
                              void* output_ptr,
                              const std::vector<int64_t>& indices_shape,
                              const std::vector<int64_t>& codebook_shape,
                              const std::vector<int64_t>& output_shape) {
    auto ws = new OpWorkspace();
    ws->indices_acl = CreateAclTensor(indices_ptr, indices_shape, ACL_UINT8);
    ws->codebook_acl = CreateAclTensor(codebook_ptr, codebook_shape, ACL_INT8);
    ws->output_acl = CreateAclTensor(output_ptr, output_shape, ACL_INT8);

    if (!ws->indices_acl || !ws->codebook_acl || !ws->output_acl) {
        delete ws;
        TORCH_CHECK(false, "OpGetWorkspaceNz: CreateAclTensor failed");
    }

    aclnnStatus status = aclnnVqDequantNzGetWorkspaceSize(
        ws->indices_acl, ws->codebook_acl, ws->output_acl,
        &ws->workspace_size, &ws->executor);
    if (status != ACL_SUCCESS) {
        delete ws;
        TORCH_CHECK(false,
                    "OpGetWorkspaceNz: GetWorkspaceSize failed, aclnnStatus=", status,
                    ", indices_shape=", indices_shape,
                    ", codebook_shape=", codebook_shape,
                    ", output_shape=", output_shape,
                    ". Check that the installed package contains VqDequantNz.");
    }
    return ws;
}

aclnnStatus OpExecute(OpWorkspace* ws, void* workspace_ptr, aclrtStream stream) {
    if (!ws || !ws->executor) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return aclnnVqDequant(workspace_ptr, ws->workspace_size, ws->executor, stream);
}

aclnnStatus OpExecuteNz(OpWorkspace* ws, void* workspace_ptr, aclrtStream stream) {
    if (!ws || !ws->executor) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return aclnnVqDequantNz(workspace_ptr, ws->workspace_size, ws->executor, stream);
}

} // anonymous namespace

// ============================================================================
// Meta 函数：形状推导
// ============================================================================

static torch::Tensor forward_meta(const torch::Tensor& indices, const torch::Tensor& codebook) {
    TORCH_CHECK(indices.dim() == 2 && codebook.dim() == 2, "inputs must be rank 2");
    TORCH_CHECK(indices.scalar_type() == c10::ScalarType::Byte, "indices must be uint8");
    TORCH_CHECK(codebook.scalar_type() == c10::ScalarType::Char ||
                codebook.scalar_type() == c10::ScalarType::BFloat16,
                "codebook must be int8 or bfloat16");
    TORCH_CHECK(indices.size(1) > 0, "G must be positive");
    TORCH_CHECK(codebook.size(0) > 0 && codebook.size(0) <= 256, "C must be in [1,256]");
    TORCH_CHECK(codebook.size(1) % indices.size(1) == 0, "K must be divisible by G");
    return torch::empty({indices.size(0), codebook.size(1)}, codebook.options());
}

static torch::Tensor forward_nz_meta(const torch::Tensor& indices,
                                     const torch::Tensor& codebook) {
    TORCH_CHECK(indices.dim() == 2 && codebook.dim() == 2, "inputs must be rank 2");
    TORCH_CHECK(indices.scalar_type() == c10::ScalarType::Byte, "indices must be uint8");
    TORCH_CHECK(codebook.scalar_type() == c10::ScalarType::Char, "codebook must be int8");
    const auto n = indices.size(0);
    const auto g = indices.size(1);
    const auto k = codebook.size(1);
    TORCH_CHECK(codebook.size(0) == 256 && k == g * 2,
                "forward_nz requires a [256, 2*G] int8 codebook");
    TORCH_CHECK(n > 0 && n % 32 == 0 && k > 0 && k % 16 == 0 && g % 32 == 0,
                "forward_nz requires N%32=0, K%16=0 and G%32=0");
    return torch::empty({n / 32, k / 16, 16, 32}, codebook.options());
}

// ============================================================================
// NPU 实现：方式三 - stream(false) + OpCommand + lambda 入 queue
// ============================================================================

static torch::Tensor forward_npu(const torch::Tensor& indices, const torch::Tensor& codebook) {
    TORCH_CHECK(indices.device() == codebook.device(), "inputs must be on the same NPU");
    auto indices_contig = indices.contiguous();
    auto codebook_contig = codebook.contiguous();
    auto output = forward_meta(indices, codebook);

    OpWorkspace* ws = OpGetWorkspace(
        indices_contig.data_ptr(), codebook_contig.data_ptr(), output.data_ptr(),
        indices_contig.sizes().vec(), codebook_contig.sizes().vec(), output.sizes().vec(),
        ScalarTypeToAclDType(codebook.scalar_type()));

    TORCH_CHECK(ws != nullptr, "OpGetWorkspace returned null (see above for details)");

    torch::Tensor workspace_tensor;
    void* workspace_ptr = nullptr;
    if (ws->workspace_size > 0) {
        workspace_tensor = torch::empty({static_cast<int64_t>(ws->workspace_size)},
                                        torch::dtype(torch::kByte).device(indices.device()));
        workspace_ptr = workspace_tensor.data_ptr();
    }

    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);

    auto acl_call = [ws, workspace_ptr, acl_stream, indices_contig, codebook_contig,
                     workspace_tensor]() -> int {
        aclnnStatus status = OpExecute(ws, workspace_ptr, acl_stream);
        delete ws;
        return status == ACL_SUCCESS ? 0 : 1;
    };

    at_npu::native::OpCommand::RunOpApiV2("ascendc_vq_dequant", acl_call);

    return output;
}

static torch::Tensor forward_nz_npu(const torch::Tensor& indices,
                                    const torch::Tensor& codebook) {
    TORCH_CHECK(indices.device() == codebook.device(), "inputs must be on the same NPU");
    TORCH_CHECK(indices.scalar_type() == c10::ScalarType::Byte, "indices must be uint8");
    TORCH_CHECK(codebook.scalar_type() == c10::ScalarType::Char, "codebook must be int8");
    TORCH_CHECK(indices.dim() == 2 && codebook.dim() == 2, "inputs must be rank 2");
    const auto n = indices.size(0);
    const auto g = indices.size(1);
    const auto k = codebook.size(1);
    TORCH_CHECK(codebook.size(0) == 256 && k == g * 2,
                "forward_nz requires a [256, 2*G] int8 codebook");
    TORCH_CHECK(n > 0 && n % 32 == 0 && k > 0 && k % 16 == 0 && g % 32 == 0,
                "forward_nz requires N%32=0, K%16=0 and G%32=0");

    auto indices_contig = indices.contiguous();
    auto codebook_contig = codebook.contiguous();
    auto output = torch::empty({n / 32, k / 16, 16, 32}, codebook.options());
    OpWorkspace* ws = OpGetWorkspaceNz(
        indices_contig.data_ptr(), codebook_contig.data_ptr(), output.data_ptr(),
        indices_contig.sizes().vec(), codebook_contig.sizes().vec(), output.sizes().vec());
    TORCH_CHECK(ws != nullptr, "OpGetWorkspaceNz returned null");

    torch::Tensor workspace_tensor;
    void* workspace_ptr = nullptr;
    if (ws->workspace_size > 0) {
        workspace_tensor = torch::empty({static_cast<int64_t>(ws->workspace_size)},
                                        torch::dtype(torch::kByte).device(indices.device()));
        workspace_ptr = workspace_tensor.data_ptr();
    }
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);
    auto acl_call = [ws, workspace_ptr, acl_stream, indices_contig, codebook_contig,
                     workspace_tensor]() -> int {
        aclnnStatus status = OpExecuteNz(ws, workspace_ptr, acl_stream);
        delete ws;
        return status == ACL_SUCCESS ? 0 : 1;
    };
    at_npu::native::OpCommand::RunOpApiV2("ascendc_vq_dequant_nz", acl_call);
    return output;
}

// ============================================================================
// PyTorch 算子注册
// ============================================================================

TORCH_LIBRARY_FRAGMENT(vq_dequant, m) {
    m.def("forward(Tensor indices, Tensor codebook) -> Tensor");
    m.def("forward_nz(Tensor indices, Tensor codebook) -> Tensor");
}

TORCH_LIBRARY_IMPL(vq_dequant, Meta, m) {
    m.impl("forward", forward_meta);
    m.impl("forward_nz", forward_nz_meta);
}

TORCH_LIBRARY_IMPL(vq_dequant, PrivateUse1, m) {
    m.impl("forward", forward_npu);
    m.impl("forward_nz", forward_nz_npu);
}
