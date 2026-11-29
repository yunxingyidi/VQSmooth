#include "acl/acl.h"
#include "aclnn_quant_group_matmul.h"
#include "aclnn_quant_group_matmul_int8.h"
#include "aclnn_vq_fused_quant_matmul.h"

#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <memory>
#include <vector>

namespace {

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

aclTensor* MakeTensor(const at::Tensor& tensor, aclDataType dtype,
                      aclFormat format = ACL_FORMAT_ND,
                      const std::vector<int64_t>& view_shape = {}) {
    const auto storage_shape = tensor.sizes().vec();
    const auto logical_shape = view_shape.empty() ? storage_shape : view_shape;
    const auto strides = ContiguousStrides(logical_shape);
    return aclCreateTensor(logical_shape.data(), logical_shape.size(), dtype,
                           strides.data(), 0, format, storage_shape.data(),
                           storage_shape.size(), tensor.data_ptr());
}

struct CallState {
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    std::vector<aclTensor*> tensors;
    ~CallState() {
        for (auto* tensor : tensors) if (tensor != nullptr) aclDestroyTensor(tensor);
    }
    aclTensor* Add(aclTensor* tensor) {
        TORCH_CHECK(tensor != nullptr, "aclCreateTensor failed");
        tensors.push_back(tensor);
        return tensor;
    }
};

at::Tensor AllocateWorkspace(uint64_t size, const at::Tensor& like) {
    if (size == 0) return at::Tensor();
    return at::empty({static_cast<int64_t>(size)}, like.options().dtype(at::kByte));
}

void CheckNpu(const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device().is_privateuseone(), name, " must be on NPU");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

at::Tensor QuantGroupMatmulNpu(const at::Tensor& x, const at::Tensor& weight,
                               const at::Tensor& scale, const at::Tensor& token_scale,
                               int64_t block_dim, int64_t parall_num) {
    CheckNpu(x, "x"); CheckNpu(weight, "weight");
    CheckNpu(scale, "scale"); CheckNpu(token_scale, "token_scale");
    TORCH_CHECK(x.scalar_type() == at::kChar && weight.scalar_type() == at::kChar,
                "x and weight must be int8");
    TORCH_CHECK(scale.scalar_type() == at::kFloat && token_scale.scalar_type() == at::kFloat,
                "scale tensors must be float32");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 4 && scale.dim() == 1 && token_scale.dim() == 1,
                "invalid QuantGroupMatmul ranks");
    const int64_t m = x.size(0), k = x.size(1), n = scale.size(0);
    TORCH_CHECK(weight.size(0) == n / 32 && weight.size(1) == k / 16 &&
                weight.size(2) == 16 && weight.size(3) == 32,
                "invalid FRACTAL_NZ physical shape");
    auto group_list = at::full({1}, m, x.options().dtype(at::kLong));
    auto output = at::empty({m, n}, x.options().dtype(at::kHalf));
    auto state = std::make_shared<CallState>();
    auto* x_acl = state->Add(MakeTensor(x, ACL_INT8));
    auto* w_acl = state->Add(MakeTensor(weight, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {n, k}));
    auto* group_acl = state->Add(MakeTensor(group_list, ACL_INT64));
    auto* scale_acl = state->Add(MakeTensor(scale, ACL_FLOAT));
    auto* token_acl = state->Add(MakeTensor(token_scale, ACL_FLOAT));
    auto* out_acl = state->Add(MakeTensor(output, ACL_FLOAT16));
    auto status = aclnnQuantGroupMatmulGetWorkspaceSize(
        x_acl, w_acl, nullptr, group_acl, scale_acl, token_acl,
        block_dim, parall_num, out_acl, &state->workspace_size, &state->executor);
    TORCH_CHECK(status == ACL_SUCCESS, "aclnnQuantGroupMatmulGetWorkspaceSize failed: ", status);
    auto workspace = AllocateWorkspace(state->workspace_size, x);
    void* workspace_ptr = workspace.defined() ? workspace.data_ptr() : nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto call = [state, workspace, workspace_ptr, stream, x, weight, scale,
                 token_scale, group_list, output]() -> int {
        return aclnnQuantGroupMatmul(workspace_ptr, state->workspace_size,
                                     state->executor, stream) == ACL_SUCCESS ? 0 : 1;
    };
    at_npu::native::OpCommand::RunOpApiV2("vqsmooth_quant_group_matmul", call);
    return output;
}

at::Tensor QuantGroupMatmulInt8Npu(const at::Tensor& x, const at::Tensor& weight,
                                   const at::Tensor& scale, const at::Tensor& token_scale,
                                   int64_t block_dim, int64_t parall_num) {
    CheckNpu(x, "x"); CheckNpu(weight, "weight");
    CheckNpu(scale, "scale"); CheckNpu(token_scale, "token_scale");
    TORCH_CHECK(scale.scalar_type() == at::kBFloat16 && token_scale.scalar_type() == at::kBFloat16,
                "INT8-output scale tensors must be bfloat16");
    const int64_t m = x.size(0), k = x.size(1), n = scale.size(0);
    auto group_list = at::full({1}, m, x.options().dtype(at::kLong));
    auto output = at::empty({m, n}, x.options().dtype(at::kChar));
    auto state = std::make_shared<CallState>();
    auto* x_acl = state->Add(MakeTensor(x, ACL_INT8));
    auto* w_acl = state->Add(MakeTensor(weight, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {n, k}));
    auto* group_acl = state->Add(MakeTensor(group_list, ACL_INT64));
    auto* scale_acl = state->Add(MakeTensor(scale, ACL_BF16));
    auto* token_acl = state->Add(MakeTensor(token_scale, ACL_BF16));
    auto* out_acl = state->Add(MakeTensor(output, ACL_INT8));
    auto status = aclnnQuantGroupMatmulInt8GetWorkspaceSize(
        x_acl, w_acl, nullptr, group_acl, scale_acl, token_acl,
        block_dim, parall_num, out_acl, &state->workspace_size, &state->executor);
    TORCH_CHECK(status == ACL_SUCCESS, "aclnnQuantGroupMatmulInt8GetWorkspaceSize failed: ", status);
    auto workspace = AllocateWorkspace(state->workspace_size, x);
    void* workspace_ptr = workspace.defined() ? workspace.data_ptr() : nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto call = [state, workspace, workspace_ptr, stream, x, weight, scale,
                 token_scale, group_list, output]() -> int {
        return aclnnQuantGroupMatmulInt8(workspace_ptr, state->workspace_size,
                                         state->executor, stream) == ACL_SUCCESS ? 0 : 1;
    };
    at_npu::native::OpCommand::RunOpApiV2("vqsmooth_quant_group_matmul_int8", call);
    return output;
}

at::Tensor VqFusedNpu(const at::Tensor& x, const at::Tensor& indices,
                      const at::Tensor& codebook, const at::Tensor& weight_scale,
                      const at::Tensor& weight_scale_quant,
                      const at::Tensor& token_scale, int64_t block_dim) {
    CheckNpu(x, "x"); CheckNpu(indices, "indices"); CheckNpu(codebook, "codebook");
    CheckNpu(weight_scale, "weight_scale"); CheckNpu(weight_scale_quant, "weight_scale_quant");
    CheckNpu(token_scale, "token_scale");
    TORCH_CHECK(x.dim() == 2 && x.size(0) == 1 && x.size(1) % 256 == 0,
                "Registry fused path requires x=[1,K], K%256=0");
    TORCH_CHECK(indices.dim() == 2 && indices.size(0) % 16 == 0 &&
                x.size(1) == indices.size(1) * 2, "invalid indices shape");
    const int64_t n = indices.size(0);
    auto output = at::empty({1, n}, x.options().dtype(at::kBFloat16));
    auto state = std::make_shared<CallState>();
    auto* x_acl = state->Add(MakeTensor(x, ACL_INT8));
    auto* indices_acl = state->Add(MakeTensor(indices, ACL_UINT8));
    auto* codebook_acl = state->Add(MakeTensor(codebook, ACL_INT8));
    auto* ws_acl = state->Add(MakeTensor(weight_scale, ACL_BF16));
    auto* wsq_acl = state->Add(MakeTensor(weight_scale_quant, ACL_BF16));
    auto* token_acl = state->Add(MakeTensor(token_scale, ACL_BF16));
    auto* out_acl = state->Add(MakeTensor(output, ACL_BF16));
    auto status = aclnnVqFusedQuantMatmulGetWorkspaceSize(
        x_acl, indices_acl, codebook_acl, ws_acl, wsq_acl, token_acl,
        block_dim, out_acl, &state->workspace_size, &state->executor);
    TORCH_CHECK(status == ACL_SUCCESS, "aclnnVqFusedQuantMatmulGetWorkspaceSize failed: ", status);
    auto workspace = AllocateWorkspace(state->workspace_size, x);
    void* workspace_ptr = workspace.defined() ? workspace.data_ptr() : nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto call = [state, workspace, workspace_ptr, stream, x, indices, codebook,
                 weight_scale, weight_scale_quant, token_scale, output]() -> int {
        return aclnnVqFusedQuantMatmul(workspace_ptr, state->workspace_size,
                                       state->executor, stream) == ACL_SUCCESS ? 0 : 1;
    };
    at_npu::native::OpCommand::RunOpApiV2("vqsmooth_vq_fused_quant_matmul", call);
    return output;
}

at::Tensor QgmmMeta(const at::Tensor& x, const at::Tensor&, const at::Tensor& scale,
                    const at::Tensor&, int64_t, int64_t) {
    return at::empty({x.size(0), scale.size(0)}, x.options().dtype(at::kHalf));
}
at::Tensor QgmmInt8Meta(const at::Tensor& x, const at::Tensor&, const at::Tensor& scale,
                        const at::Tensor&, int64_t, int64_t) {
    return at::empty({x.size(0), scale.size(0)}, x.options().dtype(at::kChar));
}
at::Tensor VqFusedMeta(const at::Tensor& x, const at::Tensor& indices,
                       const at::Tensor&, const at::Tensor&, const at::Tensor&,
                       const at::Tensor&, int64_t) {
    return at::empty({x.size(0), indices.size(0)}, x.options().dtype(at::kBFloat16));
}

} // namespace

TORCH_LIBRARY_FRAGMENT(vqsmooth_ops, m) {
    m.def("quant_group_matmul(Tensor x, Tensor weight, Tensor scale, Tensor token_scale, int block_dim=8, int parall_num=4) -> Tensor");
    m.def("quant_group_matmul_int8(Tensor x, Tensor weight, Tensor scale, Tensor token_scale, int block_dim=8, int parall_num=4) -> Tensor");
    m.def("vq_fused_quant_matmul(Tensor x, Tensor indices, Tensor codebook, Tensor weight_scale, Tensor weight_scale_quant, Tensor token_scale, int block_dim=20) -> Tensor");
}
TORCH_LIBRARY_IMPL(vqsmooth_ops, PrivateUse1, m) {
    m.impl("quant_group_matmul", TORCH_FN(QuantGroupMatmulNpu));
    m.impl("quant_group_matmul_int8", TORCH_FN(QuantGroupMatmulInt8Npu));
    m.impl("vq_fused_quant_matmul", TORCH_FN(VqFusedNpu));
}
TORCH_LIBRARY_IMPL(vqsmooth_ops, Meta, m) {
    m.impl("quant_group_matmul", TORCH_FN(QgmmMeta));
    m.impl("quant_group_matmul_int8", TORCH_FN(QgmmInt8Meta));
    m.impl("vq_fused_quant_matmul", TORCH_FN(VqFusedMeta));
}
