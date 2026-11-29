
#include "quant_group_matmul_tiling.h"
#include "register/op_def_registry.h"
#include "../../common/quant_group_matmul/quant_group_matmul_custom_tiling.h"
#include "../../common/quant_group_matmul/quant_group_matmul_custom_tiling.cpp"

#include <algorithm>
#include <cstring>


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  const auto* xShape = context->GetInputShape(0);
  const auto* scaleShape = context->GetInputShape(4);
  if (xShape == nullptr || scaleShape == nullptr ||
      xShape->GetStorageShape().GetDimNum() != 2 ||
      scaleShape->GetStorageShape().GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }
  QuantGroupMatmulCustomTilingData tiling{};
  tiling.coreNum = 8;
  tiling.groupNum = 1;
  tiling.totalInGroup = static_cast<uint32_t>(xShape->GetStorageShape().GetDim(0));
  tiling.k = static_cast<uint32_t>(xShape->GetStorageShape().GetDim(1));
  tiling.n = static_cast<uint32_t>(scaleShape->GetStorageShape().GetDim(0));
  tiling.ubCalSize = 24 * 256;
  tiling.ubRestBytes = 118784U;
  tiling.parallNum = 4;
  if (!GenerateTiling(tiling)) {
    return ge::GRAPH_FAILED;
  }
  context->SetBlockDim(tiling.coreNum);
  auto* raw = context->GetRawTilingData();
  if (raw == nullptr || raw->GetCapacity() < sizeof(tiling)) {
    return ge::GRAPH_FAILED;
  }
  std::memcpy(raw->GetData(), &tiling, sizeof(tiling));
  raw->SetDataSize(sizeof(tiling));
  size_t* workspace = context->GetWorkspaceSizes(1);
  if (workspace == nullptr) {
    return ge::GRAPH_FAILED;
  }
  workspace[0] = static_cast<size_t>(tiling.parallNum) * 256U * 128U * sizeof(int32_t) * tiling.coreNum;

  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus VqFusedTilingFunc(gert::TilingContext* context)
{
  const auto* xShape = context->GetInputShape(0);
  const auto* indicesShape = context->GetInputShape(1);
  const auto* codebookShape = context->GetInputShape(2);
  if (xShape == nullptr || indicesShape == nullptr || codebookShape == nullptr ||
      xShape->GetStorageShape().GetDimNum() != 2 ||
      indicesShape->GetStorageShape().GetDimNum() != 2 ||
      codebookShape->GetStorageShape().GetDimNum() != 2) {
    return ge::GRAPH_FAILED;
  }
  const auto m = xShape->GetStorageShape().GetDim(0);
  const auto k = xShape->GetStorageShape().GetDim(1);
  const auto n = indicesShape->GetStorageShape().GetDim(0);
  const auto groups = indicesShape->GetStorageShape().GetDim(1);
  if (m != 1 || n < 16 || n % 16 != 0 || k <= 0 || k % 256 != 0 ||
      groups <= 0 || k != groups * 2 ||
      codebookShape->GetStorageShape().GetDim(0) != 256 ||
      codebookShape->GetStorageShape().GetDim(1) != k) {
    return ge::GRAPH_FAILED;
  }
  int64_t requestedCores = 20;
  const auto* attrs = context->GetAttrs();
  if (attrs != nullptr) {
    const auto* blockDim = attrs->GetInt(0);
    if (blockDim != nullptr) requestedCores = *blockDim;
  }
  if (requestedCores < 1 || requestedCores > 20) return ge::GRAPH_FAILED;

  VqFusedQuantMatmulTilingData tiling{};
  tiling.m = 1;
  tiling.n = static_cast<uint32_t>(n);
  tiling.k = static_cast<uint32_t>(k);
  tiling.groups = static_cast<uint32_t>(groups);
  tiling.codebookSize = 256;
  tiling.groupWidth = 2;
  const int64_t workers = std::min<int64_t>(2 * requestedCores, n / 16);
  tiling.blockDim = static_cast<uint32_t>(workers);
  context->SetBlockDim(tiling.blockDim);
  context->SetTilingKey(0);
  auto* raw = context->GetRawTilingData();
  if (raw == nullptr || raw->GetCapacity() < sizeof(tiling)) return ge::GRAPH_FAILED;
  std::memcpy(raw->GetData(), &tiling, sizeof(tiling));
  raw->SetDataSize(sizeof(tiling));
  size_t* workspace = context->GetWorkspaceSizes(1);
  if (workspace == nullptr) return ge::GRAPH_FAILED;
  workspace[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    const gert::Shape* scale_shape = context->GetInputShape(4);
    gert::Shape* y_shape = context->GetOutputShape(0);
    if (x1_shape == nullptr || scale_shape == nullptr || y_shape == nullptr ||
        x1_shape->GetDimNum() != 2 || scale_shape->GetDimNum() != 1) {
        return GRAPH_FAILED;
    }
    y_shape->SetDimNum(2);
    y_shape->SetDim(0, x1_shape->GetDim(0));
    y_shape->SetDim(1, scale_shape->GetDim(0));
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
context->SetOutputDataType(0, ge::DT_FLOAT16);
return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferShapeInt8(gert::InferShapeContext* context)
{
    return InferShape(context);
}
static ge::graphStatus InferDataTypeInt8(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT8);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferShapeVqFused(gert::InferShapeContext* context)
{
    const gert::Shape* x = context->GetInputShape(0);
    const gert::Shape* indices = context->GetInputShape(1);
    gert::Shape* y = context->GetOutputShape(0);
    if (x == nullptr || indices == nullptr || y == nullptr ||
        x->GetDimNum() != 2 || indices->GetDimNum() != 2) return GRAPH_FAILED;
    y->SetDimNum(2);
    y->SetDim(0, x->GetDim(0));
    y->SetDim(1, indices->GetDim(0));
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataTypeVqFused(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class QuantGroupMatmul : public OpDef {
public:
    explicit QuantGroupMatmul(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_FRACTAL_NZ})
            .UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ});
        this->Input("bias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("group_list")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("per_token_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("block_dim").AttrType(OPTIONAL).Int(8);
        this->Attr("parall_num").AttrType(OPTIONAL).Int(4);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(QuantGroupMatmul);

class QuantGroupMatmulInt8 : public OpDef {
public:
    explicit QuantGroupMatmulInt8(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_INT8}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_INT8}).Format({ge::FORMAT_FRACTAL_NZ})
            .UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ});
        this->Input("bias").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("group_list").ParamType(REQUIRED)
            .DataType({ge::DT_INT64}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("scale").ParamType(REQUIRED)
            .DataType({ge::DT_BF16}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("per_token_scale").ParamType(REQUIRED)
            .DataType({ge::DT_BF16}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_INT8}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("block_dim").AttrType(OPTIONAL).Int(8);
        this->Attr("parall_num").AttrType(OPTIONAL).Int(4);
        this->SetInferShape(ge::InferShapeInt8).SetInferDataType(ge::InferDataTypeInt8);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(QuantGroupMatmulInt8);

class VqFusedQuantMatmul : public OpDef {
public:
    explicit VqFusedQuantMatmul(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("indices").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("codebook").ParamType(REQUIRED).DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight_scale").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight_scale_quant").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("per_token_scale").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("block_dim").AttrType(OPTIONAL).Int(20);
        this->SetInferShape(ge::InferShapeVqFused)
            .SetInferDataType(ge::InferDataTypeVqFused);
        this->AICore().SetTiling(optiling::VqFusedTilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(VqFusedQuantMatmul);
}
