/**
 * @file quant_group_matmul_custom_tiling.cpp
 *
 * Copyright (C) 2024. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <cassert>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>

#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "quant_group_matmul_custom_tiling.h"
#include "vq_fused_quant_matmul_tiling.h"

using matmul_tiling::TPosition;
using matmul_tiling::CubeFormat;
using matmul_tiling::DataType;

constexpr uint32_t BEST_BASE_M = 128;
constexpr uint32_t BEST_BASE_K = 128;
constexpr uint32_t BEST_BASE_N = 256;

bool GenerateTiling(QuantGroupMatmulCustomTilingData &gmmTiling)
{
    optiling::TCubeTiling tilingData;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    matmul_tiling::MultiCoreMatmulTiling tilingApi(*ascendcPlatform);
    const uint32_t shapeM = gmmTiling.totalInGroup;
    const uint32_t shapeN = gmmTiling.n;
    const uint32_t shapeK = gmmTiling.k;
    auto getEnv = [](const char *name, uint32_t fallback) {
        const char *value = std::getenv(name);
        return value == nullptr ? fallback
                                : static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
    };
    const uint32_t splitM = std::min(getEnv("QGMM_BASE_M", BEST_BASE_M), shapeM);
    const uint32_t splitN = std::min(getEnv("QGMM_BASE_N", BEST_BASE_N), shapeN);
    const uint32_t splitK = std::min(getEnv("QGMM_BASE_K", BEST_BASE_K), shapeK);
    auto validSplit = [](uint32_t split, uint32_t shape) {
        // A logical dimension smaller than one Cube block is a valid tail;
        // the tiling API pads it internally.  Full-size split knobs must stay
        // 16-aligned.
        return split > 0 && (shape < 16 || (split >= 16 && split % 16 == 0));
    };
    if (!validSplit(splitM, shapeM) || !validSplit(splitN, shapeN) ||
        !validSplit(splitK, shapeK)) {
        std::cerr << "invalid QGMM base tiling" << std::endl;
        return false;
    }

    tilingApi.SetDim(1);
    tilingApi.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8, false);
    tilingApi.SetBType(TPosition::GM, CubeFormat::NZ, DataType::DT_INT8, false);
    tilingApi.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_INT32);
    tilingApi.SetBias(false);

    tilingApi.SetOrgShape(shapeM, shapeN, shapeK);
    tilingApi.SetShape(shapeM, shapeN, shapeK);
    tilingApi.SetFixSplit(splitM, splitN, splitK);

    int64_t res = tilingApi.GetTiling(tilingData);
    if (res == -1) {
        std::cout << "gen tiling failed" << std::endl;
        return false;
    }
    tilingData.set_dbL0C(1);
    const uint32_t stepKa = getEnv("QGMM_STEP_KA", 4);
    const uint32_t stepKb = getEnv("QGMM_STEP_KB", 4);
    const uint32_t depthA1 = getEnv("QGMM_DEPTH_A1", stepKa * 2);
    const uint32_t depthB1 = getEnv("QGMM_DEPTH_B1", stepKb * 2);
    tilingData.set_stepKa(stepKa);
    tilingData.set_stepKb(stepKb);
    tilingData.set_depthA1(depthA1);
    tilingData.set_depthB1(depthB1);
    tilingData.set_stepM(1);
    tilingData.set_stepN(1);
    
    uint32_t tilingSize = tilingData.GetDataSize();
    tilingData.SaveToBuffer(&gmmTiling.mmTilingData, tilingSize);
    return true;
}

bool GenerateVqFusedTiling(VqFusedQuantMatmulTilingData &tiling)
{
    optiling::TCubeTiling cubeTiling;
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    matmul_tiling::MultiCoreMatmulTiling api(*platform);
    auto getSplit = [](const char *name, uint32_t fallback, uint32_t shape) {
        const char *value = std::getenv(name);
        if (value == nullptr) {
            return std::min(fallback, shape);
        }
        const uint32_t requested = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
        if (requested < 16 || requested % 16 != 0) {
            return 0U;
        }
        return std::min(requested, shape);
    };
    // Environment overrides are benchmark/tuning knobs.  Production keeps the
    // validated 128x256x128 split unless a shape-specific winner is selected.
    const bool aicDirect = std::getenv("VQ_FUSED_AIC_DIRECT_DATAFLOW") != nullptr;
    const bool directDataflow =
        std::getenv("VQ_FUSED_DIRECT_DATAFLOW") != nullptr || aicDirect;
    // The direct kernel consumes one small N tile from TSCM at a time.  The
    // stable GM-cache kernel presents the whole per-round coreN to Matmul.
    const bool prefillBNz = (tiling.reserved == 300U || tiling.reserved == 301U) &&
                            tiling.m > 1 &&
                            tiling.tileN % 32U == 0U &&
                            tiling.coreN % 32U == 0U;
    const uint32_t matmulM =
        prefillBNz ? tiling.m : (directDataflow ? tiling.tileN : tiling.coreN);
    const uint32_t matmulN = prefillBNz ? tiling.coreN : tiling.m;
    // Decode assigns roughly 208--224 output channels to each 910B MIX core.
    // One baseM=coreN block lets its existing vector epilogue consume the
    // contiguous [coreN,1] accumulator without falling back to scalar GM IO.
    // The fused prefill B-NZ cache is N-block-major.  Matmul's whole-matrix
    // IterateAll path does not advance a GM B-NZ tensor correctly across a
    // second N tile (the standalone kernel avoids this by SetTensorB on every
    // tile).  Keep the complete per-core N extent in one Cube tile.  The
    // currently validated B-NZ GM output unit is M=16; larger SetSingleShape
    // values expose internal C-tile packing rather than one compact ND tile.
    // M=1 still requires one complete block for its contiguous epilogue.
    // Keep the direct decode C rectangle at the already validated 112 rows.
    // Expanding baseM to ~208 for a single N=4096 launch makes DAV220 Fixpipe
    // use a larger internal destination footprint than the nominal
    // baseM*baseN rectangle and can issue an out-of-range TSCM write.  A core
    // may process two 112-row C rectangles; GetTensorC drains them in order.
    const bool fp16Accumulator = directDataflow || tiling.reserved == 200U;
    const uint32_t defaultSplitM =
        prefillBNz ? 16U : std::min<uint32_t>(112U, matmulM);
    const uint32_t defaultSplitN =
        prefillBNz ? matmulN : BEST_BASE_N;
    // The current B-NZ Matmul template returns one valid 16-row C unit per
    // invocation.  Larger requested baseM values expose only the final unit,
    // so do not permit a tuning override until the tile controller carries an
    // explicit C-layout descriptor.
    const uint32_t splitM = prefillBNz ? 16U :
        getSplit("VQ_FUSED_BASE_M", defaultSplitM, matmulM);
    const uint32_t splitN = getSplit("VQ_FUSED_BASE_N", defaultSplitN, matmulN);
    const uint32_t splitK = getSplit("VQ_FUSED_BASE_K", BEST_BASE_K, tiling.k);
    if (splitM == 0 || splitN == 0 || splitK == 0) {
        return false;
    }

    api.SetDim(1);
    // A = decoded NZ weight [N,K], B = x [M,K] with transpose semantics.
    if (prefillBNz) {
        api.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8, false);
        api.SetBType(TPosition::GM, CubeFormat::NZ, DataType::DT_INT8, false);
    } else {
        api.SetAType(directDataflow ? TPosition::TSCM : TPosition::GM,
                     CubeFormat::NZ, DataType::DT_INT8, false);
        api.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8, true);
    }
    // DAV 220 Matmul does not support a direct L0C->UB result, while its KFC
    // server explicitly supports a local C tensor in L1.  The experimental
    // direct backend therefore uses L0C->TSCM and lets AIV consume that tile
    // from shared L1 without an accumulator GM round trip.
    api.SetCType(aicDirect ? TPosition::VECIN :
                     (directDataflow ? TPosition::TSCM : TPosition::GM),
                 aicDirect ? CubeFormat::NZ : CubeFormat::ND,
                 fp16Accumulator ? DataType::DT_FLOAT16 : DataType::DT_INT32);
    if (fp16Accumulator) {
        api.SetDequantType(matmul_tiling::DequantType::TENSOR);
    }
    api.SetBias(false);
    api.SetOrgShape(matmulM, matmulN, tiling.k);
    api.SetShape(matmulM, matmulN, tiling.k);
    api.SetFixSplit(splitM, splitN, splitK);
    if (api.GetTiling(cubeTiling) == -1) {
        return false;
    }
    // GetTensorC(enSequentialWrite=true) emits one compact baseM x baseN
    // rectangle per Iterate().  Keep the traversal deterministic so the
    // vector epilogue can locate rectangle (weight-N block, token-M block)
    // without duplicating the Matmul scheduler heuristics.
    cubeTiling.set_iterateOrder(0);  // M outer, N inner (A-M then B-N).
    cubeTiling.set_dbL0C(1);
    const uint32_t size = cubeTiling.GetDataSize();
    cubeTiling.SaveToBuffer(&tiling.mmTilingData, size);
    return true;
}
