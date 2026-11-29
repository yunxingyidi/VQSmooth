#include "kernel_operator.h"
#include "vq_fused_quant_matmul_tiling.h"

using namespace AscendC;

// Decode-only (M=1) zero-intermediate-GM backend for dav-c220.
//
// The arch22 public programming model cannot transfer an AIV-produced UB
// weight tile directly into an AIC-owned L1 tensor.  Instead of materializing
// decoded weights in GM, this kernel performs VQ gather and GEMV on AIV.  The
// decoded weight tile and FP32 accumulator remain in UB; only final BF16 Y is
// written to GM.
namespace {
constexpr uint32_t K_TILE = 256;
constexpr uint32_t G_TILE = K_TILE / 2;
constexpr uint32_t N_TILE = 16;
constexpr uint32_t N_BLOCK = 16;
constexpr uint32_t CODEBOOK_ROWS = 256;
#ifdef VQ_FUSED_DEFER_ACC
constexpr uint32_t DEFER_LANES = 8;
#endif

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

__aicore__ inline void CopyTiling(VqFusedQuantMatmulTilingData* dst, GM_ADDR tilingGm)
{
    uint32_t* local = reinterpret_cast<uint32_t*>(dst);
    auto global = reinterpret_cast<__gm__ uint32_t*>(tilingGm);
    for (uint32_t i = 0; i < sizeof(VqFusedQuantMatmulTilingData) / sizeof(uint32_t); ++i) {
        local[i] = global[i];
    }
}

#ifdef VQ_FUSED_DEFER_ACC
// Cross-K vector accumulation for one 16-channel N tile, factored out and
// forced noinline so the vector backend compiles it in isolation (like the
// passing standalone MRE) rather than inside the >400-line kernel body where
// cross-K vector accumulation miscompiles.  Leaves the 16 reduced dot products
// in reduceWork[0..15]; the caller performs the scalar store into accumulator.
__attribute__((noinline)) __aicore__ void VqDeferComputeTile(
    const GlobalTensor<int8_t>& codebookGm, const GlobalTensor<int8_t>& xGm,
    const GlobalTensor<uint8_t>& indexGm,
    const LocalTensor<int8_t>& codebookLocal, const LocalTensor<int8_t>& xI8,
    const LocalTensor<half>& xHalf, const LocalTensor<float>& xFloat,
    const LocalTensor<uint8_t>& indexLocal, const LocalTensor<half>& indexHalf,
    const LocalTensor<uint32_t>& offsets, const LocalTensor<int32_t>& offsetsI32,
    const LocalTensor<int8_t>& weightI8, const LocalTensor<half>& weightHalf,
    const LocalTensor<float>& weightFloat, const LocalTensor<float>& product,
    const LocalTensor<int32_t>& groupOffset, const LocalTensor<float>& accFold,
    const LocalTensor<float>& reduceWork,
    uint32_t k, uint32_t groups, uint32_t nBegin, uint32_t nOff)
{
    constexpr uint32_t curN = N_TILE;
    Duplicate(accFold, 0.0f, N_TILE * DEFER_LANES);
    PipeBarrier<PIPE_V>();
    for (uint32_t kBegin = 0; kBegin < k; kBegin += K_TILE) {
        DataCopyExtParams cbParams{static_cast<uint16_t>(CODEBOOK_ROWS), K_TILE,
                                   k - K_TILE, 0, 0};
        DataCopyPad(codebookLocal, codebookGm[kBegin], cbParams, {false, 0, 0, 0});
        DataCopy(xI8, xGm[kBegin], K_TILE);
        event_t dMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(dMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(dMte2ToV);
        Cast(xHalf, xI8, RoundMode::CAST_NONE, K_TILE);
        PipeBarrier<PIPE_V>();
        Cast(xFloat, xHalf, RoundMode::CAST_NONE, K_TILE);
        PipeBarrier<PIPE_V>();

        const uint32_t gBegin = kBegin / 2;
        DataCopyExtParams idxParams{static_cast<uint16_t>(curN), G_TILE,
                                    groups - G_TILE, 0, 0};
        DataCopyPad(indexLocal, indexGm[(nBegin + nOff) * groups + gBegin],
                    idxParams, {false, 0, 0, 0});
        event_t dIdxMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(dIdxMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(dIdxMte2ToV);
        const uint32_t pairs = curN * G_TILE;
        Cast(indexHalf, indexLocal, RoundMode::CAST_NONE, pairs);
        PipeBarrier<PIPE_V>();
        Cast(offsetsI32, indexHalf, RoundMode::CAST_RINT, pairs);
        PipeBarrier<PIPE_V>();
        ShiftLeft(offsetsI32, offsetsI32, 8, pairs);
        PipeBarrier<PIPE_V>();
        Add(offsetsI32, offsetsI32, groupOffset, pairs);
        PipeBarrier<PIPE_V>();
        Gather(weightI8.ReinterpretCast<int16_t>(), codebookLocal.ReinterpretCast<int16_t>(),
               offsets, 0U, pairs);
        PipeBarrier<PIPE_V>();
        Cast(weightHalf, weightI8, RoundMode::CAST_NONE, curN * K_TILE);
        PipeBarrier<PIPE_V>();
        Cast(weightFloat, weightHalf, RoundMode::CAST_NONE, curN * K_TILE);
        PipeBarrier<PIPE_V>();

        BinaryRepeatParams mulParams;
        mulParams.dstBlkStride = 1;
        mulParams.src0BlkStride = 1;
        mulParams.src1BlkStride = 1;
        mulParams.dstRepStride = K_TILE * sizeof(float) / 32;
        mulParams.src0RepStride = mulParams.dstRepStride;
        mulParams.src1RepStride = 0;
        for (uint32_t chunk = 0; chunk < K_TILE; chunk += 64) {
            Mul(product[chunk], weightFloat[chunk], xFloat[chunk], 64,
                static_cast<uint8_t>(curN), mulParams);
        }
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams foldParams;
        foldParams.dstBlkStride = 1;
        foldParams.src0BlkStride = 1;
        foldParams.src1BlkStride = 1;
        foldParams.dstRepStride = K_TILE * sizeof(float) / 32;
        foldParams.src0RepStride = foldParams.dstRepStride;
        foldParams.src1RepStride = foldParams.dstRepStride;
        Add(product, product, product[64], 64, curN, foldParams);
        PipeBarrier<PIPE_V>();
        Add(product, product, product[128], 64, curN, foldParams);
        PipeBarrier<PIPE_V>();
        Add(product, product, product[192], 64, curN, foldParams);
        PipeBarrier<PIPE_V>();
        Add(product, product, product[32], 32, curN, foldParams);
        PipeBarrier<PIPE_V>();
        Add(product, product, product[16], 16, curN, foldParams);
        PipeBarrier<PIPE_V>();
        Add(product, product, product[8], 8, curN, foldParams);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams accParams;
        accParams.dstBlkStride = 1;
        accParams.src0BlkStride = 1;
        accParams.src1BlkStride = 1;
        accParams.dstRepStride = DEFER_LANES * sizeof(float) / 32;
        accParams.src0RepStride = accParams.dstRepStride;
        accParams.src1RepStride = K_TILE * sizeof(float) / 32;
        Add(accFold, accFold, product, DEFER_LANES, curN, accParams);
        PipeBarrier<PIPE_V>();
    }
    WholeReduceSum<float, false>(reduceWork, accFold, DEFER_LANES,
                                 static_cast<uint8_t>(curN), 1, 1,
                                 DEFER_LANES * sizeof(float) / 32);
    PipeBarrier<PIPE_V>();
}
#endif // VQ_FUSED_DEFER_ACC
} // namespace

extern "C" __global__ __aicore__ void vq_fused_quant_matmul_custom(
    GM_ADDR x, GM_ADDR indices, GM_ADDR codebook, GM_ADDR weightScale,
    GM_ADDR weightScaleQuant, GM_ADDR perTokenScale, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tilingGm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    VqFusedQuantMatmulTilingData tiling;
    CopyTiling(&tiling, tilingGm);
    if (tiling.m != 1 || tiling.groupWidth != 2 || tiling.k % K_TILE != 0 ||
        tiling.n % N_BLOCK != 0) {
        return;
    }

    const uint32_t worker = GetBlockIdx();
    const uint32_t workers = tiling.blockDim;
    if (worker >= workers) {
        return;
    }
    const uint32_t nBlocks = tiling.n / N_BLOCK;
    const uint32_t blockBegin = nBlocks * worker / workers;
    const uint32_t blockEnd = nBlocks * (worker + 1) / workers;
    const uint32_t nBegin = blockBegin * N_BLOCK;
    const uint32_t nCount = (blockEnd - blockBegin) * N_BLOCK;
    if (nCount == 0) {
        return;
    }

    GlobalTensor<int8_t> xGm;
    GlobalTensor<uint8_t> indexGm;
    GlobalTensor<int8_t> codebookGm;
    GlobalTensor<bfloat16_t> weightScaleGm;
    GlobalTensor<bfloat16_t> tokenScaleGm;
    GlobalTensor<bfloat16_t> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), tiling.k);
    indexGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(indices),
                            tiling.n * tiling.groups);
    codebookGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codebook),
                               CODEBOOK_ROWS * tiling.k);
    weightScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weightScale), tiling.n);
    tokenScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(perTokenScale), 1);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y), tiling.n);

    TPipe pipe;
    TBuf<TPosition::VECCALC> codebookBuf, indexBuf, indexHalfBuf, offsetBuf;
    TBuf<TPosition::VECCALC> weightI8Buf, weightHalfBuf, weightFloatBuf;
    TBuf<TPosition::VECCALC> xI8Buf, xHalfBuf, xFloatBuf, productBuf;
    TBuf<TPosition::VECCALC> groupOffsetBuf, reduceWorkBuf, accumulatorBuf;
#ifdef VQ_FUSED_DEFER_ACC
    // Deferred-reduction path.  The cross-K vector accumulation for one N tile
    // is factored into the noinline helper VqDeferComputeTile (see above) so it
    // is compiled in isolation, like the passing standalone MRE, to sidestep
    // the large-function codegen defect.  Only the final scalar store uses nOff.
    TBuf<TPosition::VECCALC> accFoldBuf;
#endif
#ifdef VQ_FUSED_VECTOR_ACC
    TBuf<TPosition::VECCALC> reduceOffsetBuf, gatheredBuf, gatheredStageBuf, accumulatorAltBuf;
    TQue<TPosition::VECOUT, 1> gatheredQueue;
#endif
    TBuf<TPosition::VECCALC> scaleBf16Buf, scaleFloatBuf, outputBuf;
    pipe.InitBuffer(codebookBuf, CODEBOOK_ROWS * K_TILE);
    pipe.InitBuffer(indexBuf, N_TILE * G_TILE);
    pipe.InitBuffer(indexHalfBuf, N_TILE * G_TILE * sizeof(half));
    pipe.InitBuffer(offsetBuf, N_TILE * G_TILE * sizeof(uint32_t));
    pipe.InitBuffer(weightI8Buf, N_TILE * K_TILE);
    pipe.InitBuffer(weightHalfBuf, N_TILE * K_TILE * sizeof(half));
    pipe.InitBuffer(weightFloatBuf, N_TILE * K_TILE * sizeof(float));
    pipe.InitBuffer(xI8Buf, K_TILE);
    pipe.InitBuffer(xHalfBuf, K_TILE * sizeof(half));
    pipe.InitBuffer(xFloatBuf, K_TILE * sizeof(float));
    pipe.InitBuffer(productBuf, N_TILE * K_TILE * sizeof(float));
    // Materialize one complete N tile of gather offsets once.  A flat vector
    // Add can then serve every K/N tile without issuing curN scalar-row Adds.
    pipe.InitBuffer(groupOffsetBuf, N_TILE * G_TILE * sizeof(int32_t));
#ifdef VQ_FUSED_VECTOR_ACC
    pipe.InitBuffer(reduceWorkBuf, N_TILE * 8 * sizeof(float));
    pipe.InitBuffer(reduceOffsetBuf, N_TILE * sizeof(uint32_t));
    pipe.InitBuffer(gatheredBuf, N_TILE * sizeof(float));
    pipe.InitBuffer(gatheredStageBuf, N_TILE * sizeof(float));
    pipe.InitBuffer(gatheredQueue, 1, N_TILE * sizeof(float));
#else
    pipe.InitBuffer(reduceWorkBuf, N_TILE * sizeof(float));
#endif
    pipe.InitBuffer(accumulatorBuf, nCount * sizeof(float));
#ifdef VQ_FUSED_DEFER_ACC
    // Base-0 [16,8] tile accumulator, reused per N tile (never nOff-indexed).
    pipe.InitBuffer(accFoldBuf, N_TILE * DEFER_LANES * sizeof(float));
#endif
#ifdef VQ_FUSED_VECTOR_ACC
    pipe.InitBuffer(accumulatorAltBuf, nCount * sizeof(float));
#endif
    pipe.InitBuffer(scaleBf16Buf, (nCount + 16) * sizeof(bfloat16_t));
    pipe.InitBuffer(scaleFloatBuf, (nCount + 8) * sizeof(float));
    pipe.InitBuffer(outputBuf, nCount * sizeof(bfloat16_t));

    auto codebookLocal = codebookBuf.Get<int8_t>();
    auto indexLocal = indexBuf.Get<uint8_t>();
    auto indexHalf = indexHalfBuf.Get<half>();
    auto offsets = offsetBuf.Get<uint32_t>();
    auto offsetsI32 = offsets.ReinterpretCast<int32_t>();
    auto weightI8 = weightI8Buf.Get<int8_t>();
    auto weightHalf = weightHalfBuf.Get<half>();
    auto weightFloat = weightFloatBuf.Get<float>();
    auto xI8 = xI8Buf.Get<int8_t>();
    auto xHalf = xHalfBuf.Get<half>();
    auto xFloat = xFloatBuf.Get<float>();
    auto product = productBuf.Get<float>();
    auto groupOffset = groupOffsetBuf.Get<int32_t>();
    auto reduceWork = reduceWorkBuf.Get<float>();
#ifdef VQ_FUSED_VECTOR_ACC
    auto reduceOffsets = reduceOffsetBuf.Get<uint32_t>();
    auto gathered = gatheredBuf.Get<float>();
    auto gatheredStage = gatheredStageBuf.Get<float>();
#endif
    auto accumulator = accumulatorBuf.Get<float>();
#ifdef VQ_FUSED_DEFER_ACC
    auto accFold = accFoldBuf.Get<float>();
#endif
#ifdef VQ_FUSED_VECTOR_ACC
    auto accumulatorAlt = accumulatorAltBuf.Get<float>();
#endif
    auto scaleBf16 = scaleBf16Buf.Get<bfloat16_t>();
    auto scaleFloat = scaleFloatBuf.Get<float>();
    auto output = outputBuf.Get<bfloat16_t>();

    Duplicate(accumulator, 0.0f, nCount);
#ifdef VQ_FUSED_VECTOR_ACC
    PipeBarrier<PIPE_V>();
#endif
    for (uint32_t row = 0; row < N_TILE; ++row) {
#ifdef VQ_FUSED_VECTOR_ACC
        reduceOffsets.SetValue(row, row * 8 * sizeof(float));
#endif
        for (uint32_t g = 0; g < G_TILE; ++g) {
            groupOffset.SetValue(row * G_TILE + g, static_cast<int32_t>(g * 2));
        }
    }
    event_t initScalarToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(initScalarToV);
    WaitFlag<HardEvent::S_V>(initScalarToV);

#ifdef VQ_FUSED_VECTOR_ACC
    if (tiling.reserved == 6U || tiling.reserved == 7U) {
        // Pure accumulator-address probe.  Every 16-channel tile receives a
        // distinct constant, making an ignored or incorrectly scaled
        // LocalTensor FP32 slice offset immediately visible in the output.
        for (uint32_t nOff = 0; nOff < nCount; nOff += N_TILE) {
            const float marker = ((nOff / N_TILE) & 1U) == 0U ? 1.0f : 2.0f;
            if (tiling.reserved == 6U) {
                Duplicate(accumulatorAlt[nOff], marker, N_TILE);
            } else {
                for (uint32_t lane = 0; lane < N_TILE; ++lane) {
                    accumulatorAlt.SetValue(nOff + lane, marker);
                }
            }
        }
        if (tiling.reserved == 6U) {
            PipeBarrier<PIPE_V>();
        } else {
            event_t scalarToV =
                static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(scalarToV);
            WaitFlag<HardEvent::S_V>(scalarToV);
        }
        Cast(output, accumulatorAlt, RoundMode::CAST_RINT, nCount);
        event_t probeVToMte3 =
            static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(probeVToMte3);
        WaitFlag<HardEvent::V_MTE3>(probeVToMte3);
        DataCopy(yGm[nBegin], output, nCount);
        return;
    }
#endif

#ifdef VQ_FUSED_DEFER_ACC
    // N-outer / K-inner deferred reduction.  The persistent accumulation lives
    // in a base-0 [16,8] tile (accFold) that is never indexed by the runtime
    // loop offset -- the address form that the c220 vector backend miscompiles
    // in this function (proven: nOff-indexed vector writes fail identically to
    // VECTOR_ACC regardless of source).  Only the final per-tile store into the
    // accumulator uses nOff, and it is a scalar SetValue, matching production.
    // Cost: the codebook tile is reloaded per N tile; it is <=1 MB and shared
    // across workers, so it is served from L2.
    for (uint32_t nOff = 0; nOff < nCount; nOff += N_TILE) {
        constexpr uint32_t curN = N_TILE;
        // The whole cross-K accumulation for this N tile is done inside the
        // noinline helper so the vector backend compiles it in isolation.
        VqDeferComputeTile(codebookGm, xGm, indexGm, codebookLocal, xI8, xHalf,
                           xFloat, indexLocal, indexHalf, offsets, offsetsI32,
                           weightI8, weightHalf, weightFloat, product,
                           groupOffset, accFold, reduceWork, tiling.k,
                           tiling.groups, nBegin, nOff);
        // reduceWork[0..15] now holds the 16 dot products; scalar-store at nOff.
        event_t dRedVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(dRedVToS);
        WaitFlag<HardEvent::V_S>(dRedVToS);
        for (uint32_t row = 0; row < curN; ++row) {
            accumulator.SetValue(nOff + row, reduceWork.GetValue(row));
        }
        event_t dStoreSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(dStoreSToV);
        WaitFlag<HardEvent::S_V>(dStoreSToV);
    }
#else
    for (uint32_t kBegin = 0; kBegin < tiling.k; kBegin += K_TILE) {
        DataCopyExtParams cbParams{static_cast<uint16_t>(CODEBOOK_ROWS), K_TILE,
                                   tiling.k - K_TILE, 0, 0};
        DataCopyPad(codebookLocal, codebookGm[kBegin], cbParams, {false, 0, 0, 0});
        DataCopy(xI8, xGm[kBegin], K_TILE);
        event_t mte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(mte2ToV);
        WaitFlag<HardEvent::MTE2_V>(mte2ToV);
        Cast(xHalf, xI8, RoundMode::CAST_NONE, K_TILE);
        PipeBarrier<PIPE_V>();
        Cast(xFloat, xHalf, RoundMode::CAST_NONE, K_TILE);
        PipeBarrier<PIPE_V>();

        const uint32_t gBegin = kBegin / 2;
        for (uint32_t nOff = 0; nOff < nCount; nOff += N_TILE) {
            // nBegin/nCount are partitioned in 16-channel blocks, hence every
            // tile here is full.  Keeping this value compile-time constant is
            // important: the dav-c220 vector backend generates a different
            // address/repeat sequence for the runtime-length Add overload.
            constexpr uint32_t curN = N_TILE;
            DataCopyExtParams idxParams{static_cast<uint16_t>(curN), G_TILE,
                                        tiling.groups - G_TILE, 0, 0};
            DataCopyPad(indexLocal, indexGm[(nBegin + nOff) * tiling.groups + gBegin],
                        idxParams, {false, 0, 0, 0});
            event_t idxMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(idxMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(idxMte2ToV);
            const uint32_t pairs = curN * G_TILE;
            Cast(indexHalf, indexLocal, RoundMode::CAST_NONE, pairs);
            PipeBarrier<PIPE_V>();
            Cast(offsetsI32, indexHalf, RoundMode::CAST_RINT, pairs);
            PipeBarrier<PIPE_V>();
            ShiftLeft(offsetsI32, offsetsI32, 8, pairs);
            PipeBarrier<PIPE_V>();
            Add(offsetsI32, offsetsI32, groupOffset, pairs);
            PipeBarrier<PIPE_V>();
            Gather(weightI8.ReinterpretCast<int16_t>(), codebookLocal.ReinterpretCast<int16_t>(),
                   offsets, 0U, pairs);
            PipeBarrier<PIPE_V>();
            Cast(weightHalf, weightI8, RoundMode::CAST_NONE, curN * K_TILE);
            PipeBarrier<PIPE_V>();
            Cast(weightFloat, weightHalf, RoundMode::CAST_NONE, curN * K_TILE);
            PipeBarrier<PIPE_V>();

            BinaryRepeatParams mulParams;
            mulParams.dstBlkStride = 1;
            mulParams.src0BlkStride = 1;
            mulParams.src1BlkStride = 1;
            mulParams.dstRepStride = K_TILE * sizeof(float) / 32;
            mulParams.src0RepStride = mulParams.dstRepStride;
            mulParams.src1RepStride = 0;
            for (uint32_t chunk = 0; chunk < K_TILE; chunk += 64) {
                Mul(product[chunk], weightFloat[chunk], xFloat[chunk], 64,
                    static_cast<uint8_t>(curN), mulParams);
            }
            PipeBarrier<PIPE_V>();
            // Fold each 256-element row into its first 64 elements with three
            // strided vector Adds, then reduce all rows in one instruction.
            // This replaces curN generic ReduceSum calls (and their internal
            // workspace/barriers) per K tile.
            BinaryRepeatParams foldParams;
            foldParams.dstBlkStride = 1;
            foldParams.src0BlkStride = 1;
            foldParams.src1BlkStride = 1;
            foldParams.dstRepStride = K_TILE * sizeof(float) / 32;
            foldParams.src0RepStride = foldParams.dstRepStride;
            foldParams.src1RepStride = foldParams.dstRepStride;
            Add(product, product, product[64], 64, static_cast<uint8_t>(curN), foldParams);
            PipeBarrier<PIPE_V>();
            Add(product, product, product[128], 64, static_cast<uint8_t>(curN), foldParams);
            PipeBarrier<PIPE_V>();
            Add(product, product, product[192], 64, static_cast<uint8_t>(curN), foldParams);
            PipeBarrier<PIPE_V>();
#ifdef VQ_FUSED_VECTOR_ACC
            Add(product, product, product[32], 32, N_TILE, foldParams);
            PipeBarrier<PIPE_V>();
            Add(product, product, product[16], 16, N_TILE, foldParams);
            PipeBarrier<PIPE_V>();
            Add(product, product, product[8], 8, N_TILE, foldParams);
            PipeBarrier<PIPE_V>();
            BlockReduceSum<float>(reduceWork, product, N_TILE, 8, 1, 1,
                                  K_TILE * sizeof(float) / 32);
            PipeBarrier<PIPE_V>();
            Gather(gathered, reduceWork, reduceOffsets, 0U, N_TILE);
            event_t gatherVToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_V));
            SetFlag<HardEvent::V_V>(gatherVToV);
            WaitFlag<HardEvent::V_V>(gatherVToV);
            if (tiling.reserved == 5U && kBegin == 0U) {
                // Diagnostic: let the queue runtime establish the producer /
                // consumer dependency instead of manually selecting a hard
                // event.  The copy itself is a vector operation so it also
                // avoids relying on the UB-to-UB MTE3 layout semantics.
                auto queued = gatheredQueue.AllocTensor<float>();
                Adds(queued, gathered, 0.0f, N_TILE);
                gatheredQueue.EnQue(queued);
                auto staged = gatheredQueue.DeQue<float>();
                Cast(output[nOff], staged, RoundMode::CAST_RINT, N_TILE);
                gatheredQueue.FreeTensor(staged);
                event_t debugVToMte3 =
                    static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
                SetFlag<HardEvent::V_MTE3>(debugVToMte3);
                WaitFlag<HardEvent::V_MTE3>(debugVToMte3);
                DataCopy(yGm[nBegin + nOff], output[nOff], N_TILE);
            }
            if (tiling.reserved == 4U && kBegin == 0U) {
                event_t gatherVToMte3 =
                    static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
                SetFlag<HardEvent::V_MTE3>(gatherVToMte3);
                WaitFlag<HardEvent::V_MTE3>(gatherVToMte3);
                DataCopy(gatheredStage, gathered, N_TILE);
                event_t stageMte3ToV =
                    static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
                SetFlag<HardEvent::MTE3_V>(stageMte3ToV);
                WaitFlag<HardEvent::MTE3_V>(stageMte3ToV);
                Cast(output[nOff], gatheredStage, RoundMode::CAST_RINT, N_TILE);
                event_t debugVToMte3 =
                    static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
                SetFlag<HardEvent::V_MTE3>(debugVToMte3);
                WaitFlag<HardEvent::V_MTE3>(debugVToMte3);
                DataCopy(yGm[nBegin + nOff], output[nOff], N_TILE);
            }
            if (tiling.reserved == 1U && kBegin == 0U) {
                Cast(output[nOff], gathered, RoundMode::CAST_RINT, N_TILE);
                event_t debugVToMte3 =
                    static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
                SetFlag<HardEvent::V_MTE3>(debugVToMte3);
                WaitFlag<HardEvent::V_MTE3>(debugVToMte3);
                DataCopy(yGm[nBegin + nOff], output[nOff], N_TILE);
            }
            if (tiling.reserved == 3U && kBegin == 0U) {
                event_t gatherVToS =
                    static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
                SetFlag<HardEvent::V_S>(gatherVToS);
                WaitFlag<HardEvent::V_S>(gatherVToS);
                for (uint32_t row = 0; row < N_TILE; ++row) {
                    accumulator.SetValue(nOff + row, gathered.GetValue(row));
                }
            } else {
                auto queued = gatheredQueue.AllocTensor<float>();
                Adds(queued, gathered, 0.0f, N_TILE);
                gatheredQueue.EnQue(queued);
                auto staged = gatheredQueue.DeQue<float>();
                // Spell FP32 slices through an explicit byte address.  This
                // prevents the compiler from combining a dynamic queue source
                // and an element-offset TBuf destination into a bad address.
                auto accDst = accumulator.ReinterpretCast<uint8_t>()
                                  [nOff * sizeof(float)].ReinterpretCast<float>();
                auto accAltDst = accumulatorAlt.ReinterpretCast<uint8_t>()
                                     [nOff * sizeof(float)].ReinterpretCast<float>();
                // Ping-pong avoids an in-place read/write dependency.  Both
                // the vector length and slice width remain compile-time 16.
                if (kBegin == 0U) {
                    // Do not feed the Duplicate-initialized accumulator into
                    // an Add on the first K tile.  Besides being redundant,
                    // that direct TBuf dependency is not vector-visible
                    // reliably on this backend.
                    Muls(accAltDst, staged, 1.0f, N_TILE);
                } else if (((kBegin / K_TILE) & 1U) == 0U) {
                    Add(accAltDst, accDst, staged, N_TILE);
                } else {
                    Add(accDst, accAltDst, staged, N_TILE);
                }
                // FreeTensor makes this single queue slot available to the
                // next N tile.  A compiler PipeBarrier does not guarantee the
                // current vector consumer has finished reading it; enforce a
                // real V completion point before recycling the allocation.
                event_t accumulateDone =
                    static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_V));
                SetFlag<HardEvent::V_V>(accumulateDone);
                WaitFlag<HardEvent::V_V>(accumulateDone);
                gatheredQueue.FreeTensor(staged);
            }
#else
            WholeReduceSum<float, false>(reduceWork, product, 64,
                                         static_cast<uint8_t>(curN), 1, 1,
                                         K_TILE * sizeof(float) / 32);
            event_t reduceVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(reduceVToS);
            WaitFlag<HardEvent::V_S>(reduceVToS);
            for (uint32_t row = 0; row < curN; ++row) {
                accumulator.SetValue(nOff + row,
                    accumulator.GetValue(nOff + row) + reduceWork.GetValue(row));
            }
#endif
        }
#ifdef VQ_FUSED_VECTOR_ACC
        if ((tiling.reserved == 1U || tiling.reserved == 4U || tiling.reserved == 5U) &&
            kBegin == 0U) {
            return;
        }
        if (tiling.reserved == 2U && kBegin == 0U) {
            Cast(output, accumulatorAlt, RoundMode::CAST_RINT, nCount);
            event_t debugVToMte3 =
                static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(debugVToMte3);
            WaitFlag<HardEvent::V_MTE3>(debugVToMte3);
            DataCopy(yGm[nBegin], output, nCount);
            return;
        }
        if (tiling.reserved == 3U && kBegin == 0U) {
            event_t scalarToV =
                static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(scalarToV);
            WaitFlag<HardEvent::S_V>(scalarToV);
            Cast(output, accumulator, RoundMode::CAST_RINT, nCount);
            event_t debugVToMte3 =
                static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(debugVToMte3);
            WaitFlag<HardEvent::V_MTE3>(debugVToMte3);
            DataCopy(yGm[nBegin], output, nCount);
            return;
        }
#endif
    }
#endif // VQ_FUSED_DEFER_ACC

    DataCopy(scaleBf16, weightScaleGm[nBegin], nCount);
    DataCopyExtParams tokenParams{1, sizeof(bfloat16_t), 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> tokenPad{false, 0, 0, 0};
    DataCopyPad(scaleBf16[nCount], tokenScaleGm, tokenParams, tokenPad);
    event_t scaleMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(scaleMte2ToV);
    WaitFlag<HardEvent::MTE2_V>(scaleMte2ToV);
    Cast(scaleFloat, scaleBf16, RoundMode::CAST_NONE, nCount + 1);
    PipeBarrier<PIPE_V>();
    const float tokenScale = scaleFloat.GetValue(nCount);
    Muls(scaleFloat, scaleFloat, tokenScale, nCount);
    PipeBarrier<PIPE_V>();
#ifdef VQ_FUSED_VECTOR_ACC
    // The first K tile writes Alt; odd tile counts therefore finish in Alt.
    auto accumulated = ((tiling.k / K_TILE) & 1U) != 0U ? accumulatorAlt : accumulator;
    Mul(accumulated, accumulated, scaleFloat, nCount);
#else
    auto accumulated = accumulator;
    Mul(accumulated, accumulated, scaleFloat, nCount);
#endif
    PipeBarrier<PIPE_V>();
    Cast(output, accumulated, RoundMode::CAST_RINT, nCount);
    event_t finalVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(finalVToMte3);
    WaitFlag<HardEvent::V_MTE3>(finalVToMte3);
    DataCopy(yGm[nBegin], output, nCount);
}
