#ifndef VQ_DEQUANT_NZ_H
#define VQ_DEQUANT_NZ_H

#include "kernel_operator.h"
#include "vq_dequant_nz_tiling_data.h"

namespace NsVqDequantNz {
using namespace AscendC;

// Decode the production VQ format directly into the physical NZ byte order
// consumed by quant_group_matmul_custom:
//   logical W[N,K] -> physical [N/32, K/16, 16, 32].
// One UB iteration handles up to two N blocks and 32 D=2 groups (64 K).
class VqDequantNz {
public:
    __aicore__ inline void Init(GM_ADDR indices, GM_ADDR codebook, GM_ADDR output,
                                const VqDequantNzTilingData* tiling)
    {
        groups_ = tiling->groups;
        outFeatures_ = tiling->outFeatures;
        codebookSize_ = tiling->codebookSize;
        inFeatures_ = tiling->inFeatures;
        usedCores_ = tiling->usedCores;
        nTile_ = tiling->nTile;
        gTile_ = tiling->gTile;

        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(indices),
                                 outFeatures_ * groups_);
        codebook_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codebook),
                                  codebookSize_ * inFeatures_);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(output),
                                outFeatures_ * inFeatures_);

        // Last production version validated on all target shapes.
        constexpr uint32_t kIndexBytes = 64 * 32;
        constexpr uint32_t kCodebookBytes = 256 * 64;
        constexpr uint32_t kTileBytes = 64 * 64;
        constexpr uint32_t kPairCount = 64 * 32;
        pipe_.InitBuffer(indexQueue_, 1, kIndexBytes);
        pipe_.InitBuffer(codebookQueue_, 1, kCodebookBytes);
        pipe_.InitBuffer(ndQueue_, 1, kTileBytes);
        pipe_.InitBuffer(nzQueue_, 1, kTileBytes);
        pipe_.InitBuffer(offsetQueue_, 1, kPairCount * sizeof(uint32_t));
        pipe_.InitBuffer(indexHalfQueue_, 1, kPairCount * sizeof(half));
        pipe_.InitBuffer(groupOffsetQueue_, 1, 32 * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        const int64_t totalNBlocks = outFeatures_ / 32;
        const int64_t core = GetBlockIdx();
        if (core >= usedCores_) {
            return;
        }
        const int64_t blockBegin = totalNBlocks * core / usedCores_;
        const int64_t blockEnd = totalNBlocks * (core + 1) / usedCores_;
        // Codebook tiles are immutable and shared by every N tile handled by
        // this core.  Keep one tile resident in UB while walking N instead of
        // reloading the same 16 KiB tile for every pair of N blocks.
        for (int64_t gBegin = 0; gBegin < groups_; gBegin += gTile_) {
            const int64_t gCount = Min(gTile_, groups_ - gBegin);
            CopyCodebookIn(gBegin, gCount);
            LocalTensor<int8_t> codebookLocal = codebookQueue_.DeQue<int8_t>();
            LocalTensor<int32_t> groupOffsets =
                groupOffsetQueue_.AllocTensor<int32_t>();
            for (int64_t g = 0; g < gCount; ++g) {
                groupOffsets.SetValue(g, static_cast<int32_t>(g * 2));
            }
            for (int64_t nBlock = blockBegin; nBlock < blockEnd;
                 nBlock += nTile_ / 32) {
                const int64_t nBlockCount = Min(nTile_ / 32, blockEnd - nBlock);
                const int64_t nBegin = nBlock * 32;
                const int64_t nCount = nBlockCount * 32;
                CopyIndicesIn(nBegin, nCount, gBegin, gCount);
                DecodeNd(codebookLocal, groupOffsets, nCount, gCount);
                NdToNz(nBlockCount, gCount);
                CopyOut(nBlock, nBlockCount, gBegin, gCount);
            }
            groupOffsetQueue_.FreeTensor(groupOffsets);
            codebookQueue_.FreeTensor(codebookLocal);
        }
    }

private:
    __aicore__ inline int64_t Min(int64_t a, int64_t b) const { return a < b ? a : b; }

    __aicore__ inline void CopyIndicesIn(int64_t nBegin, int64_t nCount,
                                         int64_t gBegin, int64_t gCount)
    {
        LocalTensor<uint8_t> indexLocal = indexQueue_.AllocTensor<uint8_t>();
        DataCopyExtParams indexParams{
            static_cast<uint16_t>(nCount), static_cast<uint32_t>(gCount),
            static_cast<uint32_t>(groups_ - gCount), 0, 0};
        DataCopyPad(indexLocal, indices_[nBegin * groups_ + gBegin], indexParams,
                    {false, 0, 0, 0});
        indexQueue_.EnQue(indexLocal);
    }

    __aicore__ inline void CopyCodebookIn(int64_t gBegin, int64_t gCount)
    {
        // Each codebook row contributes Gtile*D=64 bytes.
        LocalTensor<int8_t> codebookLocal = codebookQueue_.AllocTensor<int8_t>();
        const uint32_t rowBytes = static_cast<uint32_t>(gCount * 2);
        DataCopyExtParams codebookParams{
            static_cast<uint16_t>(codebookSize_), rowBytes,
            static_cast<uint32_t>(inFeatures_ - rowBytes), 0, 0};
        DataCopyPad(codebookLocal, codebook_[gBegin * 2], codebookParams,
                    {false, 0, 0, 0});
        codebookQueue_.EnQue(codebookLocal);
    }

    __aicore__ inline void DecodeNd(LocalTensor<int8_t> codebookLocal,
                                    LocalTensor<int32_t> groupOffsets,
                                    int64_t nCount, int64_t gCount)
    {
        LocalTensor<uint8_t> indexLocal = indexQueue_.DeQue<uint8_t>();
        LocalTensor<int8_t> ndLocal = ndQueue_.AllocTensor<int8_t>();
        LocalTensor<uint32_t> offsets = offsetQueue_.AllocTensor<uint32_t>();
        LocalTensor<int32_t> offsetsI32 = offsets.ReinterpretCast<int32_t>();
        LocalTensor<half> indexHalf = indexHalfQueue_.AllocTensor<half>();
        const int32_t pairCount = static_cast<int32_t>(nCount * gCount);

        // Gtile is block aligned, so the copied rows are tightly packed.
        Cast(indexHalf, indexLocal, RoundMode::CAST_NONE, pairCount);
        PipeBarrier<PIPE_V>();
        Cast(offsetsI32, indexHalf, RoundMode::CAST_RINT, pairCount);
        PipeBarrier<PIPE_V>();
        // A G=32 tile contributes 64 bytes per codebook row.
        ShiftLeft(offsetsI32, offsetsI32, 6, pairCount);
        PipeBarrier<PIPE_V>();
        for (int64_t n = 0; n < nCount; ++n) {
            Add(offsetsI32[n * gCount], offsetsI32[n * gCount], groupOffsets,
                static_cast<int32_t>(gCount));
        }
        PipeBarrier<PIPE_V>();
        Gather(ndLocal.ReinterpretCast<int16_t>(), codebookLocal.ReinterpretCast<int16_t>(),
               offsets, static_cast<uint32_t>(0), static_cast<uint32_t>(pairCount));
        PipeBarrier<PIPE_V>();

        ndQueue_.EnQue(ndLocal);
        indexQueue_.FreeTensor(indexLocal);
        offsetQueue_.FreeTensor(offsets);
        indexHalfQueue_.FreeTensor(indexHalf);
    }

    // Transpose adjacent 32x32 byte K chunks for one N block.  One B8
    // vnchwconv repeat advances the ND source by 32 bytes and the NZ
    // destination by 1024 bytes, so all K chunks share one address table.
    // Four calls still cover the two 16-row and two 16-byte halves, while the
    // repeat dimension removes the per-K-chunk scalar setup and dispatch.
    __aicore__ inline void Transpose32x32(LocalTensor<int8_t> dst,
                                          LocalTensor<int8_t> src,
                                          int64_t srcStride,
                                          uint8_t repeatTimes)
    {
        uint64_t dstList[16];
        uint64_t srcList[16];
        // The last validated implementation dispatches one K chunk per call.
        // Repeat strides must stay zero for this B8 vnchwconv path.
        TransDataTo5HDParams params{false, false, repeatTimes, 0, 0};
        for (int i = 0; i < 16; ++i) {
            dstList[i] = reinterpret_cast<uint64_t>(dst[i * 32].GetPhyAddr());
            srcList[i] = reinterpret_cast<uint64_t>(src[i * srcStride].GetPhyAddr());
        }
        TransDataTo5HD<int8_t>(dstList, srcList, params);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < 16; ++i) {
            srcList[i] = reinterpret_cast<uint64_t>(src[(16 + i) * srcStride].GetPhyAddr());
        }
        params.dstHighHalf = true;
        params.srcHighHalf = false;
        TransDataTo5HD<int8_t>(dstList, srcList, params);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < 16; ++i) {
            dstList[i] = reinterpret_cast<uint64_t>(dst[16 * 32 + i * 32].GetPhyAddr());
            srcList[i] = reinterpret_cast<uint64_t>(src[i * srcStride].GetPhyAddr());
        }
        params.dstHighHalf = false;
        params.srcHighHalf = true;
        TransDataTo5HD<int8_t>(dstList, srcList, params);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < 16; ++i) {
            srcList[i] = reinterpret_cast<uint64_t>(src[(16 + i) * srcStride].GetPhyAddr());
        }
        params.dstHighHalf = true;
        params.srcHighHalf = true;
        TransDataTo5HD<int8_t>(dstList, srcList, params);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void NdToNz(int64_t nBlockCount, int64_t gCount)
    {
        LocalTensor<int8_t> ndLocal = ndQueue_.DeQue<int8_t>();
        LocalTensor<int8_t> nzLocal = nzQueue_.AllocTensor<int8_t>();
        const int64_t rowBytes = gCount * 2;
        const int64_t blockBytes = 32 * rowBytes;
        const int64_t kChunkCount = rowBytes / 32;
        for (int64_t b = 0; b < nBlockCount; ++b) {
            for (int64_t kChunk = 0; kChunk < kChunkCount; ++kChunk) {
                Transpose32x32(nzLocal[b * blockBytes + kChunk * 1024],
                               ndLocal[b * blockBytes + kChunk * 32], rowBytes, 1);
            }
        }
        nzQueue_.EnQue(nzLocal);
        ndQueue_.FreeTensor(ndLocal);
    }

    __aicore__ inline void CopyOut(int64_t nBlock, int64_t nBlockCount,
                                   int64_t gBegin, int64_t gCount)
    {
        LocalTensor<int8_t> nzLocal = nzQueue_.DeQue<int8_t>();
        const uint32_t blockBytes = static_cast<uint32_t>(gCount * 2 * 32);
        DataCopyExtParams params{
            static_cast<uint16_t>(nBlockCount), blockBytes, 0,
            static_cast<uint32_t>(inFeatures_ * 32 - blockBytes), 0};
        const int64_t outputOffset = nBlock * inFeatures_ * 32 + gBegin * 2 * 32;
        DataCopyPad(output_[outputOffset], nzLocal, params);
        nzQueue_.FreeTensor(nzLocal);
    }

    TPipe pipe_;
    TQue<TPosition::VECIN, 1> indexQueue_;
    TQue<TPosition::VECIN, 1> codebookQueue_;
    TQue<TPosition::VECOUT, 1> ndQueue_;
    TQue<TPosition::VECOUT, 1> nzQueue_;
    TQue<TPosition::VECIN, 1> offsetQueue_;
    TQue<TPosition::VECIN, 1> indexHalfQueue_;
    TQue<TPosition::VECIN, 1> groupOffsetQueue_;
    GlobalTensor<uint8_t> indices_;
    GlobalTensor<int8_t> codebook_;
    GlobalTensor<int8_t> output_;
    int64_t groups_ = 0;
    int64_t outFeatures_ = 0;
    int64_t codebookSize_ = 0;
    int64_t inFeatures_ = 0;
    int64_t usedCores_ = 0;
    int64_t nTile_ = 0;
    int64_t gTile_ = 0;
};
} // namespace NsVqDequantNz
#endif
