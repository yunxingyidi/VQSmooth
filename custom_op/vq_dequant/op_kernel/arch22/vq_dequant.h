#ifndef VQ_DEQUANT_H
#define VQ_DEQUANT_H
#include "kernel_operator.h"
#include "vq_dequant_tiling_data.h"

namespace NsVqDequant {
using namespace AscendC;

template <typename T, bool PackedIndices = false>
class VqDequant {
public:
    __aicore__ inline void Init(GM_ADDR indices, GM_ADDR codebook, GM_ADDR output,
                                const VqDequantTilingData* tiling)
    {
        totalNum_ = tiling->totalNum;
        blockFactor_ = tiling->blockFactor;
        groups_ = tiling->groups;
        outFeatures_ = tiling->outFeatures;
        inFeatures_ = tiling->inFeatures;
        groupWidth_ = tiling->groupWidth;
        codebookSize_ = tiling->codebookSize;
        rowsPerCore_ = tiling->rowsPerCore;
        nTile_ = tiling->nTile;
        gTile_ = tiling->gTile;
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(indices), groups_ * outFeatures_);
        codebook_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(codebook), codebookSize_ * inFeatures_);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output), totalNum_);

        const int64_t nStride = AlignUp(nTile_, 32);
        const int64_t groupElems = AlignUp(gTile_ * groupWidth_, 32 / sizeof(T));
        pipe_.InitBuffer(indexQueue_, 1, gTile_ * nStride * sizeof(uint8_t));
        pipe_.InitBuffer(codebookQueue_, 1, codebookSize_ * groupElems * sizeof(T));
        pipe_.InitBuffer(outputQueue_, 1, nTile_ * groupElems * sizeof(T));
        pipe_.InitBuffer(offsetQueue_, 1, nTile_ * gTile_ * sizeof(uint32_t));
        pipe_.InitBuffer(indexHalfQueue_, 1, nTile_ * gTile_ * sizeof(half));
        pipe_.InitBuffer(groupOffsetQueue_, 1, gTile_ * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        // D=2 uses the same relative group offsets for every G tile.  Keep
        // them resident for the entire kernel instead of rebuilding them for
        // every (N, G) tile.
        LocalTensor<int32_t> groupOffsets =
            groupOffsetQueue_.template AllocTensor<int32_t>();
        for (int64_t g = 0; g < gTile_; ++g) {
            groupOffsets.SetValue(g, static_cast<int32_t>(g * 2 * sizeof(T)));
        }

        if constexpr (PackedIndices) {
            const auto ready = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(ready);
            WaitFlag<HardEvent::S_V>(ready);
            // Share one codebook tile across four full row tiles. Assign the
            // (row stripe, group tile) pairs independently to balance tails.
            const int64_t stripe = 4 * nTile_;
            const int64_t tiles = groups_ / gTile_;
            const int64_t tasks = ((outFeatures_ + stripe - 1) / stripe) * tiles;
            for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
                const int64_t row = task / tiles * stripe;
                DecodeRows(task % tiles * gTile_, row, Min(row + stripe, outFeatures_), groupOffsets);
            }
        } else {
            const int64_t row = rowsPerCore_ * GetBlockIdx();
            for (int64_t g = 0; g < groups_; g += gTile_) {
                DecodeRows(g, row, Min(row + rowsPerCore_, outFeatures_), groupOffsets);
            }
        }
        groupOffsetQueue_.FreeTensor(groupOffsets);
    }

private:
    __aicore__ inline void DecodeRows(int64_t gBegin, int64_t rowBegin, int64_t rowEnd,
                                     LocalTensor<int32_t> groupOffsets)
    {
        const int64_t gCount = Min(gTile_, groups_ - gBegin);
        const int64_t groupElems = AlignUp(gCount * groupWidth_, 32 / sizeof(T));
        CopyCodebookIn(gBegin, gCount, groupElems);
        LocalTensor<T> codebookLocal =
            codebookQueue_.template DeQue<T>();
        for (int64_t nBegin = rowBegin; nBegin < rowEnd; nBegin += nTile_) {
            const int64_t nCount = Min(nTile_, rowEnd - nBegin);
            const int64_t nStride = AlignUp(nCount, 32);
            CopyIndicesIn(nBegin, nCount, gBegin, gCount);
            if (codebookSize_ == 256) {
                Compute<true>(codebookLocal, groupOffsets, nCount, nStride,
                              gCount, groupElems);
            } else {
                Compute<false>(codebookLocal, groupOffsets, nCount, nStride,
                               gCount, groupElems);
            }
            CopyOut(nBegin, nCount, gBegin, gCount, groupElems);
        }
        codebookQueue_.FreeTensor(codebookLocal);
    }

    __aicore__ inline int64_t Min(int64_t lhs, int64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline int64_t AlignUp(int64_t value, int64_t align) const
    {
        return (value + align - 1) / align * align;
    }

    __aicore__ inline void CopyIndicesIn(int64_t nBegin, int64_t nCount,
                                         int64_t gBegin, int64_t gCount)
    {
        LocalTensor<uint8_t> indexLocal = indexQueue_.template AllocTensor<uint8_t>();
        if constexpr (PackedIndices) {
            // The direct Split-K entry point supplies complete 32-group tiles.
            DataCopy(indexLocal, indices_[(gBegin / 32 * outFeatures_ + nBegin) * 32],
                     static_cast<uint32_t>(nCount * 32));
            indexQueue_.EnQue(indexLocal);
            return;
        }
        const int64_t gStride = AlignUp(gCount, 32);
        DataCopyExtParams indexParams{
            static_cast<uint16_t>(nCount), static_cast<uint32_t>(gCount),
            static_cast<uint32_t>(groups_ - gCount),
            static_cast<uint32_t>((gStride - AlignUp(gCount, 32)) / 32), 0};
        DataCopyPad(indexLocal, indices_[nBegin * groups_ + gBegin], indexParams,
                    {false, 0, 0, static_cast<uint8_t>(0)});
        indexQueue_.EnQue(indexLocal);
    }

    __aicore__ inline void CopyCodebookIn(int64_t gBegin, int64_t gCount,
                                           int64_t groupElems)
    {
        LocalTensor<T> codebookLocal = codebookQueue_.template AllocTensor<T>();
        const uint32_t codebookRowBytes = static_cast<uint32_t>(gCount * groupWidth_ * sizeof(T));
        const uint32_t codebookDstStride = static_cast<uint32_t>(
            (groupElems * sizeof(T) - AlignUp(codebookRowBytes, 32)) / 32);
        DataCopyExtParams codebookParams{static_cast<uint16_t>(codebookSize_), codebookRowBytes,
            static_cast<uint32_t>((inFeatures_ - gCount * groupWidth_) * sizeof(T)),
            codebookDstStride, 0};
        DataCopyPad(codebookLocal, codebook_[gBegin * groupWidth_], codebookParams,
                    {false, 0, 0, static_cast<T>(0)});
        codebookQueue_.EnQue(codebookLocal);
    }

    template <bool kFullUint8Codebook>
    __aicore__ inline void Compute(LocalTensor<T> codebookLocal,
                                   LocalTensor<int32_t> groupOffsets,
                                   int64_t nCount, int64_t nStride,
                                   int64_t gCount, int64_t groupElems)
    {
        if constexpr (kFullUint8Codebook) {
            // A full 32-group tile has no row padding in the index buffer.
            if (groupWidth_ == 2 && gCount == 32) {
                ComputeD2Packed(codebookLocal, groupOffsets, nCount, gCount);
                return;
            }
        }
        ComputeScalar<kFullUint8Codebook>(codebookLocal, nCount, nStride,
                                          gCount, groupElems);
    }

    // Gather adjacent D=2 elements as a single word, preserving their bits.
    __aicore__ inline void ComputeD2Packed(LocalTensor<T> codebookLocal,
                                           LocalTensor<int32_t> groupOffsetLocal,
                                           int64_t nCount, int64_t gCount)
    {
        LocalTensor<uint8_t> indexLocal = indexQueue_.template DeQue<uint8_t>();
        LocalTensor<T> outputLocal = outputQueue_.template AllocTensor<T>();
        LocalTensor<uint32_t> offsetLocal = offsetQueue_.template AllocTensor<uint32_t>();
        LocalTensor<half> indexHalfLocal = indexHalfQueue_.template AllocTensor<half>();
        const int32_t count = static_cast<int32_t>(nCount * gCount);
        Cast(indexHalfLocal, indexLocal, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        Cast(offsetI32, indexHalfLocal, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        // Each codebook row is 64 bytes for INT8 or 128 bytes for BF16.
        constexpr int32_t shift = sizeof(T) == 1 ? 6 : 7;
        ShiftLeft(offsetI32, offsetI32, shift, count);
        PipeBarrier<PIPE_V>();
        if constexpr (PackedIndices) {
            // Broadcast the same 32 group offsets to every row of this tile.
            const BinaryRepeatParams strides{1, 1, 1, 4, 4, 0};
            Add(offsetI32, offsetI32, groupOffsetLocal, 32,
                static_cast<uint8_t>(nCount), strides);
        } else {
            for (int64_t n = 0; n < nCount; ++n) {
                Add(offsetI32[n * gCount], offsetI32[n * gCount], groupOffsetLocal,
                    static_cast<int32_t>(gCount));
            }
        }
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 1) {
            Gather(outputLocal.template ReinterpretCast<int16_t>(),
                   codebookLocal.template ReinterpretCast<int16_t>(), offsetLocal, 0U, count);
        } else {
            Gather(outputLocal.template ReinterpretCast<int32_t>(),
                   codebookLocal.template ReinterpretCast<int32_t>(), offsetLocal, 0U, count);
        }
        PipeBarrier<PIPE_V>();
        outputQueue_.EnQue(outputLocal);
        indexQueue_.FreeTensor(indexLocal);
        offsetQueue_.FreeTensor(offsetLocal);
        indexHalfQueue_.FreeTensor(indexHalfLocal);
    }

    template <bool kFullUint8Codebook>
    __aicore__ inline void ComputeScalar(LocalTensor<T> codebookLocal,
                                         int64_t nCount, int64_t nStride,
                                         int64_t gCount, int64_t groupElems)
    {
        LocalTensor<uint8_t> indexLocal = indexQueue_.template DeQue<uint8_t>();
        LocalTensor<T> outputLocal = outputQueue_.template AllocTensor<T>();
        for (int64_t n = 0; n < nCount; ++n) {
            for (int64_t g = 0; g < gCount; ++g) {
                const uint8_t index = indexLocal.GetValue(n * AlignUp(gCount, 32) + g);
                const int64_t outputOffset = n * groupElems + g * groupWidth_;
                if constexpr (kFullUint8Codebook) {
                    const int64_t codebookOffset = static_cast<int64_t>(index) * groupElems + g * groupWidth_;
                    for (int64_t d = 0; d < groupWidth_; ++d) {
                        outputLocal.SetValue(outputOffset + d, codebookLocal.GetValue(codebookOffset + d));
                    }
                } else if (static_cast<int64_t>(index) < codebookSize_) {
                    const int64_t codebookOffset = static_cast<int64_t>(index) * groupElems + g * groupWidth_;
                    for (int64_t d = 0; d < groupWidth_; ++d) {
                        outputLocal.SetValue(outputOffset + d, codebookLocal.GetValue(codebookOffset + d));
                    }
                } else {
                    for (int64_t d = 0; d < groupWidth_; ++d) {
                        outputLocal.SetValue(outputOffset + d, static_cast<T>(0));
                    }
                }
            }
        }
        outputQueue_.EnQue(outputLocal);
        indexQueue_.FreeTensor(indexLocal);
    }

    __aicore__ inline void CopyOut(int64_t nBegin, int64_t nCount, int64_t gBegin,
                                   int64_t gCount, int64_t groupElems)
    {
        LocalTensor<T> outputLocal = outputQueue_.template DeQue<T>();
        const uint32_t rowBytes = static_cast<uint32_t>(gCount * groupWidth_ * sizeof(T));
        const uint32_t outputSrcStride = static_cast<uint32_t>(
            (groupElems * sizeof(T) - AlignUp(rowBytes, 32)) / 32);
        DataCopyExtParams outputParams{static_cast<uint16_t>(nCount), rowBytes, outputSrcStride,
            static_cast<uint32_t>((inFeatures_ - gCount * groupWidth_) * sizeof(T)), 0};
        DataCopyPad(output_[nBegin * inFeatures_ + gBegin * groupWidth_], outputLocal, outputParams);
        outputQueue_.FreeTensor(outputLocal);
    }

    TPipe pipe_;
    TQue<TPosition::VECIN, 1> indexQueue_;
    TQue<TPosition::VECIN, 1> codebookQueue_;
    TQue<TPosition::VECOUT, 1> outputQueue_;
    TQue<TPosition::VECIN, 1> offsetQueue_;
    TQue<TPosition::VECIN, 1> indexHalfQueue_;
    TQue<TPosition::VECIN, 1> groupOffsetQueue_;
    GlobalTensor<uint8_t> indices_;
    GlobalTensor<T> codebook_;
    GlobalTensor<T> output_;
    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t groups_ = 0;
    int64_t outFeatures_ = 0;
    int64_t inFeatures_ = 0;
    int64_t groupWidth_ = 0;
    int64_t codebookSize_ = 0;
    int64_t rowsPerCore_ = 0;
    int64_t nTile_ = 0;
    int64_t gTile_ = 0;
};
} // namespace NsVqDequant
#endif
