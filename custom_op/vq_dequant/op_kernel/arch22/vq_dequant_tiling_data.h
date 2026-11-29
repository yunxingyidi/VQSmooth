#ifndef VQ_DEQUANT_TILING_DATA_H
#define VQ_DEQUANT_TILING_DATA_H
struct VqDequantTilingData {
    int64_t totalNum;
    int64_t blockFactor;
    int64_t groups;
    int64_t outFeatures;
    int64_t codebookSize;
    int64_t inFeatures;
    int64_t groupWidth;
    int64_t rowsPerCore;
    int64_t nTile;
    int64_t gTile;
};
#endif
