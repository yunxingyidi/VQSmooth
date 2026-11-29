#ifndef VQ_DEQUANT_NZ_TILING_DATA_H
#define VQ_DEQUANT_NZ_TILING_DATA_H
struct VqDequantNzTilingData {
    int64_t groups;
    int64_t outFeatures;
    int64_t codebookSize;
    int64_t inFeatures;
    int64_t usedCores;
    int64_t nTile;
    int64_t gTile;
};
#endif
