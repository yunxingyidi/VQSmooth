#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TARGET=all
SOC=ascend910b
JOBS=${VQSMOOTH_BUILD_JOBS:-8}
PYTHON_BIN=${VQSMOOTH_PYTHON:-python3}
RUN_TESTS=false
CLEAN=false
PACKAGE_ONLY=false
usage() {
    echo 'Usage: custom_op/build.sh [target] [--soc=ascend910b] [-j8] [--python=/path/python] [--test]'
    echo 'Targets: all, registry, adapters, vq_dequant, quant_group_matmul, vq_kmeans_init, vq_lut, direct'
    echo 'registry builds OPP packages only; operator targets also build their adapters.'
    echo '--test supports all, vq_dequant, vq_kmeans_init and vq_lut; Registry adapter tests use installed OPP packages.'
    echo '--make_clean removes build directories for the selected target.'
}
for arg in "$@"; do
    case "$arg" in
        all|registry|adapters|vq_dequant|quant_group_matmul|vq_kmeans_init|vq_lut|direct) TARGET=$arg ;;
        quant_group_matmul_direct_reference) TARGET=direct ;;
        --soc=*) SOC=${arg#*=} ;;
        --python=*) PYTHON_BIN=${arg#*=} ;;
        -j[0-9]*) JOBS=${arg#-j} ;;
        --test|-u|--ut|-s|--st|-a|--all) RUN_TESTS=true ;;
        --make_clean) CLEAN=true ;;
        --package-only) PACKAGE_ONLY=true ;;
        --list-socs) echo 'ascend910b (all targets); ascend910_93, ascend950 (vq_dequant only)'; exit 0 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unsupported argument: $arg" >&2; usage; exit 1 ;;
    esac
done
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo 'Jobs must be positive' >&2; exit 1; }
if [[ "$SOC" != ascend910b && "$TARGET" != vq_dequant ]]; then
    echo "Only vq_dequant supports a non-910B target" >&2; exit 1
fi
case "$SOC" in ascend910b|ascend910_93|ascend950) ;; *) echo "Unsupported SoC: $SOC" >&2; exit 1 ;; esac
if $PACKAGE_ONLY; then
    case "$TARGET" in vq_dequant|quant_group_matmul) ;; *) echo "--package-only requires a Registry operator target" >&2; exit 1 ;; esac
fi
if $RUN_TESTS; then
    case "$TARGET" in all|vq_dequant|vq_kmeans_init|vq_lut) ;; *) echo '--test supports all/vq_dequant/vq_kmeans_init/vq_lut' >&2; exit 1 ;; esac
fi
if $CLEAN; then
    for name in vq_dequant quant_group_matmul vq_kmeans_init vq_lut; do
        if [[ "$TARGET" == all || "$TARGET" == "$name" || ( "$TARGET" == registry && ( "$name" == vq_dequant || "$name" == quant_group_matmul ) ) ]]; then
            rm -rf "$ROOT_DIR/$name/build"
        fi
        if [[ "$TARGET" == all || "$TARGET" == adapters || "$TARGET" == "$name" ]]; then
            rm -rf "$ROOT_DIR/$name/torch_adapter/build"
        fi
    done
    if [[ "$TARGET" == all || "$TARGET" == direct ]]; then
        rm -rf "$ROOT_DIR/quant_group_matmul_direct_reference/KernelLaunch/build" \
            "$ROOT_DIR/quant_group_matmul_direct_reference/KernelLaunch/python_api/build"
    fi
    exit 0
fi
: "${ASCEND_HOME_PATH:?Source CANN set_env.sh first}"
PYTHON_BIN=$(command -v "$PYTHON_BIN")
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export VQSMOOTH_PYTHON="$PYTHON_BIN"
ASC_CONFIG="$ASCEND_HOME_PATH/aarch64-linux/lib64/cmake"
configure() {
    cmake -S "$1" -B "$1/build" "${@:2}"
}
build_registry() {
    local source="$ROOT_DIR/$1"
    configure "$source" -DASC_DIR="$ASC_CONFIG" -DASCEND_COMPUTE_UNIT="$SOC" \
        -DASCEND_PYTHON_EXECUTABLE="$PYTHON_BIN"
    cmake --build "$source/build" --target all binary package -j"$JOBS"
}
build_adapter() {
    local source="$ROOT_DIR/$1/torch_adapter"
    configure "$source" -DPython3_EXECUTABLE="$PYTHON_BIN"
    cmake --build "$source/build" -j"$JOBS"
}
for name in vq_dequant quant_group_matmul; do
    if [[ "$TARGET" == all || "$TARGET" == registry || "$TARGET" == "$name" ]]; then build_registry "$name"; fi
    if ! $PACKAGE_ONLY && [[ "$TARGET" == all || "$TARGET" == adapters || "$TARGET" == "$name" ]]; then build_adapter "$name"; fi
done
for name in vq_kmeans_init vq_lut; do
    if [[ "$TARGET" == all || "$TARGET" == "$name" ]]; then
        configure "$ROOT_DIR/$name" -DASC_DIR="$ASC_CONFIG" -DPython3_EXECUTABLE="$PYTHON_BIN"
        cmake --build "$ROOT_DIR/$name/build" -j"$JOBS"
    fi
done
if [[ "$TARGET" == all || "$TARGET" == direct ]]; then
    source="$ROOT_DIR/quant_group_matmul_direct_reference/KernelLaunch"
    # CANN 8.5's legacy helper rewrites preprocess .o files in place. Reusing
    # them can fail at the next link; keep this kernel stage disposable.
    # Python extension objects live separately and retain their build cache.
    rm -rf "$source/build"
    configure "$source" -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
        -DSOC_VERSION=Ascend910B3 -DCMAKE_INSTALL_PREFIX="$source/out"
    cmake --build "$source/build" -j"$JOBS"
    cmake --install "$source/build"
    (cd "$source/python_api"; VQ_KERNEL_OUT_DIR="$source/out" MAX_JOBS="$JOBS" \
        "$PYTHON_BIN" setup.py build_ext --inplace)
fi
if $RUN_TESTS; then
    tests=()
    [[ "$TARGET" == all || "$TARGET" == vq_dequant ]] && tests+=("$ROOT_DIR/vq_dequant/tests/test_vq_dequant.py")
    [[ "$TARGET" == all || "$TARGET" == vq_kmeans_init ]] && tests+=("$ROOT_DIR/vq_kmeans_init/test_vq_kmeans_init.py")
    [[ "$TARGET" == all || "$TARGET" == vq_lut ]] && tests+=("$ROOT_DIR/vq_lut/test_vq_lut.py")
    cd "$ROOT_DIR/.."
    "$PYTHON_BIN" -m pytest "${tests[@]}" -q
fi
echo "[DONE] $TARGET"
