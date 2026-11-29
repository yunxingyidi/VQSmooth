import os
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension
import torch_npu


ROOT = Path(__file__).resolve().parent
KERNEL_ROOT = ROOT.parent
COMMON_ROOT = KERNEL_ROOT.parent.parent / "common" / "quant_group_matmul"
# Select the production kernel installation used by this extension.
OUT_DIR = Path(os.environ.get("VQ_KERNEL_OUT_DIR", KERNEL_ROOT / "out")).resolve()
TORCH_NPU_ROOT = Path(torch_npu.__file__).resolve().parent
TORCH_NPU_LIB = TORCH_NPU_ROOT / "lib"



def _is_valid_ascend_home(path: Path) -> bool:
    return (path / "include").is_dir() and (path / "lib64" / "libascendcl.so").is_file() and (path / "lib64" / "libascendcl.so").stat().st_size > 0


def _resolve_ascend_home() -> Path:
    candidates = []
    for env_name in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        value = os.environ.get(env_name)
        if value:
            candidates.append(Path(value).expanduser().resolve())
    candidates.extend(
        [
            Path("/home/zhangtairan/Ascend/cann-8.5.1"),
            Path("/usr/local/Ascend/cann-8.5.1"),
        ]
    )

    for candidate in candidates:
        if _is_valid_ascend_home(candidate):
            print(f"Using ASCEND_HOME={candidate}")
            return candidate

    raise RuntimeError(
        "Cannot find a valid Ascend CANN toolkit. "
        "Set ASCEND_TOOLKIT_HOME or ASCEND_HOME_PATH to a directory containing include/ and lib64/libascendcl.so."
    )


ASCEND_HOME = _resolve_ascend_home()

ext = CppExtension(
    name="quant_group_matmul_ext",
    sources=[
        str(ROOT / "quant_group_matmul_ext.cpp"),
        str(COMMON_ROOT / "quant_group_matmul_custom_tiling.cpp"),
    ],
    include_dirs=[
        str(COMMON_ROOT),
        str(OUT_DIR / "include"),
        str(OUT_DIR / "include" / "ascendc_kernels_npu"),
        str(ASCEND_HOME / "include"),
        str(ASCEND_HOME / "include" / "aclnn"),
        str(TORCH_NPU_ROOT / "include"),
        str(TORCH_NPU_ROOT / "include" / "third_party" / "acl" / "inc"),
    ],
    library_dirs=[
        str(OUT_DIR / "lib64"),
        str(ASCEND_HOME / "lib64"),
        str(TORCH_NPU_LIB),
    ],
    libraries=[
        "torch_npu",
        "ascendc_kernels_npu",
        "ascendcl",
        "nnopbase",
        "tiling_api",
        "register",
        "platform",
        "ascendalog",
    ],
    extra_compile_args=[
        "-O2", "-std=c++17", "-fPIC",
        "-DVQ_KERNEL_AIV_GEMV=1",
    ],
    extra_link_args=[
        "-Wl,-rpath," + str(OUT_DIR / "lib64"),
        "-Wl,-rpath," + str(ASCEND_HOME / "lib64"),
    ],
)


setup(
    name="quant_group_matmul_ext",
    version="0.1.0",
    ext_modules=[ext],
    cmdclass={"build_ext": BuildExtension},
)
