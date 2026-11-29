#include <stdexcept>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>

#include <ATen/ATen.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"

#include "aclrtlaunch_quant_group_matmul_custom.h"
#include "aclrtlaunch_quant_group_matmul_custom_int8.h"
#include "aclrtlaunch_vq_fused_quant_matmul_custom.h"
#include "quant_group_matmul_custom_tiling.h"
#include "vq_fused_quant_matmul_tiling.h"

extern bool GenerateTiling(QuantGroupMatmulCustomTilingData& gmmTiling);
extern bool GenerateVqFusedTiling(VqFusedQuantMatmulTilingData& tiling);

namespace {

struct CacheKey {
  int device_index;
  int64_t m;
  int64_t k;
  int64_t n;
  int64_t block_dim;
  int64_t parall_num;

  bool operator==(const CacheKey& other) const {
    return device_index == other.device_index &&
           m == other.m &&
           k == other.k &&
           n == other.n &&
           block_dim == other.block_dim &&
           parall_num == other.parall_num;
  }
};

struct CacheKeyHash {
  size_t operator()(const CacheKey& key) const {
    size_t h = std::hash<int>{}(key.device_index);
    h = h * 1315423911u + std::hash<int64_t>{}(key.m);
    h = h * 1315423911u + std::hash<int64_t>{}(key.k);
    h = h * 1315423911u + std::hash<int64_t>{}(key.n);
    h = h * 1315423911u + std::hash<int64_t>{}(key.block_dim);
    h = h * 1315423911u + std::hash<int64_t>{}(key.parall_num);
    return h;
  }
};

struct CachedLaunchTensors {
  at::Tensor group_list;
  at::Tensor tiling_npu;
};

std::unordered_map<CacheKey, CachedLaunchTensors, CacheKeyHash> g_launch_tensor_cache;
std::mutex g_launch_tensor_cache_mutex;

void check_npu(const at::Tensor& t, const char* name) {
  if (!t.device().is_privateuseone()) {
    throw std::runtime_error(std::string(name) + " must be on NPU device.");
  }
}

CachedLaunchTensors get_cached_launch_tensors(
    const at::Tensor& x_int8,
    int64_t m,
    int64_t k,
    int64_t n,
    int64_t block_dim,
    int64_t parall_num) {
  CacheKey key{
      x_int8.device().index(),
      m,
      k,
      n,
      block_dim,
      parall_num,
  };
  {
    std::lock_guard<std::mutex> guard(g_launch_tensor_cache_mutex);
    auto it = g_launch_tensor_cache.find(key);
    if (it != g_launch_tensor_cache.end()) {
      return it->second;
    }
  }

  auto group_list = at::full({1}, m, x_int8.options().dtype(at::kLong));

  QuantGroupMatmulCustomTilingData t{};
  t.coreNum = static_cast<uint32_t>(block_dim);
  t.groupNum = 1;
  t.totalInGroup = static_cast<uint32_t>(m);
  t.k = static_cast<uint32_t>(k);
  t.n = static_cast<uint32_t>(n);
  t.ubCalSize = 24 * 256;
  t.ubRestBytes = 118784U;
  t.parallNum = static_cast<uint32_t>(parall_num);
  TORCH_CHECK(GenerateTiling(t), "GenerateTiling failed.");

  auto tiling_cpu = at::from_blob(
                        &t,
                        {static_cast<long>(sizeof(QuantGroupMatmulCustomTilingData))},
                        at::TensorOptions().dtype(at::kByte))
                        .clone();
  auto tiling_npu = tiling_cpu.to(x_int8.device(), /*non_blocking=*/false);

  CachedLaunchTensors cached{
      std::move(group_list),
      std::move(tiling_npu),
  };
  std::lock_guard<std::mutex> guard(g_launch_tensor_cache_mutex);
  auto [it, inserted] = g_launch_tensor_cache.emplace(key, cached);
  if (!inserted) {
    return it->second;
  }
  return cached;
}

}  // namespace

void check_common_inputs(
    const at::Tensor& x_int8,
    const at::Tensor& weight_nz_int8,
    const at::Tensor& scale_f32,
    const at::Tensor& pertoken_scale_f32) {
  TORCH_CHECK(x_int8.scalar_type() == at::kChar, "x_int8 must be int8.");
  TORCH_CHECK(weight_nz_int8.scalar_type() == at::kChar, "weight_nz_int8 must be int8.");
  TORCH_CHECK(
      scale_f32.scalar_type() == at::kFloat || scale_f32.scalar_type() == at::kHalf || scale_f32.scalar_type() == at::kBFloat16,
      "scale_f32 must be float32 or float16 or bfloat16.");
  TORCH_CHECK(
      pertoken_scale_f32.scalar_type() == at::kFloat || pertoken_scale_f32.scalar_type() == at::kHalf || pertoken_scale_f32.scalar_type() == at::kBFloat16,
      "pertoken_scale_f32 must be float32 or float16 or bfloat16.");
  TORCH_CHECK(x_int8.dim() == 2, "x_int8 must be 2D [M,K].");
  TORCH_CHECK(scale_f32.dim() == 1, "scale_f32 must be 1D [N].");
  TORCH_CHECK(pertoken_scale_f32.dim() == 1, "pertoken_scale_f32 must be 1D [M].");

  check_npu(x_int8, "x_int8");
  check_npu(weight_nz_int8, "weight_nz_int8");
  check_npu(scale_f32, "scale_f32");
  check_npu(pertoken_scale_f32, "pertoken_scale_f32");
}

at::Tensor quant_group_matmul_forward(
    const at::Tensor& x_int8,
    const at::Tensor& weight_nz_int8,
    const at::Tensor& scale_f32,
    const at::Tensor& pertoken_scale_f32,
    int64_t block_dim = 8,
    int64_t parall_num = 4) {
  check_common_inputs(x_int8, weight_nz_int8, scale_f32, pertoken_scale_f32);

  // quant_group_matmul_custom.cpp reads both scale tensors as float32.
  // Passing BF16 here makes the kernel reinterpret pairs of BF16 values as
  // arbitrary FP32 bit patterns, which eventually produces Inf/NaN in the
  // decoder stack and a NaN perplexity.
  at::Tensor scale_fp32 =
      scale_f32.scalar_type() == at::kFloat ? scale_f32 : scale_f32.to(at::kFloat);
  at::Tensor pertoken_scale_fp32 =
      pertoken_scale_f32.scalar_type() == at::kFloat ? pertoken_scale_f32 : pertoken_scale_f32.to(at::kFloat);
  if (!scale_fp32.is_contiguous()) scale_fp32 = scale_fp32.contiguous();
  if (!pertoken_scale_fp32.is_contiguous()) pertoken_scale_fp32 = pertoken_scale_fp32.contiguous();

  const int64_t m = x_int8.size(0);
  const int64_t k = x_int8.size(1);
  const int64_t n = scale_fp32.size(0);
  TORCH_CHECK(pertoken_scale_fp32.size(0) == m, "pertoken_scale_f32 size mismatch with M.");

  auto cached = get_cached_launch_tensors(x_int8, m, k, n, block_dim, parall_num);
  auto y = at::empty({m, n}, x_int8.options().dtype(at::kHalf));

  auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
  const size_t system_workspace =
      static_cast<size_t>(ascendcPlatform->GetLibApiWorkSpaceSize());
  const size_t user_workspace =
      static_cast<size_t>(parall_num) * 256ULL * 128ULL * sizeof(int32_t) *
      static_cast<size_t>(block_dim);
  const size_t workspace_size = user_workspace + system_workspace;
  auto workspace = at::empty(
      {static_cast<long>(workspace_size)}, x_int8.options().dtype(at::kByte));

  auto stream = c10_npu::getCurrentNPUStream().stream();
  auto* bias_ptr = static_cast<void*>(nullptr);  // bias unused in this kernel path
  uint32_t ret = aclrtlaunch_quant_group_matmul_custom(
      static_cast<uint32_t>(block_dim),
      stream,
      const_cast<void*>(x_int8.data_ptr()),
      const_cast<void*>(weight_nz_int8.data_ptr()),
      bias_ptr,
      const_cast<void*>(cached.group_list.data_ptr()),
      const_cast<void*>(scale_fp32.data_ptr()),
      const_cast<void*>(pertoken_scale_fp32.data_ptr()),
      y.data_ptr(),
      workspace.data_ptr(),
      cached.tiling_npu.data_ptr());
  TORCH_CHECK(ret == 0, "aclrtlaunch_quant_group_matmul_custom failed, ret=", ret);
  return y;
}

at::Tensor quant_group_matmul_forward_int8(
    const at::Tensor& x_int8,
    const at::Tensor& weight_nz_int8,
    const at::Tensor& scale_f32,
    const at::Tensor& pertoken_scale_f32,
    const at::Tensor& bias_int8 = at::Tensor(),
    int64_t block_dim = 8,
    int64_t parall_num = 4) {
  check_common_inputs(x_int8, weight_nz_int8, scale_f32, pertoken_scale_f32);

  at::Tensor scale_bf16 = scale_f32.scalar_type() == at::kBFloat16 ? scale_f32 : scale_f32.to(at::kBFloat16);
  at::Tensor pertoken_scale_bf16 =
      pertoken_scale_f32.scalar_type() == at::kBFloat16 ? pertoken_scale_f32 : pertoken_scale_f32.to(at::kBFloat16);
  if (!scale_bf16.is_contiguous()) scale_bf16 = scale_bf16.contiguous();
  if (!pertoken_scale_bf16.is_contiguous()) pertoken_scale_bf16 = pertoken_scale_bf16.contiguous();

  const int64_t m = x_int8.size(0);
  const int64_t k = x_int8.size(1);
  const int64_t n = scale_bf16.size(0);
  TORCH_CHECK(pertoken_scale_bf16.size(0) == m, "pertoken_scale_f32 size mismatch with M.");

  auto cached = get_cached_launch_tensors(x_int8, m, k, n, block_dim, parall_num);
  auto y = at::empty({m, n}, x_int8.options().dtype(at::kChar));

  auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
  const size_t system_workspace =
      static_cast<size_t>(ascendcPlatform->GetLibApiWorkSpaceSize());
  const size_t user_workspace =
      static_cast<size_t>(parall_num) * 256ULL * 128ULL * sizeof(int32_t) *
      static_cast<size_t>(block_dim);
  const size_t workspace_size = user_workspace + system_workspace;
  auto workspace = at::empty(
      {static_cast<long>(workspace_size)}, x_int8.options().dtype(at::kByte));

  auto stream = c10_npu::getCurrentNPUStream().stream();
  auto* bias_ptr = static_cast<void*>(nullptr);  // kernel-side bias is unused in this path
  uint32_t ret = aclrtlaunch_quant_group_matmul_custom_int8(
      static_cast<uint32_t>(block_dim),
      stream,
      const_cast<void*>(x_int8.data_ptr()),
      const_cast<void*>(weight_nz_int8.data_ptr()),
      bias_ptr,
      const_cast<void*>(cached.group_list.data_ptr()),
      const_cast<void*>(scale_bf16.data_ptr()),
      const_cast<void*>(pertoken_scale_bf16.data_ptr()),
      y.data_ptr(),
      workspace.data_ptr(),
      cached.tiling_npu.data_ptr());
  TORCH_CHECK(ret == 0, "aclrtlaunch_quant_group_matmul_custom_int8 failed, ret=", ret);

  if (bias_int8.defined() && bias_int8.numel() > 0) {
    TORCH_CHECK(bias_int8.scalar_type() == at::kChar, "bias_int8 must be int8.");
    TORCH_CHECK(bias_int8.dim() == 1, "bias_int8 must be 1D [N].");
    TORCH_CHECK(bias_int8.size(0) == n, "bias_int8 size mismatch with N.");
    check_npu(bias_int8, "bias_int8");
    auto y_i16 = y.to(at::kShort);
    y_i16.add_(bias_int8.view({1, n}).to(at::kShort));
    y = y_i16.clamp(-128, 127).to(at::kChar);
  }
  return y;
}

at::Tensor vq_fused_quant_matmul_forward(
    const at::Tensor& x_int8,
    const at::Tensor& indices_ng_u8,
    const at::Tensor& codebook_int8,
    const at::Tensor& weight_scale,
    const at::Tensor& weight_scale_quant,
    const at::Tensor& pertoken_scale,
    int64_t block_dim = 20) {
  TORCH_CHECK(x_int8.scalar_type() == at::kChar, "x_int8 must be int8 [M,K].");
  TORCH_CHECK(indices_ng_u8.scalar_type() == at::kByte, "indices must be uint8 [N,G].");
  TORCH_CHECK(codebook_int8.scalar_type() == at::kChar, "codebook must be int8 [256,K].");
  TORCH_CHECK(x_int8.dim() == 2 && indices_ng_u8.dim() == 2 && codebook_int8.dim() == 2,
              "x, indices and codebook must be rank 2.");
  TORCH_CHECK(weight_scale.dim() == 1 && pertoken_scale.dim() == 1,
              "weight_scale and pertoken_scale must be rank 1.");
  check_npu(x_int8, "x_int8");
  check_npu(indices_ng_u8, "indices_ng_u8");
  check_npu(codebook_int8, "codebook_int8");
  check_npu(weight_scale, "weight_scale");
  check_npu(weight_scale_quant, "weight_scale_quant");
  check_npu(pertoken_scale, "pertoken_scale");

  auto x = x_int8.contiguous();
  auto indices = indices_ng_u8.contiguous();
  auto codebook = codebook_int8.contiguous();
  auto ws = weight_scale.scalar_type() == at::kBFloat16 ? weight_scale.contiguous()
                                                         : weight_scale.to(at::kBFloat16).contiguous();
#ifdef VQ_KERNEL_FP16_ACC
  constexpr bool compiled_fp16_acc = true;
#else
  constexpr bool compiled_fp16_acc = false;
#endif
  // The compiled KFC library uses FP16 Fixpipe only for decode (M=1).
  // Prefill has its own B-NZ/INT32 path in the same binary.
  const bool fp16_acc = x_int8.size(0) == 1 &&
                        (compiled_fp16_acc ||
                         std::getenv("VQ_FUSED_FP16_ACC") != nullptr);
  const bool aic_direct_dataflow =
      std::getenv("VQ_FUSED_AIC_DIRECT_DATAFLOW") != nullptr;
  const bool allow_unsafe_aic_direct =
      std::getenv("VQ_FUSED_ALLOW_UNSAFE_AIC_DIRECT") != nullptr;
  const bool direct_dataflow =
      std::getenv("VQ_FUSED_DIRECT_DATAFLOW") != nullptr || aic_direct_dataflow;
  TORCH_CHECK(!aic_direct_dataflow || allow_unsafe_aic_direct,
              "VQ_FUSED_AIC_DIRECT_DATAFLOW is a precision-debug-only backend: "
              "its dav-c220-cube AIC task cannot execute the AIV Cast/Gather "
              "decode stage. Use the MIX/KFC backend, or set "
              "VQ_FUSED_ALLOW_UNSAFE_AIC_DIRECT=1 only for staged DumpTensor debugging.");
  const bool direct_native_n4096 =
      std::getenv("VQ_FUSED_DIRECT_NATIVE_N4096") != nullptr;
  const bool compact_multiblock =
      std::getenv("VQ_FUSED_EXPERIMENTAL_COMPACT_BLOCKS") != nullptr;
  TORCH_CHECK(!fp16_acc || weight_scale_quant.scalar_type() == at::kLong,
              "FP16 accumulator requires int64 weight_scale_quant packed by "
              "npu_trans_quant_param.");
  TORCH_CHECK(!direct_dataflow || fp16_acc,
              "VQ_FUSED_DIRECT_DATAFLOW requires VQ_FUSED_FP16_ACC=1: "
              "the direct C-TSCM path consumes packed Fixpipe dequant scales.");
  auto ws_quant = weight_scale_quant.contiguous();
  auto ps = pertoken_scale.scalar_type() == at::kBFloat16 ? pertoken_scale.contiguous()
                                                           : pertoken_scale.to(at::kBFloat16).contiguous();
  const int64_t m = x.size(0);
  const int64_t k = x.size(1);
  const int64_t n = indices.size(0);
  const int64_t groups = indices.size(1);
  TORCH_CHECK(!aic_direct_dataflow || m == 1,
              "pure-AIC direct backend currently supports M=1 only.");
  TORCH_CHECK(codebook.size(0) == 256 && codebook.size(1) == k,
              "initial fused kernel requires codebook [256,K].");
  TORCH_CHECK(groups > 0 && k == groups * 2,
              "initial fused kernel requires group_width=2.");
  TORCH_CHECK(k >= 32 && k % 32 == 0,
              "vq fused kernel requires K>=32 and K%32==0.");
  TORCH_CHECK(n >= 16 && n % 16 == 0,
              "vq fused kernel requires N>=16 and N%16==0.");
#ifndef VQ_KERNEL_AIV_GEMV
  TORCH_CHECK(m != 1 || n <= 4096,
              "M=1 fused kernel launch requires N<=4096; split larger N on host.");
#endif
  TORCH_CHECK(!fp16_acc || n <= 2048 || compact_multiblock,
              "FP16 accumulator requires per-launch N<=2048 unless "
              "VQ_FUSED_EXPERIMENTAL_COMPACT_BLOCKS=1 is enabled.");
  TORCH_CHECK(!direct_dataflow || (aic_direct_dataflow && n <= 4096) || n <= 2048 ||
                  (direct_native_n4096 && m == 1 && n <= 4096),
              "direct fused backend requires per-launch N<=2048, or "
              "VQ_FUSED_DIRECT_NATIVE_N4096=1 with M=1 and N<=4096.");
  TORCH_CHECK(!direct_native_n4096 || direct_dataflow,
              "VQ_FUSED_DIRECT_NATIVE_N4096 requires "
              "VQ_FUSED_DIRECT_DATAFLOW=1.");
  TORCH_CHECK(!direct_native_n4096 || n <= 2048 || block_dim == 20,
              "native direct N>2048 requires block_dim=20 on Ascend910B.");
  TORCH_CHECK(ws.numel() == n && ws_quant.numel() == n && ps.numel() == m,
              "scale shape mismatch.");
  TORCH_CHECK(block_dim >= 1 && block_dim <= 20,
              "vq fused block_dim must be in [1, 20] on Ascend910B.");

#ifdef VQ_KERNEL_AIV_GEMV
  {
  // The AIV GEMV binary is a decode-only backend.  It keeps decoded weights
  // and FP32 accumulators in UB and therefore needs neither Cube tiling nor a
  // per-core GM workspace.  One CLI MIX core corresponds to two physical AIV
  // cores on 910B; use both for the N partition.
  TORCH_CHECK(m == 1,
              "zero-intermediate-GM AIV GEMV backend currently requires M=1.");
  TORCH_CHECK(k % 256 == 0,
              "AIV GEMV backend currently requires K%256==0.");
  VqFusedQuantMatmulTilingData aiv_t{};
  aiv_t.m = 1;
  aiv_t.n = static_cast<uint32_t>(n);
  aiv_t.k = static_cast<uint32_t>(k);
  aiv_t.groups = static_cast<uint32_t>(groups);
  aiv_t.codebookSize = 256;
  aiv_t.groupWidth = 2;
  aiv_t.blockDim = static_cast<uint32_t>(
      std::min<int64_t>(2 * block_dim, n / 16));
  if (const char* debug_stage = std::getenv("VQ_FUSED_DEBUG_STAGE")) {
    aiv_t.reserved = static_cast<uint32_t>(std::strtoul(debug_stage, nullptr, 10));
    TORCH_CHECK(aiv_t.reserved <= 7U,
                "AIV GEMV only supports debug stages 1 (gathered vector), "
                "2 (first-K vector accumulator), 3 (gathered scalar readback), "
                "and 4 (gathered UB-to-UB staging).");
  }
  auto aiv_t_cpu = at::from_blob(&aiv_t, {static_cast<long>(sizeof(aiv_t))},
                                  at::TensorOptions().dtype(at::kByte)).clone();
  auto aiv_t_npu = aiv_t_cpu.to(x.device(), false);
  auto y = at::empty({1, n}, x.options().dtype(at::kBFloat16));
  auto workspace = at::empty({1}, x.options().dtype(at::kByte));
  auto stream = c10_npu::getCurrentNPUStream().stream();
  uint32_t ret = aclrtlaunch_vq_fused_quant_matmul_custom(
      aiv_t.blockDim, stream, const_cast<void*>(x.data_ptr()),
      const_cast<void*>(indices.data_ptr()), const_cast<void*>(codebook.data_ptr()),
      const_cast<void*>(ws.data_ptr()), const_cast<void*>(ws_quant.data_ptr()),
      const_cast<void*>(ps.data_ptr()), y.data_ptr(), workspace.data_ptr(),
      aiv_t_npu.data_ptr());
  TORCH_CHECK(ret == 0, "AIV GEMV launch failed, ret=", ret);
  return y;
  }
#endif

  VqFusedQuantMatmulTilingData t{};
  t.m = static_cast<uint32_t>(m);
  t.n = static_cast<uint32_t>(n);
  t.k = static_cast<uint32_t>(k);
  t.groups = static_cast<uint32_t>(groups);
  t.codebookSize = 256;
  t.groupWidth = 2;
  if (const char* debug_stage = std::getenv("VQ_FUSED_DEBUG_STAGE")) {
    t.reserved = static_cast<uint32_t>(std::strtoul(debug_stage, nullptr, 10));
  }
  // B-NZ prefill remains an explicit experimental path: it is precise but is
  // currently slower than the validated weight-as-A KFC path at M=2048.
  if (std::getenv("VQ_FUSED_PREFILL_BNZ") != nullptr) {
    TORCH_CHECK(t.reserved == 0 || t.reserved == 100U,
                "VQ_FUSED_PREFILL_BNZ only supports debug stage 100.");
    t.reserved = t.reserved == 100U ? 301U : 300U;
  }
  if (fp16_acc) {
    TORCH_CHECK(t.reserved == 0 || (t.reserved >= 201U && t.reserved <= 210U),
                "VQ_FUSED_FP16_ACC only supports direct probe stages 201..210.");
    if (t.reserved == 0) {
      t.reserved = 200U;
    }
  }
  // K must be 32-aligned and the partition quantum must be 16-aligned for NZ.
  // The slab decoder no longer allocates tileN*K in UB; tileN only controls
  // the N partition quantum.  Fine-grained tileN=16 balances the common
  // N<=2048 decode cases; for N=4096 keep the previously validated 32/64-row
  // partition because coreN=208 from tileN=16 is not stable in this Matmul
  // tiling configuration.
  const int64_t aligned_k = (k + 31) / 32 * 32;
  // Keep the validated large-N partition quantum independent of K.  tileN=128
  // enters a different KFC/Matmul schedule and hangs for the long-K=11008
  // projection, while tileN=32 is the validated path for N>2048.
  // The no-accumulator-GM backend keeps C in TSCM.  Do not reuse one KFC
  // Matmul object across several N tiles: SetQuantVector/GetTensorC local
  // state is not safely retargetable on DAV 220.  Assign one aligned tile to
  // each physical MIX core instead.
  int64_t tile_n = direct_dataflow
      ? ((n + block_dim - 1) / block_dim + 15) / 16 * 16
      : (n <= 2048 ? 16 : 32);
  if (const char* tile_n_env = std::getenv("VQ_FUSED_TILE_N")) {
    tile_n = static_cast<int64_t>(std::strtoll(tile_n_env, nullptr, 10));
    const int64_t max_tile_n = direct_dataflow ? 256 : 128;
    TORCH_CHECK(tile_n >= 16 && tile_n <= max_tile_n && tile_n % 16 == 0,
                "VQ_FUSED_TILE_N must be 16-aligned and <=", max_tile_n, ".");
    tile_n = std::min<int64_t>(tile_n, std::max<int64_t>(16, (n / 16) * 16));
  }
  TORCH_CHECK(!(n > 2048 && tile_n == 16),
              "VQ_FUSED_TILE_N=16 is not supported for N>2048 by the current Matmul tiling.");
  t.tileN = static_cast<uint32_t>(tile_n);
  const int64_t n_tiles = (n + tile_n - 1) / tile_n;
  const int64_t logical_cores = std::min<int64_t>(block_dim, n_tiles);
  TORCH_CHECK(!direct_native_n4096 || !direct_dataflow || n <= 2048 ||
                  n_tiles <= block_dim,
              "native N=4096 direct path requires at most one N tile per "
              "physical core; got n_tiles=", n_tiles,
              ", block_dim=", block_dim, ". Increase block_dim or tileN.");
  const int64_t tiles_per_core = (n_tiles + logical_cores - 1) / logical_cores;
  // The physical MIX core count is capped at 20 on 910B.  For large N a single
  // physical core may own many N tiles, but the vector epilogue can only process
  // <=255 rows per Matmul result.  Keep the per-round chunk small and let the
  // kernel loop over several chunks inside one physical core.
  // M=1 decode does not need the large 2-D epilogue scratch. Assign every
  // physical core all of its N tiles in one Matmul call, avoiding the
  // precision-unsafe cross-chunk Matmul state and repeated MIX handshakes.
  int64_t max_core_n = (m == 1) ? 256 : 224;
  if (const char* value = std::getenv("VQ_FUSED_CORE_N")) {
    const int64_t requested = std::strtoll(value, nullptr, 10);
    TORCH_CHECK(requested >= 16 && requested <= 224 && requested % tile_n == 0,
                "VQ_FUSED_CORE_N must be a tile-aligned value in [16",
                ",224], got ", requested);
    max_core_n = requested;
  }
  const int64_t max_chunk_tiles = std::max<int64_t>(1, max_core_n / tile_n);
  const int64_t chunk_tiles = std::min<int64_t>(tiles_per_core, max_chunk_tiles);
  const int64_t core_n = std::min<int64_t>(n, chunk_tiles * tile_n);
  const int64_t aligned_core_n = (core_n + 15) / 16 * 16;
  const int64_t slab_k = std::min<int64_t>(
      aligned_k,
      std::min<int64_t>(1024, (128 * 1024 / aligned_core_n / 32) * 32));
  const int64_t decode_pair_blocks = (m == 1) ? 2 : 1;
  const int64_t decode_ub_bytes =
      aligned_core_n * slab_k +             // decoded K-major slab
      2 * 16 * 32 +                         // index ping-pong
      256 * decode_pair_blocks * 32 +       // codebook block(s)
      2 * 16 * decode_pair_blocks * 16 *
          static_cast<int64_t>(sizeof(uint32_t)) +
      2 * 16 * decode_pair_blocks * 16 *
          static_cast<int64_t>(sizeof(at::Half)) +
      decode_pair_blocks * 16 * static_cast<int64_t>(sizeof(int32_t)) +
      ((m > 1 && tile_n % 32 == 0 && aligned_core_n % 32 == 0) ? 32 * 32 : 0);
  const int64_t epilogue_n = (m == 1) ? core_n : aligned_core_n;
  const int64_t epilogue_matrix_elems = 16 * epilogue_n;
  const int64_t epilogue_ub_bytes =
      epilogue_matrix_elems * static_cast<int64_t>(fp16_acc ? 2 : 4) +
      (epilogue_matrix_elems + 16 + epilogue_n * 8) *
          static_cast<int64_t>(sizeof(float)) +
      (16 + epilogue_n + epilogue_matrix_elems + 16 * 16 +
       epilogue_matrix_elems) * static_cast<int64_t>(sizeof(at::BFloat16));
  constexpr int64_t kAivUbBytes = 192 * 1024;
  TORCH_CHECK(m == 1 || core_n <= 255,
              "vq fused repeat-vector epilogue requires per-core N<=255; got ", core_n,
              ". Increase --block-dim.");
  if (m == 1) {
    // Decode and epilogue belong to different AIV sub-blocks and therefore
    // have independent UB budgets.
    TORCH_CHECK(decode_ub_bytes <= kAivUbBytes,
                "vq fused M=1 decode UB budget exceeded: ", decode_ub_bytes,
                " bytes, limit=", kAivUbBytes,
                ". Increase --block-dim to reduce per-core N.");
    TORCH_CHECK(epilogue_ub_bytes <= kAivUbBytes,
                "vq fused M=1 epilogue UB budget exceeded: ", epilogue_ub_bytes,
                " bytes, limit=", kAivUbBytes,
                ". Increase --block-dim to reduce per-core N.");
  } else {
    TORCH_CHECK(decode_ub_bytes + epilogue_ub_bytes <= kAivUbBytes,
                "vq fused subBlock0 UB budget exceeded: decode=", decode_ub_bytes,
                " bytes, epilogue=", epilogue_ub_bytes, " bytes, limit=", kAivUbBytes,
                ". Increase --block-dim to reduce per-core N.");
  }
  t.blockDim = static_cast<uint32_t>(logical_cores);
  t.coreN = static_cast<uint32_t>(core_n);
  t.workspaceCoreStride = static_cast<uint32_t>(m * n);
  TORCH_CHECK(GenerateVqFusedTiling(t), "GenerateVqFusedTiling failed.");
  const int64_t cube_m_blocks =
      (core_n + static_cast<int64_t>(t.mmTilingData.baseM) - 1) / t.mmTilingData.baseM;
  const int64_t cube_n_blocks =
      (m + static_cast<int64_t>(t.mmTilingData.baseN) - 1) / t.mmTilingData.baseN;
  // IterateAll materializes one dense logical [coreN, M] accumulator.  This
  // also removes the ambiguous GetTensorC tile order when both output axes
  // contain multiple Cube blocks.
  const int64_t accumulator_elems = core_n * m;
  const int64_t accumulator_bytes = accumulator_elems * (fp16_acc ? 2 : 4);
  if (std::getenv("VQ_FUSED_PRINT_TILING") != nullptr) {
    auto debug_platform =
        platform_ascendc::PlatformAscendCManager::GetInstance();
    std::fprintf(stderr,
                 "VQ fused tiling: M=%u N=%u K=%u tileN=%u coreN=%u cores=%u hwAIC=%u hwAIV=%u baseM=%u baseN=%u baseK=%u "
                 "singleCoreM=%u singleCoreN=%u singleCoreK=%u iterateOrder=%u accBlocks=%ldx%ld\n",
                 t.m, t.n, t.k, t.tileN, t.coreN, t.blockDim,
                 debug_platform->GetCoreNumAic(),
                 debug_platform->GetCoreNumAiv(),
                 t.mmTilingData.baseM, t.mmTilingData.baseN,
                 t.mmTilingData.baseK, t.mmTilingData.singleCoreM,
                 t.mmTilingData.singleCoreN, t.mmTilingData.singleCoreK,
                 t.mmTilingData.iterateOrder, cube_m_blocks, cube_n_blocks);
  }
  auto y = at::empty({m, n}, x.options().dtype(at::kBFloat16));
  // Workspace layout (one region per core), all int32 for a single ABI:
  //   [0 .. workspaceCoreStride)              : dense accumulator [coreN, M]
  //   [workspaceCoreStride .. +weightCacheI32): complete int8 NZ weight cache
  // Decode all 16-row tiles into one stable cache before Cube.  This avoids the
  // Matmul full-load optimization reusing tile 0 when a tiny cache is rewritten.
  const int64_t aligned_n = aligned_core_n;
  const int64_t weight_cache_bytes = aligned_n * aligned_k;  // int8 NZ
  const int64_t weight_cache_i32 = (weight_cache_bytes + 3) / 4;
  constexpr int64_t kCubeWorkspaceAlignment = 512;
  // The NZ weight-cache itself, not only the per-core base, must start on a
  // 512-byte boundary. M=1 commonly has a 896-byte logical accumulator.
  const int64_t accumulator_region_bytes =
      (accumulator_bytes + kCubeWorkspaceAlignment - 1) /
      kCubeWorkspaceAlignment * kCubeWorkspaceAlignment;
  int64_t workspace_row_elems;
  at::ScalarType workspace_dtype;
  if (fp16_acc) {
    const int64_t core_payload_bytes =
        accumulator_region_bytes + weight_cache_bytes;
    workspace_row_elems =
        (core_payload_bytes + kCubeWorkspaceAlignment - 1) /
        kCubeWorkspaceAlignment * kCubeWorkspaceAlignment;
    t.workspaceCoreStride = static_cast<uint32_t>(workspace_row_elems); // bytes
    workspace_dtype = at::kByte;
  } else {
    // Preserve the validated INT32 ABI: stride is counted in int32 elements.
    // The kernel and Matmul KFC server both rely on this exact contract.
    workspace_row_elems = accumulator_elems + weight_cache_i32;
    t.workspaceCoreStride = static_cast<uint32_t>(workspace_row_elems);
    workspace_dtype = at::kInt;
  }
  // Serialize tiling only after the final per-core workspace stride is known.
  // Every logical MIX core receives one disjoint workspace region.
  auto tiling_cpu = at::from_blob(&t, {static_cast<long>(sizeof(t))},
                                  at::TensorOptions().dtype(at::kByte)).clone();
  auto tiling_npu = tiling_cpu.to(x.device(), false);
  auto workspace = at::empty(
      {logical_cores, workspace_row_elems}, x.options().dtype(workspace_dtype));
  auto stream = c10_npu::getCurrentNPUStream().stream();
  uint32_t ret = aclrtlaunch_vq_fused_quant_matmul_custom(
      static_cast<uint32_t>(logical_cores), stream,
      const_cast<void*>(x.data_ptr()), const_cast<void*>(indices.data_ptr()),
      const_cast<void*>(codebook.data_ptr()), const_cast<void*>(ws.data_ptr()),
      const_cast<void*>(ws_quant.data_ptr()),
      const_cast<void*>(ps.data_ptr()), y.data_ptr(), workspace.data_ptr(), tiling_npu.data_ptr());
  TORCH_CHECK(ret == 0, "aclrtlaunch_vq_fused_quant_matmul_custom failed, ret=", ret);
  return y;
}



PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef VQ_KERNEL_FP16_ACC
  m.def("uses_fp16_acc", []() { return true; });
#else
  m.def("uses_fp16_acc", []() { return false; });
#endif
#ifdef VQ_KERNEL_AIV_GEMV
  m.def("uses_aiv_gemv", []() { return true; });
#else
  m.def("uses_aiv_gemv", []() { return false; });
#endif
  m.def(
      "forward",
      &quant_group_matmul_forward,
      py::arg("x_int8"),
      py::arg("weight_nz_int8"),
      py::arg("scale_f32"),
      py::arg("pertoken_scale_f32"),
      py::arg("block_dim") = 8,
      py::arg("parall_num") = 4);
  m.def(
      "forward_int8",
      &quant_group_matmul_forward_int8,
      py::arg("x_int8"),
      py::arg("weight_nz_int8"),
      py::arg("scale_f32"),
      py::arg("pertoken_scale_f32"),
      py::arg("bias_int8") = at::Tensor(),
      py::arg("block_dim") = 8,
      py::arg("parall_num") = 4);
  m.def(
      "vq_fused_forward",
      &vq_fused_quant_matmul_forward,
      py::arg("x_int8"), py::arg("indices_ng_u8"), py::arg("codebook_int8"),
      py::arg("weight_scale"), py::arg("weight_scale_quant"),
      py::arg("pertoken_scale"),
      py::arg("block_dim") = 20);
}
