# VqDequant Profiling 与性能优化记录

> 历史 profiling 明细已清理，优化结论和表格保留供参考。

> 历史测试结果保留供参考，旧 benchmark 和 profiling 脚本及其调用命令已移除，后续重新编写。

## 1. 文档信息

| 项目 | 内容 |
|---|---|
| 算子 | `VqDequant` |
| 功能 | 根据压缩索引和码本恢复二维 INT8/BF16 权重 |
| 目标设备 | Ascend 910B，DAV_2201 / arch22 |
| 主要优化场景 | `codebook_size=256`、`group_width=2`、INT8 |
| Profiling 工具 | `msprof`，PipeUtilization 等指标组 |
| 更新日期 | 2026-07-13 |

### 修订记录

| 版本 | 日期 | 内容 |
|---|---|---|
| 1.0 | 2026-07-13 | 记录融合前 standalone VQ 反量化算子的 profiling、优化过程和最终结果 |
| 1.1 | 2026-08-08 | 将 codebook tile 和 D=2 group offset 外提复用，补充 OPT-6.7B 整网 profiling |

## 2. 算子语义

当前运行时使用预排布索引：

- `indices`: `uint8 [N,G]`
- `codebook`: `int8|bfloat16 [C,K]`
- `weight`: 与 codebook 相同 dtype，形状为 `[N,K]`
- `D = K/G`

计算公式为：

```text
weight[n, g*D+d] = codebook[indices[n,g], g*D+d]
```

模型中的旧 checkpoint 使用 `[G,N]`。加载时仅执行一次
`transpose(0,1).contiguous()`，随后只保留 `[N,G]` 压缩索引，不生成或缓存
dense W8A8 权重。`GroupQLinear._version=2` 用于区分新旧 checkpoint 布局。

## 3. 测试方法

### 3.1 主要形状

| 场景 | `N` | `K` | `G` | `C` | `D` |
|---|---:|---:|---:|---:|---:|
| Llama q_proj | 4096 | 4096 | 2048 | 256 | 2 |
| Llama down_proj | 4096 | 11008 | 5504 | 256 | 2 |

### 3.2 Benchmark 口径

- 使用 `torch.npu.synchronize()` 包围计时区间。
- 先 warm-up，再执行多个 repeat 和 round，报告 median。
- Python 参考实现使用 `torch.gather`。
- custom op 稳态计时不包含索引预排布。
- 索引预排布作为独立项目计时，避免把一次性初始化成本混入 Kernel。
- correctness 使用逐元素完全相等检查，INT8/BF16 均要求 `max_abs_error=0`。


历史 down_proj 测试参数：

```text
--in-features 11008 --out-features 4096 --groups 5504
```

## 4. Profiling 与优化过程

### 4.1 初始实现：直接 GM 标量访问

初始 Kernel 根据每个输出元素执行码本查找，并通过标量方式直接访问 GM。
这种实现虽然避免了 Python 算子链，但没有形成有效的块搬运和向量计算。

测得延迟：

| 场景 | 初始 AscendC |
|---|---:|
| q_proj | 约 46.7 ms |
| down_proj | 约 123.3 ms |

主要问题：

1. 每个元素都包含索引读取、地址计算和码本读取。
2. GM 访问粒度过小，无法有效利用 MTE2。
3. 输出逐元素写回，无法形成连续 MTE3 搬运。
4. scalar 指令数量与输出元素数量近似线性增长。

### 4.2 第一轮：多核 N 维切分与 UB 分块

Host Tiling 改为按输出行 `N` 分核，每个 AIV 核负责连续行区间：

```text
rowsPerCore = ceil(N / usedCores)
nTile       = 128
gTile       = min(G, floor(64 / D))
```

Kernel 将 indices、codebook tile 搬入 UB，在 UB 中完成查表，再通过跨步
`DataCopyPad` 写回 `[N,K]` 输出。

该版本的 q_proj profiling 结果：

| 指标 | 结果 |
|---|---:|
| Task Duration | 9525.25 us |
| scalar ratio | 99.20% |
| MTE2 ratio | 0.80% |
| MTE3 ratio | 0.30% |

结论：GM 标量访问被移除后性能明显改善，但 UB 内仍通过
`LocalTensor::GetValue/SetValue` 逐元素恢复权重，形成明确的
**SCALAR BOUND**。对应原始结果位于
[`round_002/summary.txt`](perf/round_002/summary.txt)。

### 4.3 第二轮：D=2 的 packed Gather

主模型满足 `D=2`，两个相邻 INT8 可以 reinterpret 为一个 INT16。优化路径先为
每个 `(n,g)` 生成一个字节 offset，再执行一次 Gather：

```text
offset[n,g] = indices[g,n] * groupElems + g * 2
output_int16 = Gather(codebook_int16, offset)
```

该优化将两个输出元素的标量 Get/Set 替换为一次向量 Gather。

q_proj profiling：

| 指标 | 第一轮 | packed Gather |
|---|---:|---:|
| Task Duration | 9525.25 us | 3575.531 us |
| vec ratio | 0% | 1.00% |
| scalar ratio | 99.20% | 97.30% |
| MTE2 ratio | 0.80% | 2.00% |
| MTE3 ratio | 0.30% | 0.90% |

延迟下降约 2.66 倍，但仍是 **SCALAR BOUND**。原因是 Gather 的
`uint32` offset 仍通过双层循环逐元素构造。对应结果位于
[`round_003/summary.txt`](perf/round_003/summary.txt)。

### 4.4 第三轮实验：仅将 indices 重排为 `[N,G]`

原布局 `[G,N]` 对按 N 维处理的 Kernel 是跨步访问，因此测试了模型加载时一次性
重排为 `[N,G]`。

| 场景 | 重排前 Kernel | 仅重排后 Kernel | 一次性 NPU 重排 |
|---|---:|---:|---:|
| q_proj | 3.5829 ms | 3.5766 ms | 0.0428 ms |
| down_proj | 9.6091 ms | 9.6088 ms | 0.0938 ms |

结论：重排成本很低，但**单纯改变布局几乎没有稳态收益**。这证明性能瓶颈不是
indices 的跨步搬运，而是逐元素 offset 构造。因此布局改动只有在能够进一步
向量化 offset 时才值得保留。

### 4.5 第四轮：预排布 + Gather offset 向量化

`[N,G]` 使一个 `nTile × gTile` 的索引块在 UB 中连续排列。利用这一点，将
offset 生成改为以下向量流水：

```text
uint8 indices
    │ Cast(CAST_NONE)
    ▼
fp16 indices
    │ Cast(CAST_RINT)
    ▼
int32 indices
    │ ShiftLeft(5 or 6): index * groupElems
    │ Add(groupOffset):  + g * 2
    ▼
uint32 Gather offsets
    │ Gather packed int16
    ▼
two adjacent int8 outputs per offset
```

其中 `groupElems` 在 D=2 主路径为 32 或 64，因此乘法可分别使用左移 5 位或
6 位实现。`g*2` 模板每个 group tile 只生成一次，然后逐行执行向量 Add。

该路径的触发条件为：

```text
codebook_size == 256 && dtype == int8 && group_width == 2
```

不满足条件以及最后一个不完整 group tile 使用通用 scalar 回退，以保证 INT8、
BF16、小 codebook 和非对齐 group 数的正确性。

### 4.6 第五轮：codebook tile 与 group offset 外提复用

原 ND Kernel 的循环顺序为 `N tile -> G tile`，因此一个 core 处理多个 N tile
时，会为每个 `(N,G)` tile 重复从 GM 加载相同的 codebook tile，并重复构造
D=2 的 `g*2` group offset。

本轮改为：

```text
build group offset once
for each G tile:
    load codebook tile once and keep it in UB
    for each N tile owned by this core:
        load indices
        decode and write output
```

该修改没有改变 Host Tiling、算子接口和输出布局。`N=4096` 时每个 core 通常
只有一个 N tile，收益较小；`N=16384` 的 OPT FC1 每个 core 有多个 N tile，
可以直接减少重复 codebook 搬运。

## 5. 最终性能结果

### 5.1 Python 与最终 AscendC 对比

| 场景 | Python `torch.gather` | 最终 AscendC | Python/custom |
|---|---:|---:|---:|
| q_proj | 12.4514 ms | **0.2508 ms** | **49.65x** |
| down_proj | 33.4734 ms | **0.6689 ms** | **50.04x** |

相对于 packed Gather 但标量构造 offset 的版本：

| 场景 | 优化前 | 优化后 | Kernel 加速 |
|---|---:|---:|---:|
| q_proj | 3.5766 ms | **0.2508 ms** | **14.26x** |
| down_proj | 9.6088 ms | **0.6689 ms** | **14.37x** |

### 5.2 最终 PipeUtilization

q_proj 的 msprof 结果：

| 指标 | 范围 |
|---|---:|
| median Task Duration | 241.905 us |
| vec ratio | 52.8%–55.1% |
| scalar ratio | 41.4%–43.2% |
| MTE2 ratio | 32.2%–34.9% |
| MTE3 ratio | 13.3%–14.1% |

按照 MTE2/Cube/Vector/Fixpipe/MTE3/Scalar 单管线超过 80% 的判定规则，当前没有
单一 pipeline 超过阈值，原先 97.3% scalar 的瓶颈已经消除。各流水线比例可能
存在执行重叠，不应将其简单相加。

原始数据和摘要：

- [`round_004/summary.txt`](perf/round_004/summary.txt)
- `msprof_prepacked_v1/PROF_GROUP_20260713_164212/`

### 5.3 OPT-6.7B codebook 复用结果

Ascend 910B3、INT8、`C=256,D=2` 的独立 benchmark：

| 权重形状 `[N,K]` | 优化后 median | 输出带宽 | 正确性 |
|---|---:|---:|---|
| `[4096,4096]` | 0.2340 ms | 66.77 GiB/s | PASS，max error=0 |
| `[16384,4096]` | 0.7216 ms | 86.61 GiB/s | PASS，max error=0 |
| `[4096,16384]` | 0.9053 ms | 69.04 GiB/s | PASS，max error=0 |

在固定两步路径 `VqDequant -> npu_quant_matmul` 下，对 OPT-6.7B 的
`batch=1,input_length=128` 重新采集整网 profiling：

| 指标 | 修改前 | 修改后 | 加速比 |
|---|---:|---:|---:|
| Prefill VQ 解码 | 91.892 ms | 83.097 ms | 1.11x |
| Decode VQ 解码/token | 91.602 ms | 82.735 ms | 1.11x |
| Decode 总设备算子时间/token | 123.559 ms | 114.907 ms | 1.08x |

修改后每个 Decode token 仍调用 192 次 VqDequant，调用语义与修改前一致。
本轮原始 trace 位于 `/tmp/vqsmooth_vq_dequant_reuse_clean_20260808`，阶段报告为
`docs/performance/archive/vq_dequant_reuse_b1_l128.md`。

`round_001` 误选中了 correctness 阶段的 `ReduceMax`，不是 VqDequant 数据，不能
用于本算子的性能结论。

## 6. 正确性与兼容性验证

已完成以下验证：

| 用例 | 结果 |
|---|---|
| q_proj INT8 主形状 | PASS，完全相等 |
| down_proj INT8 主形状 | PASS，完全相等 |
| INT8，`C=64` 通用回退 | PASS |
| BF16，`C=64` 通用回退 | PASS |
| `G=65`，包含不完整尾块 | PASS |
| 旧 `[G,N]` 非方形 checkpoint 加载 | PASS |
| 新 v2 方形 `[N,G]` checkpoint 加载 | PASS |

## 7. 构建与安装

```bash
export ASCEND_HOME_PATH=/home/zhangtairan/Ascend/cann-8.5.1
source "$ASCEND_HOME_PATH/set_env.sh"

cd vq_dequant_op
bash build.sh --soc=ascend910b -j8
bash build/custom_opp_openEuler_aarch64.run \
  --quiet --install-path="$ASCEND_HOME_PATH/opp"
cmake --build torch_adapter/build -j8
```

## 8. Profiling 复现

为避免 Python correctness 中的 `ReduceMax` 干扰算子选择，profiling 必须使用
`--custom-only`：


注意：msprof 要求输出目录不能对 group 可写，因此需要 `umask 027`。当前外部
`msprof_perf_summary.py` 在第 760 行存在未闭合 f-string，本轮 `round_004` 的
数据直接从 PipeUtilization 的 `op_summary_*.csv` 读取。

## 9. 关键代码位置

| 内容 | 文件 |
|---|---|
| `[N,G]` 索引及旧 checkpoint 转换 | `Smoothquant/group_quant.py` |
| Host Tiling 与 N 维多核切分 | `op_host/arch22/vq_dequant_tiling.cpp` |
| UB 搬运、offset 向量化、Gather | `op_kernel/arch22/vq_dequant.h` |

## 10. 后续优化方向

standalone 反量化已经从明确的 scalar bound 降到约 0.25/0.67 ms，但它仍会将
完整 INT8 权重写入 GM，后续 W8A8 MatMul 又需要重新从 GM 读取，存在中间权重
物化和额外带宽开销。

下一阶段应重新编写整网性能测试，验证端到端收益，然后设计
VQ lookup 与低精度 MatMul 的融合路径，使解码后的权重 tile 直接进入 Cube/L1，
避免完整 dense 权重落入 GM。当前 `[N,G]` 布局和 D=2 packed lookup 可以作为
融合 Kernel 的输入布局与解码基础。
