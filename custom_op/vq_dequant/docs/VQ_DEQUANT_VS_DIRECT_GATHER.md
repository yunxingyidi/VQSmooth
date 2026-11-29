# VqDequant 相对直接 Gather 的优化设计

## 1. 文档信息

| 项目 | 内容 |
|---|---|
| 算子 | `VqDequant` |
| 功能 | 根据 VQ 索引和码本恢复二维 INT8/BF16 权重 |
| 主要优化场景 | `C=256`、`D=2`、INT8 |
| 目标设备 | Ascend 910B，DAV_2201 / arch22 |
| 对比基线 | PyTorch `torch.gather` 直接实现 |
| 文档版本 | 1.0 |
| 更新日期 | 2026-08-27 |

### 修订记录

| 版本 | 日期 | 修改内容 |
|---|---|---|
| 1.0 | 2026-08-27 | 说明 VqDequant 相对直接 Gather 的数据流、关键优化与性能收益 |

## 2. 算子语义

输入和输出为：

- `indices`: `uint8 [N,G]`，每个元素表示一个码字编号；
- `codebook`: `int8|bfloat16 [C,K]`，其中 `C <= 256`；
- `output`: 与 codebook 同类型的 `[N,K]` 稠密权重；
- `D = K/G`，表示每个 group 包含的连续元素数。

计算公式如下：

```text
output[n, g*D+d] = codebook[indices[n,g], g*D+d]
```

生产模型主要采用 `C=256,D=2,INT8`。此时一个索引选择码本中的两个相邻
INT8 元素。

## 3. 直接 Gather 基线

PyTorch 直接实现通常需要先扩展索引，再沿 codebook 的码字维执行 Gather。
其概念流程如下：

```text
indices [N,G]
  -> 扩展为每个 group 的 D 个元素
  -> 构造与输出 [N,K] 对应的 gather index
  -> torch.gather(codebook, index)
  -> output [N,K]
```

这种实现语义直观，但对本场景存在以下开销：

1. Gather 前后由多个框架算子组成，存在额外调度和中间 Tensor。
2. 索引扩展按输出元素工作；`D=2` 时，同一码字索引被重复处理两次。
3. 通用 Gather 不知道 codebook tile 会被同一 AIV core 的多行输出重复使用。
4. 数据布局和分块不是针对 `C=256,D=2` 以及 Ascend UB 容量设计的。
5. 完整计算缺少面向本算子的 GM→UB、Vector、UB→GM 一体化流水。

在 q_proj `[4096,4096]` 场景中，记录的 PyTorch `torch.gather` 延迟为
`12.4514 ms`；down_proj `[4096,11008]` 为 `33.4734 ms`。

## 4. 优化后的总体数据流

最终实现将索引准备、码本搬运、offset 计算、Gather 和结果写回放进一个
AscendC Kernel：

```text
预排布 indices [N,G]
        │
        ├── DataCopyPad ──────────────┐
        │                             ▼
codebook [C,K] ──按 G tile搬入──▶ UB codebook tile
                                      │
indices: uint8                         │
  -> Cast(fp16)                        │
  -> Cast(int32)                       │
  -> ShiftLeft: index * row_stride     │
  -> Add: + group_offset               │
  -> uint32 byte offsets ──────────────┤
                                      ▼
                     packed int16 Vector Gather
                                      │
                                      ▼
                              UB output tile
                                      │
                               DataCopyPad
                                      ▼
                               GM output [N,K]
```

Host 侧按 N 维分配 AIV core，Kernel 内以 `G tile -> N tile` 的循环顺序执行，
使一个 codebook tile 能被当前 core 负责的所有 N tile 复用。

## 5. 关键优化

### 5.1 索引预排布为 `[N,G]`

旧 checkpoint 的索引布局是 `[G,N]`。Kernel 按输出行 N 切分时，从 `[G,N]`
读取一个 `N tile × G tile` 会产生跨步访问。因此模型加载阶段只做一次：

```python
indices = indices.transpose(0, 1).contiguous()
```

运行时只保留 `[N,G]`，使每行 group 索引连续，可用 `DataCopyPad` 批量搬入 UB。

仅改变布局并不会显著加速 Gather：q_proj 从 `3.5829 ms` 变为 `3.5766 ms`。
它的真正价值是为后续 offset 向量化创造连续输入条件。

### 5.2 多核 N 维切分与 UB 二维分块

Host Tiling 按输出行划分 AIV core：

```text
usedCores   = min(N, AIV core count)
rowsPerCore = ceil(N / usedCores)
nTile       = 128
gTile       = min(G, floor(64 / D))
```

每个 core 处理连续 N 行，Kernel 再沿 N 和 G 分块。`gTile` 保证每个 codebook
行的 tile 不超过 64 个元素：INT8 为 64 B，BF16 为 128 B；完整
`[C,gTile,D]` codebook tile 在 BF16 场景也不超过约 32 KiB。

这样做带来两个效果：

- indices、codebook 和 output 通过块搬运在 GM 与 UB 之间传输；
- 消除从 GM 逐元素 `GetValue/SetValue` 的低效访问。

早期仅完成多核和 UB 分块后，q_proj 已从约 `46.7 ms` 降到 `9.525 ms`，但
UB 内仍逐元素处理，profiling 中 scalar ratio 高达 `99.20%`。

### 5.3 将 D=2 的两个 INT8 打包为一个 INT16

主路径中 `D=2`，一个 `(n,g)` 索引对应两个相邻 INT8：

```text
codebook[index, g*2 : g*2+2]
```

实现将 codebook 和 output reinterpret 为 INT16，一次 Gather 一个 INT16，等价
获取两个相邻 INT8：

```cpp
Gather(outputLocal.ReinterpretCast<int16_t>(),
       codebookLocal.ReinterpretCast<int16_t>(),
       offsetLocal, 0, nCount * gCount);
```

因此 offset 数和 Gather 元素数由 `N*G*2` 降为 `N*G`。仅采用 packed Gather
后，q_proj 从 `9.525 ms` 降至 `3.5755 ms`，约提升 `2.66x`。

### 5.4 向量化构造 Gather byte offset

packed Gather 后的主要瓶颈仍不是 Gather 本身，而是使用双层标量循环构造
每个 `(n,g)` 的 offset。profiling 的 scalar ratio 仍为 `97.30%`。

对 UB 内按 tile 排布的 codebook，byte offset 为：

```text
offset[n,g] = indices[n,g] * groupElems + g * 2
```

其中 D=2 快路径的 `groupElems` 为 32 或 64，可将乘法替换为左移 5 或 6 位。
最终使用如下 Vector 流水：

```text
uint8 indices
  -> Cast(CAST_NONE) -> fp16
  -> Cast(CAST_RINT) -> int32
  -> ShiftLeft(5 or 6)
  -> Add(groupOffset)
  -> uint32 Gather byte offsets
```

`Add` 仍按 N 行发射，但每行的 G 个 offset 由 Vector 指令一次完成，不再逐元素
执行地址计算。该优化消除了早期版本最主要的 scalar bound。

### 5.5 group offset 常驻 UB

对于 D=2：

```text
groupOffset[g] = g * 2
```

它与 N tile 和当前 G tile 的绝对起点无关，因此每个 core 在进入主循环前只构造
一次，并在整个 Kernel 生命周期内驻留 UB，避免对每个 `(N tile,G tile)` 重建。

### 5.6 调整循环顺序以复用 codebook tile

早期循环顺序为：

```text
for N tile:
    for G tile:
        load codebook tile
        decode
```

最终改为：

```text
for G tile:
    load codebook tile once
    for N tile owned by this core:
        load indices
        decode
        write output
```

codebook 对所有输出行只读且相同。将 G 放到外层后，一个 codebook tile 搬入 UB
一次即可服务当前 core 的所有 N tile。该优化对每核包含多个 N tile 的大 N
场景更明显，例如 OPT FC1 的 `N=16384`。

### 5.7 块写回与通用回退

输出 tile 使用 `DataCopyPad` 按多行连续块写回，避免逐元素 MTE3 写回。

优化快路径的触发条件是：

```text
dtype == INT8 && codebook_size == 256 && group_width == 2
&& 当前 G tile 完整
```

BF16、`C<256`、`D!=2` 和尾部不完整 G tile 进入 scalar 通用路径。这样既保留
主模型的高性能，也维持算子原有输入范围和越界索引保护语义。

## 6. 为什么最终实现优于直接 Gather

| 对比维度 | PyTorch 直接 Gather | 优化后的 VqDequant |
|---|---|---|
| 调度 | 多个框架算子 | 单个 AscendC Kernel |
| 索引工作量 | 通常扩展到 N×K | D=2 时每组一个 offset，即 N×G |
| 数据粒度 | 通用逐元素 Gather | 一个 INT16 对应两个 INT8 |
| offset 计算 | 通用索引构造 | Cast + ShiftLeft + Add 向量流水 |
| GM 访问 | 由通用算子决定 | indices/codebook/output 分块搬运 |
| codebook 复用 | 无算子专属复用 | G 外层循环，tile 常驻 UB |
| 并行方式 | 框架自动调度 | 按 N 行显式多 AIV core 切分 |
| 尾块与通用类型 | 通用支持 | 快路径加 scalar 回退 |

关键结论是：性能收益并非单独来自 Gather 指令，而是来自“减少 Gather 数量、
向量化 offset、UB 数据复用和块搬运”的组合。若只把两个 INT8 打包后直接
Gather，而 offset 仍逐元素生成，Kernel 仍会被 Scalar 流水限制。

## 7. 性能结果与口径

### 7.1 相对 PyTorch 直接 Gather

| 场景 | PyTorch `torch.gather` | 最终 AscendC | 加速比 |
|---|---:|---:|---:|
| q_proj `[4096,4096]` | 12.4514 ms | 0.2508 ms | 49.65x |
| down_proj `[4096,11008]` | 33.4734 ms | 0.6689 ms | 50.04x |

### 7.2 相对“packed Gather + 标量 offset”

| 场景 | 标量 offset 版本 | 最终向量 offset 版本 | Kernel 加速比 |
|---|---:|---:|---:|
| q_proj | 3.5766 ms | 0.2508 ms | 14.26x |
| down_proj | 9.6088 ms | 0.6689 ms | 14.37x |

### 7.3 Pipeline 变化

q_proj 最终 profiling：

| 指标 | 结果 |
|---|---:|
| median Task Duration | 241.905 us |
| Vector ratio | 52.8%–55.1% |
| Scalar ratio | 41.4%–43.2% |
| MTE2 ratio | 32.2%–34.9% |
| MTE3 ratio | 13.3%–14.1% |

早期 packed Gather 版本的 Scalar ratio 为 `97.30%`。最终版本没有单一流水线
超过 80%，说明 offset 向量化已解除明确的 Scalar 瓶颈。PipeUtilization 各项
可能重叠，不能直接相加。

上述数据均来自仓库已有 benchmark 和 profiling 记录；Python/custom 加速比与
Kernel 迭代加速比使用不同基线，不应混用。

## 8. 正确性与适用边界

已记录的正确性验证包括：

| 用例 | 结果 |
|---|---|
| q_proj INT8 主形状 | PASS，逐元素完全相等 |
| down_proj INT8 主形状 | PASS，逐元素完全相等 |
| INT8，`C=64` 通用回退 | PASS |
| BF16，`C=64` 通用回退 | PASS |
| `G=65`，包含不完整尾块 | PASS |
| 旧 `[G,N]` checkpoint 转换 | PASS |
| 新 `[N,G]` checkpoint | PASS |

当前算子仍是 standalone 反量化：完整稠密权重会写回 GM，后续 MatMul 再次从
GM 读取。进一步优化方向是融合 VQ lookup 和低精度 MatMul，使解码后的权重
tile 直接进入 L1/Cube，消除完整 dense weight 的物化和额外带宽。

## 9. 关键代码位置

| 内容 | 文件 |
|---|---|
| Host Tiling、多核 N 切分、UB tile 大小 | `op_host/arch22/vq_dequant_tiling.cpp` |
| D=2 packed Gather、offset 向量化、codebook 复用 | `op_kernel/arch22/vq_dequant.h` |
| NZ 直出优化 | `op_kernel/arch22/vq_dequant_nz.h` |
| 完整 profiling 与迭代记录 | `docs/VQ_DEQUANT_OPTIMIZATION.md` |
| 算子接口和使用方式 | `README.md` |

