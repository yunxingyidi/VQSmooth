# Llama 2 7B 的 VQ 解码优化：从 0.297 到 33 tok/s

在昇腾 910B3 上，最初的实现每生成一个 token 都要从码本还原 224 个投影的 BF16 权重，实测 **0.2974 tok/s（3.36 秒/token）**。当前实现保留压缩权重，直接查预乘表做投影，实测 **32.83～33.17 tok/s（30.46～30.15 ms/token）**。按历史端点计算，吞吐约为最初的 **110～112 倍**。常见的“23 tok/s”已经是完成图回放、Split-K 和多轮核内优化后的成绩。[最初基线](../../reports/vq_a8_kv_uncached.json) · [最终卡 0](../../reports/vq_row_reduce_integrated_0.json) · [最终卡 3](../../reports/vq_row_reduce_integrated_3.json)

各阶段使用 Llama 2 7B、SmoothQuant α=0.8、256 项 BF16 权重码本、沿输入维度每 2 个权重一组，以及逐 token 对称 INT8 激活量化。下文的解码吞吐均指 batch 1、2048-token 提示词之后生成 token 的速度。早期每轮测 8 或 12 步，中期常测 64 步，最终每轮计时 63 个贪心解码步。表中收益优先使用同一实验内的对照；历史端点的倍数仅用于描述整体进展，各行百分比不能连乘。

## 一、先解决每个 token 都要展开权重的问题

| 阶段 | 实现变化 | 整网解码吞吐与结论 |
|---|---|---|
| 最初的 VQ | 每层按索引取出二维码字，写成完整 BF16 权重矩阵，再做单 token 矩阵向量乘。下一步生成时重新展开。 | 最早记录为 **0.2976 tok/s**；修复 attention 对历史 KV 的使用并核验缓存后为 **0.2974 tok/s**。后者作为起点。缓存已展开的 BF16 权重可达 **7.16 tok/s**，代价是让稠密权重常驻显存。[早期记录](../../reports/vq_a8_eval.json) · [KV 已核验](../../reports/vq_a8_kv_uncached.json) · [稠密权重缓存对照](../../reports/vq_a8_kv_cached.json) |
| 向量化反量化 + BF16 GEMV | 用 Ascend C 向量查表，将相邻的两个 BF16 权重作为一个 32 位单元取出，再交给 BF16 矩阵乘。 | 无稠密权重缓存时达到 **6.15 tok/s**，约为起点的 **20.7 倍**。Q 投影单次反量化从 **8.83 降到 0.34 ms**，up 从 **23.32 降到 0.61 ms**。这是早期最大的提升。[原始单层](../../reports/vq_lut_original.json) · [向量化单层](../../reports/vq_lut_packed.json) · [整网](../../reports/vq_a8_kv_packed_bf16.json) |
| 激活与码字预乘 | 对每个输入组，先算当前激活与 256 个二维码字的点积。每个输出行用自己的索引取点积并求和，省去写回整张 BF16 权重矩阵。 | PyTorch 查表原型 **1.12 tok/s**；将查表与归约移入 Ascend C 后为 **5.53 tok/s**，约快 **4.9 倍**。仅尝试让表块跨行块复用时为 **5.52 → 5.53**，收益很小。[原型](../../reports/vq_a8_kv_lut_bf16.json) · [复用前](../../reports/vq_a8_kv_lut_ascendc_before_reuse.json) · [复用后](../../reports/vq_a8_kv_lut_ascendc.json) |
| 融合与两段式预乘 | 试过在一个内核中完成建表、查表、累加，也试过先集中建表，再让各核按输出行查表。后者减少重复建表，但引入中间表和额外调用。 | 同轮 eager 实验中，向量反量化 **6.12**、早期 Ascend C 查表 **5.55**、融合版 **6.91 tok/s**。另一轮 eager 对照中，融合版 **6.83**、两段版 **6.65 tok/s**。进入图回放后排序反转，两段版 **62.79 ms/token**，融合版 **99.40 ms/token**，因此继续沿两段版优化。[融合对照](../../reports/vq_lut_fused_compare.json) · [两段对照](../../reports/vq_lut_staged_compare.json) · [图内对照](../../reports/vq_graph_model.json) |

## 二、从约 7 到 21 tok/s：减少调度空档，让表留在核内

| 步骤 | 改动及其作用 | 同实验对照 |
|---|---|---|
| 共享激活 | Q/K/V 复用同一份重建后的 BF16 激活，gate/up 也共享输入，减少重复处理。 | 两段版 eager **6.99 → 7.65 tok/s（+9.6%）**，相同输入的 logits 逐元素一致。[共享激活对照](../../reports/vq_decode_shared_activation.json) |
| 静态 KV + NPU 图回放 | 预先分配 KV 和单步输入输出，捕获解码图，后续 token 回放同一张图，压缩逐算子主机下发造成的空档。 | 两段版贪心解码 **7.26 → 15.89 tok/s（2.19 倍）**。图捕获约 **0.49 秒**，单独计时。64 步对照的 logits 和 argmax 一致。[eager](../../reports/vq_graph_greedy_eager.json) · [图回放](../../reports/vq_graph_greedy.json) · [一致性](../../reports/vq_graph_greedy_parity.json) |
| 融合激活量化 | 在一次调用中完成逐 token 缩放、INT8 量化与 BF16 重建，减少图内的小算子。 | 图回放下 **15.89 → 17.12 tok/s（+7.8%）**。[融合前](../../reports/vq_graph_greedy.json) · [融合后](../../reports/vq_graph_greedy_activation.json) |
| 按输入组做 Split-K | 每核处理一部分输入组。32 组的预乘表留在片上，跨输出行复用，只把每行 FP32 部分和写到全局内存；第二个内核合并部分和并输出 BF16。 | 两段版 **17.08 → Split-K 18.59 tok/s（+8.8%）**。这一步改变了 FP32 加法分组，64 步贪心结果有 63 步 argmax 相同。[整网对照](../../reports/vq_split_k_model.json) · [精度拆测](../../reports/vq_split_k_precision.json) |
| 原地更新 KV | 在静态 KV 缓冲区按当前位置执行 scatter 写入，降低每层 K/V 更新时间，KV 继续使用 BF16。 | **18.60 → 20.88 tok/s（+12.3%）**，logits 与最终缓存均逐元素一致。[KV 更新对照](../../reports/vq_split_k_kv_update_probe.json) |
| Prefill 与 decode 共用压缩索引 | 两个阶段共用一份布局为 `[G/32, N, 32]` 的 uint8 索引，释放多余的行优先副本。 | 主要收益是省去 **3.02 GiB** 索引，空闲卡复测单份索引路径为 **20.90 tok/s**。另一条预计算地址路径虽从 **20.94 提到 22.51 tok/s**，却额外占用 **6.03 GiB**，最终采用单份 uint8 路径。[双份索引](../../reports/vq_memory_dual_control.json) · [共享索引](../../reports/vq_memory_shared_uint8.json) · [空闲卡复测](../../reports/idle_npu_ab/result.json) · [地址预计算](../../reports/vq_split_k_offsets_only_model.json) |

## 三、从约 21 到 33 tok/s：优化投影内核

以下统一用 **ms/token** 表示整网解码延迟，数值越小越好。每一行左右两端来自该行自己的 A/B 实验；不同卡、不同轮次的起点会略有波动。

| 步骤 | 为何能提速 | 整网延迟变化 |
|---|---|---|
| gate/up 输出行四分 | gate/up 有 11,008 个输出行。每个输入分片由 4 个核分摊输出行，缓解长投影的负载不均。 | **47.90 → 46.85**，省 **1.05 ms/token**。分片改变了加法分组；WikiText-2 全集含尾块 PPL 从 **5.677687 到 5.676992**。[计时](../../reports/vq_gate_up_uint8_integrated.json) · [全量 PPL](../../reports/vq_gate_up_full_ppl/result.json) |
| 预乘表行跨度从 32 调为 40 | 每个码字仍有 32 个有效 FP32 值，片上额外留 8 个槽，改变 Gather 的地址分布。 | **46.62 → 44.99**，省 **1.63 ms/token**。同轮继续调整 Q/K/V/O 分工后降至 **44.00**。[布局与分工消融](../../reports/vq_table_pitch_integrated.json) |
| Q/K/V/O 跨核分担 | 64 个输入块分给 40 个核，24 个核各有两块。把部分输出行分给较早结束的核，每一行仍按原来的 K 顺序累加。 | **44.99 → 44.00**，再省 **0.99 ms/token**，达到 **22.73 tok/s**。[整网对照](../../reports/vq_table_pitch_integrated.json) |
| gate/up 等分行数并扩大查表分块 | 11,008 行精确等分成每核 2,752 行，每次最多处理 232 行，减少循环次数。 | **43.89 → 43.37**，省 **0.52 ms/token**。另一张卡 **44.03 → 43.41**，省 **0.62 ms/token**。[卡 3](../../reports/vq_gate_fair_integrated.json) · [卡 1](../../reports/vq_gate_assist_integrated.json) |
| down 分块并跨核分担 | 172 个输入块中，12 个核各处理 5 块，其余 28 个各处理 4 块。每个重载分片的最后 384 行交给两个轻载核，各做一个完整的 192 行块。 | **43.41 → 42.80**，省 **0.61 ms/token**，达到 **23.36 tok/s**。32 层 down 主内核合计 **8.08 → 7.33 ms/token**。[整网](../../reports/vq_down_tail_integrated.json) · [down 分项](../../reports/vq_down_tail_graph_profile.json) |
| **建表成对求和 + 批量行归约** | D=2 的两项乘积在内存中相邻，直接成对求和即可建表，省去两次 Gather。主循环里一次处理 32 行，每行先对 8 个值一组求和，再做两次成对归约；不足 32 行的尾部沿用整行归约。保留原 FP32 加法树。 | **42.77 → 30.46**（卡 0），**42.71 → 30.15**（卡 3），每 token 省 **12.31～12.56 ms**，吞吐再提高 **40%～42%**。这是从 23 tok/s 到 33 tok/s 的主要来源。[核内对照](../../reports/vq_row_reduce_checks.json) · [卡 0 整网](../../reports/vq_row_reduce_integrated_0.json) · [卡 3 整网](../../reports/vq_row_reduce_integrated_3.json) |

最后一步作用于全部 224 个投影。在 32 层的图内主内核计时中，Q/K/V/O 从 **12.39 降至 7.84 ms/token**，gate/up 从 **15.11 降至 9.85**，down 从 **7.31 降至 4.70**。三个投影组都受益，因此整网收益远大于此前只调整一个投影的分工。[逐投影组计时](../../reports/vq_row_reduce_graph_profile.json) · [当前 Ascend C 内核](../../custom_op/vq_lut/vq_lut.asc)

## 当前吞吐、显存和精度

同卡交替运行优化前 VQ、当前 VQ 和原生 BF16 eager。每轮贪心解码 63 步，排除预热后取 6 轮延迟中位数，吞吐为 1000 除以 ms/token。VQ 使用静态 KV 和图回放。两张卡共 12 轮，当前 VQ 每轮均快于同轮 BF16 eager。

| 910B3 | 优化前 VQ | 当前 VQ | 原生 BF16 eager | 当前 VQ 相对 BF16 eager |
|---|---:|---:|---:|---:|
| 卡 0 | 23.38 tok/s | **32.83 tok/s** | 22.48 tok/s | **+46.1%** |
| 卡 3 | 23.42 tok/s | **33.17 tok/s** | 23.35 tok/s | **+42.1%** |

当前 VQ 继续使用同一 checkpoint、单份 uint8 索引和 BF16 KV。模型就绪时记录的峰值分配约为 **6.30 GiB**，原生 BF16 约为 **12.55 GiB**。最新归约改动通过 19 项算子测试，两张卡上各 64 个相同输入位置的 logits 均与改动前逐元素一致。最新版本尚未重跑完整 PPL；上文的 **5.676992** 来自 gate/up 四分阶段的全量测试。[卡 0 数据](../../reports/vq_row_reduce_integrated_0.json) · [卡 3 数据](../../reports/vq_row_reduce_integrated_3.json) · [精度回归测试](../../custom_op/vq_lut/test_vq_lut.py)

### Prefill 的独立收益

2048-token 提示词使用另一条路径：从打包索引还原当前投影的 BF16 权重，再做 BF16 矩阵乘。复用重建激活、融合激活量化，使含 KV 构建的 prefill 从 **338.66 → 333.17 → 255.31 ms**；随后优化批量权重查表和码本块复用，另一轮对照从 **255.07 → 209.45 ms**。这些改动缩短提示词处理时间，单 token decode 的收益已单独列在上表。[激活消融](../../reports/vq_prefill_fused_ab.json) · [权重还原消融](../../reports/vq_prefill_weight_clean_ab.json)

原始实验 JSON 存放在工作区的 `reports/`，该目录由 Git 忽略，单独克隆仓库时需另行取得原始报告。
