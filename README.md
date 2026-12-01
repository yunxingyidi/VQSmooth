# VQSmooth

VQSmooth 在 Ascend 910B3 上运行 SmoothQuant 平滑后的 Llama 2 7B。当前推理配置采用 256 项 BF16 权重码本、沿输入维度每 2 个权重一组、单份 uint8 索引，以及逐 token 对称 INT8 激活量化。KV cache 使用 BF16。

## 编译与运行

在仓库根目录执行。下例使用已验证的 VQsmooth Python 环境和 CANN 8.5.1，模型位于 `/storage2/llama-2-7b-hf`。

```bash
conda activate VQsmooth
source /home/zhangtairan/Ascend/cann-8.5.1/set_env.sh
VQSMOOTH_TEST_DEVICE=npu:0 bash custom_op/build.sh vq_lut --python="$(command -v python)" --test

bash run.sh --device npu:0 \
  --model /storage2/llama-2-7b-hf \
  --ckpt checkpoints/llama2_7b_smooth_alpha0.8_vq_c256_d2_bf16.pt \
  --seqlen 2048 --decode-tokens 64 --repeats 3 \
  --skip-ppl --output reports/throughput.json
```

`run.sh` 调用 `eval_vq.py`。启动后会检查 224 个量化投影、INT8 激活、运行时索引布局及每层 KV 长度。推理入口自动选择融合激活、Split-K、gate/up 四分和静态 KV 图回放。更换 CANN 或 PyTorch 环境后，请在对应环境中重新编译扩展。

完整的历史数据见[从 0.297 到 33 tok/s 的 VQ 解码优化记录](docs/performance/vq_decode_history.md)。

## 推理过程

| 阶段 | 计算和存储 |
| --- | --- |
| 加载 | checkpoint 使用行优先索引。首次前向将每个投影的索引打包成 `[G/32, N, 32]`，其中 `G = in_features/2`，`N = out_features`。两个阶段共用这份 uint8 缓冲区。保存时恢复 checkpoint 布局。 |
| Prefill | 融合算子逐 token 生成 INT8 激活、BF16 尺度和重建后的激活。Q/K/V 和 gate/up 分别复用输入。从打包索引还原当前投影的 BF16 权重，调用 BF16 矩阵乘。 |
| Decode | 每核按 32 个输入组建立 FP32 点积表。片上每个码字占 40 个 FP32 槽，前 32 个用于查表。4096×4096 的 Q/K/V/O 由较轻负载的核分担部分输出行。gate/up 的每个输入分片将 11,008 行等分为 4 份，每核处理 2,752 行，按最多 232 行分块查表。down 按 192 行分块，12 个较重的输入分片各由两个轻载核分担末尾的 384 行。建表时对相邻的两个乘积直接求和。每批 32 行的查表结果先按每行 8 项一组求和，再两次成对归约，尾行使用整行归约。最后跨核累加并输出 BF16。 |
| KV cache | 单请求先将提示词 KV 装入静态缓冲区。每个解码步原地写入新 K/V，通过 NPU 图回放执行。图捕获用时单列。 |

## WikiText-2 PPL

```bash
# 整块 prefill 计分，随后测吞吐
python eval_vq.py --device npu:0 --output reports/prefill_ppl.json

# 全测试集逐 token 解码计分，随后测吞吐
python eval_vq.py --device npu:0 --decode-ppl --output reports/decode_ppl.json
```

两种评测都以每块的实际下一 token 为标签，按总负对数似然除以总计分位置数后取指数。默认块长 2048。prefill PPL 统计 166 个完整块、339,802 个目标。解码 PPL 每块重置 KV，用真实前文逐步预测，含尾块共 167 块、341,302 个目标。单卡解码需要执行约 34 万次模型前向。

此 checkpoint 既有的全量评测中，单步解码 PPL 为 **5.676992**，只计完整块为 **5.680910**。在 910B3、batch=1、提示词 2048 token 的同卡测试中，每轮贪心解码 63 步。排除预热后 6 轮，卡 0 的解码延迟中位数为优化前 VQ **42.77 ms/token**、当前 VQ **30.46 ms/token**、原生 BF16 eager **44.49 ms/token**。卡 3 复测当前 VQ 为 **30.15 ms/token**，原生 BF16 eager 为 **42.83 ms/token**。VQ 使用静态 KV 和图回放。吞吐会随设备占用和输入形状变化。评测脚本的 `prefill_seconds` 单独计时，使用 `use_cache=False`；`decode_tokens_per_trial` 为提示词处理完毕后实际执行的单步前向次数。

## 从原始权重生成 checkpoint

已有上述 checkpoint 时可以直接评测。重新量化需要原始模型和激活尺度。用自己的校准集生成尺度时，将包含 `text` 列的 Parquet 路径传给 `act_scales/generate_scales.py --dataset-path`。

```bash
bash custom_op/build.sh vq_kmeans_init --python="$(command -v python)"
VQSMOOTH_KPP_BACKEND=ascendc python ppl_eval.py \
  --model /storage2/llama-2-7b-hf \
  --quantize-only --save-model --use-vq --group-quantize \
  --smooth --alpha 0.8 --act_scales_path act_scales/llama-2-7b.pt \
  --codebook-width 8 --sub-vector 2 --kmeans-iters 10 --assignment-chunk-size 32 \
  --dtype bf16 --device npu:0 --vq-devices npu:0 \
  --output-ckpt checkpoints/llama2_7b_smooth_alpha0.8_vq_c256_d2_new.pt
```

当前平滑实现使用 `act_scales * alpha`。输出路径须为新文件。评测新 checkpoint 时将该路径传给 `--ckpt`。算子构建目标及其他 checkpoint 类型的依赖见 [custom_op/README.md](custom_op/README.md)。
