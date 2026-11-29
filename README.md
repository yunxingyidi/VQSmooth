# VQSmooth
Combine VQ and Smoothquant to reduce the size of LLM

python ppl_eval.py  --model "/home/zhangtairan/models/llama-2-7b-hf/"  --act_scales_path act_scales/llama-2-7b.pt  --eval-only  --group-quantize  --alpha 1 --use-vq  --assignment-chunk-size 32  --dataset wikitext2 --device npu:0 --vq-devices npu:0

python act_scales/generate_scales.py \
    --model  "/home/zhangtairan/models/llama-2-7b-h
    --output-path "act_scales/llama-2-7b.pt" \
    --dataset-path "/home/zhangtairan/databsets/train-00000-of-00001.parquet"

python accuracy_eval.py  --model "/home/zhangtr/WorkSpace/models/llama-2-7b-hf/"  --act_scales_path act_scales/llama-2-7b.pt  --alpha 1 --use-vq  --assignment-chunk-size 32  --dataset wikitext2

python ppl_eval.py  --model "/home/zhangta

export ASCEND_HOME_PATH=/home/zhangtairan/Ascend/cann-8.5.1
source "$ASCEND_HOME_PATH/set_env.sh"
source "$ASCEND_HOME_PATH/opp/vendors/vq_dequant_custom/bin/set_env.bash"
export LD_LIBRARY_PATH=$PWD/custom_op/quant_group_matmul_direct_reference/KernelLaunch/out/lib64:$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH

## 离线量化并保存 checkpoint

```bash
source /home/zhangtairan/Ascend/cann-8.5.1/set_env.sh
VQSMOOTH_KPP_BACKEND=ascendc /home/zhangtairan/miniconda3/envs/VQsmooth/bin/python ppl_eval.py \
  --model /storage2/llama-2-7b-hf \
  --quantize-only --save-model --use-vq --group-quantize \
  --smooth --alpha 0.8 --act_scales_path act_scales/llama-2-7b.pt \
  --codebook-width 8 --sub-vector 2 --kmeans-iters 10 --assignment-chunk-size 32 \
  --dtype bf16 --device npu:0 --vq-devices npu:0 npu:1 npu:2 \
  --output-ckpt checkpoints/llama2_7b_smooth_alpha0.8_vq_c256_d2_ascendc.pt
```

`codebook-width=8` 对应 256 个中心，`sub-vector=2` 对应 d=2。本例保存 BF16 码本及 uint8 索引；当前平滑实现使用 `act_scales * alpha`。`--quantize-only` 跳过数据集和 PPL，checkpoint 保存到 CPU 并保留布局版本及量化配置；已存在的输出文件不会被覆盖。

上述可选初始化后端需要先[编译 VQ 初始化算子](custom_op/vq_kmeans_init/README.md)。移除 `VQSMOOTH_KPP_BACKEND=ascendc` 即使用原有 torch 初始化。两种后端的采样精度和随机数布局不同，初始中心不保证逐项相同。

## VQ 权重与 INT8 激活评测

```bash
source /home/zhangtairan/Ascend/cann-8.5.1/set_env.sh
/home/zhangtairan/miniconda3/envs/VQsmooth/bin/python eval_vq.py \
  --model /storage2/llama-2-7b-hf \
  --ckpt checkpoints/llama2_7b_smooth_alpha0.8_vq_c256_d2_bf16.pt \
  --device npu:3 --seqlen 2048 --decode-tokens 64 --repeats 3
```

评测使用完整 WikiText-2 测试集的所有完整序列块，按实际预测 token 数计算 PPL；吞吐分别报告预热后的预填充和 KV-cache 解码，batch size 为 1。默认启用现有 NPU 融合注意力，保留每次前向的 VQ 权重解码开销。该 checkpoint 的码本为 BF16，激活按 token 对称量化为 INT8，再反量化进行 BF16 矩阵乘。结果写入 `reports/vq_a8_eval.json`，包含计时、量化配置及 token 统计。
