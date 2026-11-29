# VQ 两步路径分阶段性能分析

> 历史性能结果：引用的原始 trace 已不在原路径，数值不代表当前源码的重新测量结果。

固定执行路径：`QuantTensor → VqDequant → npu_quant_matmul`。
Prefill 为单次设备算子累计时间；Decode 为连续 4 token 的每-token 平均设备算子累计时间。

| Batch | 输入长度 | 阶段 | 总耗时 ms | VQ 解码/lookup | Quant MatMul | 激活量化与格式转换 | Attention + KV cache | LayerNorm/残差/激活 | 其他 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | Prefill | 128.159 | 83.097 (64.8%) | 6.564 (5.1%) | 34.684 (27.1%) | 1.117 (0.9%) | 1.867 (1.5%) | 0.830 (0.6%) |
| 1 | 128 | Decode/token | 114.907 | 82.735 (72.0%) | 6.002 (5.2%) | 23.811 (20.7%) | 1.311 (1.1%) | 0.506 (0.4%) | 0.542 (0.5%) |

说明：百分比以 profiler `kernel_details.csv` 中设备 kernel `Duration(us)` 的分类累计值计算；
`其他`用于闭合未归类的 embedding、lm_head、采样及框架生成算子。
原始 trace：`/tmp/vqsmooth_vq_dequant_reuse_clean_20260808`。
