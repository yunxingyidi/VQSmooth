"""Evaluate a saved VQ/BF16-codebook model with per-token INT8 activations."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model', default='/storage2/llama-2-7b-hf')
parser.add_argument('--ckpt', default='checkpoints/llama2_7b_smooth_alpha0.8_vq_c256_d2_bf16.pt')
parser.add_argument('--device', default='npu:3')
parser.add_argument('--seqlen', type=int, default=2048)
parser.add_argument('--decode-tokens', type=int, default=64)
parser.add_argument('--repeats', type=int, default=3)
parser.add_argument('--decode-graph', action='store_true', help=argparse.SUPPRESS)  # Accepted by older commands.
ppl_options = parser.add_mutually_exclusive_group()
ppl_options.add_argument('--decode-ppl', action='store_true', help='Score all WikiText-2 blocks, including the tail, by teacher-forced single-token decode')
ppl_options.add_argument('--skip-ppl', action='store_true', help='Measure throughput only; PPL fields are null')
parser.add_argument('--output', default='reports/vq_a8_eval.json')
args = parser.parse_args()
if min(args.seqlen - 1, args.decode_tokens, args.repeats) < 1:
    parser.error('seqlen must be >=2; decode-tokens and repeats must be positive')

os.environ.setdefault('VQ_FUSED_ATTENTION', '1')

import torch
import torch_npu  # noqa: F401, E402
from transformers import AutoModelForCausalLM
from Smoothquant.group_quant import GroupQLinear, QuantTensor, quantize_model
from VQquant.datautils import get_test_loader
from Smoothquant.decode_graph import DecodeGraph


def sync():
    torch.npu.synchronize()


def decode_block_nll(model, block):
    first = model(block[:, :1], use_cache=True)
    total = torch.nn.functional.cross_entropy(first.logits[0].float(), block[0, 1:2]).item()
    steps = block.size(1) - 2
    if steps:
        graph = DecodeGraph(model, block[:, 1:2], first.past_key_values, steps)
        del first
        for start in range(1, block.size(1) - 1, 64):
            stop = min(start + 64, block.size(1) - 1)
            scores = torch.stack([graph(block[:, i:i+1])[0, -1].clone()
                                  for i in range(start, stop)])
            losses = torch.nn.functional.cross_entropy(
                scores.cpu().float(), block[0, start+1:stop+1].cpu(), reduction='none')
            total += losses.double().sum().item()
    return total


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    torch.npu.set_device(args.device)
    checkpoint = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    quantization = checkpoint['quantization']
    if quantization['weight_quant'] or quantization['fake_quant']:
        raise ValueError('This evaluation expects a VQ checkpoint with BF16 codebooks')
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    quant_args = SimpleNamespace(
        quant_method='vq', sub_vector=quantization['sub_vector'],
        codebook_width=quantization['codebook_width'], assignment_chunk_size=32,
        kmeans_iters=10, vq_devices=None, eval_only=True,
        fake_quant=False, weight_quant=False,
    )
    model = quantize_model(model, quant_args)
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model = model.eval().to(args.device)
    linears = [m for m in model.modules() if isinstance(m, GroupQLinear)]
    assert len(linears) == 224
    assert all(m.weight_codebook.dtype == torch.bfloat16 and not m.weight_quant for m in linears)
    observed = {'calls': 0}

    def check_activation(module, inputs):
        activation = inputs[0]
        if not isinstance(activation, QuantTensor) or activation.activation.dtype != torch.int8:
            raise RuntimeError('Expected actual per-token INT8 activation at quantized Linear')
        observed['calls'] += 1

    hook = model.model.layers[0].mlp.gate_proj.register_forward_pre_hook(check_activation)
    ids = get_test_loader('wikitext2', seqlen=args.seqlen, model=args.model).input_ids
    blocks = ids.numel() // args.seqlen
    if blocks < 1:
        raise ValueError('Dataset is shorter than seqlen')
    prompt = ids[:, :args.seqlen].to(args.device)
    print(f'Loaded {len(linears)} VQ layers; dataset tokens={ids.numel()}, blocks={blocks}', flush=True)
    for _ in range(2):
        model(prompt, use_cache=False)
    if not all(m.weight_indices.ndim == 3 and m.weight_indices.dtype == torch.uint8 for m in linears):
        raise ValueError('Expected packed uint8 indices on all 224 Split-K projections')
    sync()
    assert observed['calls'] >= 2
    hook.remove()
    print('Verified INT8 activation inputs; warmup complete.', flush=True)

    prefill_times = []
    for _ in range(args.repeats):
        sync()
        start = time.perf_counter()
        out = model(prompt, use_cache=False)
        sync()
        prefill_times.append(time.perf_counter() - start)
        del out

    if args.decode_ppl and ids.numel() % args.seqlen >= 2:
        blocks += 1
    predicted_tokens = 0
    nll = 0.0
    sync()
    start = time.perf_counter()
    for i in range(0 if args.skip_ppl else blocks):
        block = ids[:, i * args.seqlen:(i + 1) * args.seqlen].to(args.device)
        if args.decode_ppl:
            block_nll = decode_block_nll(model, block)
        else:
            logits = model(block, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                block[:, 1:].reshape(-1), reduction='sum',
            )
            block_nll = loss.item()
            del logits, loss
        predicted_tokens += block.numel() - 1
        if not math.isfinite(block_nll):
            raise RuntimeError(f'Nonfinite NLL at block {i}')
        nll += block_nll
        if (i + 1) % 10 == 0 or i + 1 == blocks:
            print(f'PPL: {i + 1}/{blocks} blocks', flush=True)
    sync()
    ppl_seconds = None if args.skip_ppl else time.perf_counter() - start
    ppl = None if args.skip_ppl else math.exp(nll / predicted_tokens)
    if ppl is not None:
        print(f'PPL={ppl:.6f}; evaluation seconds={ppl_seconds:.3f}', flush=True)

    decode_times = []
    graph = None
    capture_seconds = None
    # First trial warms the growing KV-cache path; no EOS stop, exactly N tokens.
    for trial in range(args.repeats + 1):
        out = model(prompt, use_cache=True)
        past = out.past_key_values
        if past is None or any(past.get_seq_length(i) != args.seqlen for i in range(len(model.model.layers))):
            raise RuntimeError('Prefill did not populate every KV-cache layer')
        token = out.logits[:, -1:].argmax(dim=-1)
        del out
        if graph is None:
            sync()
            capture_start = time.perf_counter()
            graph = DecodeGraph(model, token, past, args.decode_tokens)
            sync()
            capture_seconds = time.perf_counter() - capture_start
        else:
            graph.reset()  # Each trial uses the same prompt.
        past = graph.cache
        sync()
        start = time.perf_counter()
        for _ in range(args.decode_tokens):
            logits = graph(token)
            token = logits[:, -1:].argmax(dim=-1)
        sync()
        elapsed = time.perf_counter() - start
        if any(past.get_seq_length(i) != args.seqlen + args.decode_tokens for i in range(len(model.model.layers))):
            raise RuntimeError('KV cache did not grow by the measured decode length')
        if trial:
            decode_times.append(elapsed)
        print(f'Decode trial {trial}: {args.decode_tokens / elapsed:.3f} tok/s', flush=True)
        del past, token, logits

    result = {
        'checkpoint': str(Path(args.ckpt).resolve()), 'quantization': quantization,
        'device': args.device, 'batch_size': 1, 'sequence_length': args.seqlen,
        'activation': 'per-token symmetric INT8 absmax; dequantize before BF16 matmul',
        'attention': 'fused' if os.environ.get('VQ_FUSED_ATTENTION', '0') == '1' else 'eager',
        'decoded_weights_cached': False,
        'weight_backend': 'vq-lut-split-k', 'gate_up_row_parts': 4,
        'activation_verified': True,
        'ppl_mode': 'single_token_decode' if args.decode_ppl else 'prefill', 'ppl': ppl, 'dataset': 'wikitext-2-raw-v1/test',
        'dataset_tokens': ids.numel(), 'blocks': blocks,
        'predicted_tokens': predicted_tokens, 'dropped_tail_tokens': max(0, ids.numel() - blocks * args.seqlen),
        'ppl_seconds': ppl_seconds,
        'ppl_eval_input_tokens_per_second': blocks * args.seqlen / ppl_seconds if ppl_seconds else None,
        'prefill_seconds': prefill_times,
        'prefill_tokens_per_second': args.seqlen / statistics.median(prefill_times),
        'decode_tokens_per_trial': args.decode_tokens, 'decode_seconds': decode_times,
        'fused_activation': True,
        'decode_graph': True, 'graph_setup_seconds': capture_seconds,
        'kv_cache_verified': True,
        'decode_tokens_per_second': args.decode_tokens / statistics.median(decode_times),
        'torch_version': torch.__version__,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
