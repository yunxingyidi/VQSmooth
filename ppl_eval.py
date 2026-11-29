import os
import pickle
from pathlib import Path


def _configure_vq_dequant_opp_before_npu_init():
    """Expose the custom OPP before torch_npu initializes the runtime."""
    ascend_home = os.environ.get("ASCEND_HOME_PATH")
    if not ascend_home:
        return
    vendor = Path(ascend_home) / "opp/vendors/vq_dequant_custom"
    if not vendor.is_dir():
        return
    current = [p for p in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":") if p]
    vendor_str = str(vendor)
    if vendor_str not in current:
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = ":".join([vendor_str, *current])


_configure_vq_dequant_opp_before_npu_init()

import torch
import torch_npu  # noqa: F401

from transformers import AutoModelForCausalLM
from transformers.models.llama.configuration_llama import LlamaConfig
from Smoothquant.smooth import smooth_lm
from Smoothquant.group_quant import quantize_model
import argparse
import time
import sys
sys.path.append(".")
from VQquant.llama import get_llama, llama_eval
from VQquant.opt import opt_eval
from VQquant.datautils import get_loaders, get_test_loader, set_seed
from VQquant.modelutils import *

parser = argparse.ArgumentParser()
parser.add_argument("--alpha", type=float, default=0.5)
parser.add_argument("--model", type=str, default="meta-llama/Llama-2-7b-hf")
parser.add_argument(
    "--act_scales_path",
    type=str,
    default="act_scales/llama-2-7b.pt",
)
parser.add_argument("--nsamples", type=int, default=128)
parser.add_argument("--smooth", action="store_true")
parser.add_argument("--group-quantize", action="store_true")
parser.add_argument("--save-model", action="store_true")
parser.add_argument(
    "--quantize-only", action="store_true",
    help="Quantize and save a checkpoint without loading datasets or running PPL.",
)
parser.add_argument(
    "--output-ckpt", type=str, default=None,
    help="Checkpoint output path for --save-model; existing files are not overwritten.",
)
parser.add_argument("--eval-only", action="store_true")
parser.add_argument("--fake-quant", action="store_true")
parser.add_argument("--weight-quant", action="store_true")
parser.add_argument("--profile-eval", action="store_true")
parser.add_argument(
    "--wq-backend",
    choices=["vq-fused", "custom", "npu", "vq-throughput"],
    default=os.environ.get("VQSMOOTH_WQ_BACKEND", "npu"),
    help="GroupQLinear execution backend; overrides VQSMOOTH_WQ_BACKEND.",
)
parser.add_argument(
        "--seed", type=int, default=0, help="Seed for sampling the calibration data."
    )
parser.add_argument(
        "--codebook-width", type=int, default=8, help="Bitwidth for codebook quantization"
    )
parser.add_argument(
        "--residual_group", type=int, default=4, help="Bitwidth for codebook quantization"
    )
parser.add_argument("--sub-vector", type=int, default=2, help="Dimensionality of VQ")
parser.add_argument(
        "--use-vq", action="store_true", help="If set, use VQ (multi-dim non-uniform) quantization"
    )
parser.add_argument(
        "--true-sequential", action="store_true", help="Whether to run in true sequential model."
    )
parser.add_argument(
    "--quant-method",
    choices=["vq", "dense-w8a8"],
    default="vq",
    help="Quantized linear backend selected by --group-quantize/--eval-only.",
)
parser.add_argument("--kmeans-iters", type=int, default=10)
parser.add_argument(
        "--assignment-chunk-size",
        type=int,
        default=None,
        help="Chunk assignment step for better memory management",
    )
parser.add_argument(
        "--dataset",
        type=str,
        choices=["wikitext2", "ptb", "c4"],
        help="Where to extract calibration data from.",
    )
parser.add_argument(
    "--ckpt",
    type=str,
    default="vq_llama-2-7b-hf_smooth_alpha0.8_cb8_sv2.pt",
    help="Path to GroupQLinear checkpoint",
)
parser.add_argument(
    "--device",
    type=str,
    default="auto",
    help="device to run evaluation on",
)
parser.add_argument(
    "--vq-devices",
    type=str,
    nargs="+",
    default=None,
    help="devices for VQ quantization, as comma-separated or space-separated values (e.g. npu:0,npu:1 or npu:0 npu:1); evaluation still runs on --device",
)
parser.add_argument(
    "--dtype",
    type=str,
    choices=["fp16", "bf16", "fp32"],
    default="bf16",
    help="model dtype for loading/eval",
)

args = parser.parse_args()
if args.quantize_only and (args.eval_only or not args.use_vq or not args.save_model):
    parser.error("--quantize-only requires --use-vq --save-model and excludes --eval-only")
if args.output_ckpt and not args.save_model:
    parser.error("--output-ckpt requires --save-model")
if args.output_ckpt and Path(args.output_ckpt).exists():
    parser.error(f"Output checkpoint already exists: {args.output_ckpt}")
if args.quantize_only:
    set_seed(args.seed)
# Keep the internal representation backward-compatible with the existing
# comma-separated parser in group_quant.py while accepting shell-friendly
# space-separated device lists as well.
if args.vq_devices:
    args.vq_devices = ",".join(args.vq_devices)
os.environ["VQSMOOTH_WQ_BACKEND"] = args.wq_backend


def resolve_dtype(dtype_name):
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    return torch.float32


def resolve_device(device):
    if device == "auto":
        if torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device("npu:0")
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")

    if device.startswith("npu"):
        if torch_npu is None or not hasattr(torch, "npu") or not torch.npu.is_available():
            raise RuntimeError(
                "Requested NPU, but torch_npu is not installed or no NPU is available."
            )
        return torch.device(device)

    return torch.device(device)


device = resolve_device(args.device)
DEV = device
print(f"Using device: {device}")
print(f"Weight-quant backend: {args.wq_backend}")


def load_groupql_checkpoint(model, ckpt_path):
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    except pickle.UnpicklingError:
        with torch.serialization.safe_globals([LlamaConfig]):
            ckpt = torch.load(ckpt_path, map_location="cpu")

    state_dict = ckpt["model"] if "model" in ckpt else ckpt

    # Fast-fail with a clearer message when checkpoint/model families mismatch
    model_norm = model.state_dict().get("model.norm.weight", None)
    ckpt_norm = state_dict.get("model.norm.weight", None)
    if model_norm is not None and ckpt_norm is not None:
        model_hidden = model_norm.numel()
        ckpt_hidden = ckpt_norm.numel()
        if model_hidden != ckpt_hidden:
            raise RuntimeError(
                "Checkpoint hidden size does not match model hidden size: "
                f"ckpt={ckpt_hidden}, model={model_hidden}. "
                "This usually means the --ckpt file was produced from a different base model "
                "(for example Qwen3-4B vs Qwen3-8B). "
                "Please pass a matching checkpoint via --ckpt or regenerate it with the same --model."
            )

    incompat = model.load_state_dict(state_dict, strict=True)

    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(
            "Checkpoint structure does not match the current quantized model. "
            f"missing_keys={incompat.missing_keys}, "
            f"unexpected_keys={incompat.unexpected_keys}"
        )

    print("[GroupQLinear] checkpoint loaded")

def build_ckpt_name(args):
    model_name = args.model.split("/")[-2]
    print(model_name)
    if args.use_vq:
        parts = ["vq"]
    else:
        parts = []
    parts.append(f"{model_name}")
    parts.append("smooth" if args.smooth else "nosmooth")
    parts.append(f"alpha{args.alpha:g}")
    parts.append(f"cb{args.codebook_width}")
    parts.append(f"sv{args.sub_vector}")

    return "_".join(parts) + ".pt"

model = AutoModelForCausalLM.from_pretrained(
    args.model, torch_dtype=resolve_dtype(args.dtype)
)
if not args.eval_only:
    model = model.to(device)
model = get_llama(model)
model.eval()

if args.quantize_only:
    dataloader, testloader = None, None
elif args.eval_only:
    testloader = get_test_loader(
        args.dataset, model=args.model, seqlen=model.seqlen
    )
else:
    dataloader, testloader = get_loaders(
        args.dataset, nsamples=args.nsamples, seed=args.seed, model=args.model, seqlen=model.seqlen
    )

if args.eval_only:
    model = quantize_model(
        model,
        args
    )
    load_groupql_checkpoint(model, args.ckpt)
else:
    if args.smooth:
        print("Smooth quantize...")
        act_scales = torch.load(args.act_scales_path)
        smooth_lm(model, act_scales, args.alpha)
    if args.use_vq:
        print("Vector quantize...")
        model = quantize_model(
            model,
            args
        )
    if args.save_model:
        print("Saving model...")
        ckpt_name = args.output_ckpt or build_ckpt_name(args)
        output_path = Path(ckpt_name)
        if output_path.exists():
            raise FileExistsError(f"Output checkpoint already exists: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        state_dict = model.state_dict()
        for key, value in state_dict.items():
            state_dict[key] = value.cpu()
        checkpoint = {
            "model": state_dict,
            "config": model.config,  # 如果你是 HF LLaMA
            "quantization": {
                "model": args.model,
                "method": args.quant_method,
                "centroids": 2 ** args.codebook_width,
                "sub_vector": args.sub_vector,
                "codebook_width": args.codebook_width,
                "weight_quant": args.weight_quant,
                "smooth": args.smooth,
                "alpha": args.alpha,
                "kmeans_iters": args.kmeans_iters,
                "kpp_batch_groups": os.environ.get("VQSMOOTH_KPP_BATCH_GROUPS"),
                "kpp_backend": os.environ.get("VQSMOOTH_KPP_BACKEND", "torch").strip().lower(),
                "kpp_sampling": "fp32_weights" if os.environ.get("VQSMOOTH_KPP_BACKEND", "torch").strip().lower() == "ascendc" else "legacy_fp16_normalized_cdf",
                "kpp_uniform_layout": "group_major_G_K_column0_unused" if os.environ.get("VQSMOOTH_KPP_BACKEND", "torch").strip().lower() == "ascendc" else "legacy_chunked",

                "smoothing_formula": "activation_scale_times_alpha" if args.smooth else None,
                "act_scales_path": args.act_scales_path if args.smooth else None,
                "seed": args.seed,
                "dtype": args.dtype,
                "fake_quant": args.fake_quant,
            },
        }
        temporary_path = output_path.with_name(output_path.name + ".tmp")
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, output_path)
        print(f"Checkpoint saved: {output_path.resolve()} ({output_path.stat().st_size / 2**30:.3f} GiB)", flush=True)

if args.quantize_only:
    sys.exit(0)

if device.type == "npu" and hasattr(torch, "npu"):
    torch.npu.set_device(device)
if next(model.parameters()).device != device:
    model = model.to(device)

model_type = getattr(model.config, "model_type", "")
if model_type == "opt":
    evaluator = opt_eval
    evaluator_name = "opt_eval"
else:
    evaluator = llama_eval
    evaluator_name = "llama_eval"

print(f"Running {evaluator_name} on device: {device}")
eval_start = time.perf_counter()
evaluator(model, testloader, DEV, profile=args.profile_eval)
eval_seconds = time.perf_counter() - eval_start

testenc = testloader.input_ids
total_tokens = testenc.numel()
tok_per_s = total_tokens / eval_seconds if eval_seconds > 0 else float("inf")
print(f"Eval elapsed: {eval_seconds:.3f}s")
print(f"Eval throughput: {tok_per_s:.2f} tok/s (total_tokens={total_tokens})")
