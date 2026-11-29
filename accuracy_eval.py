import json
import os
import pickle
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.llama.configuration_llama import LlamaConfig
from Smoothquant.smooth import smooth_lm
from Smoothquant.group_quant import quantize_model
import argparse
import sys
sys.path.append(".")
from VQquant.llama import get_llama, llama_eval, llama_sequential
from VQquant.modelutils import *
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval import evaluator
from lm_eval.tasks import TaskManager, get_task_dict
import datasets


@register_model("quant_llama")
class QuantLlamaLM(LM):
    def __init__(self, model, tokenizer, device="cuda", batch_size=1):
        super().__init__()
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self._batch_size = batch_size
        self.non_finite_logits_count = 0
        self.non_finite_logprob_count = 0

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self.model.config.max_position_embeddings

    @property
    def batch_size(self):
        return self._batch_size

    def _request_args(self, request):
        return getattr(request, "args", request)

    def _parse_loglikelihood_request(self, request):
        args = self._request_args(request)
        if not isinstance(args, (tuple, list)) or len(args) != 2:
            raise TypeError(f"Unexpected loglikelihood request format: {type(request)} {args}")
        return args[0], args[1]

    def _parse_generate_request(self, request):
        args = self._request_args(request)
        if not isinstance(args, (tuple, list)) or len(args) < 1:
            raise TypeError(f"Unexpected generate request format: {type(request)} {args}")
        context = args[0]
        until = args[1] if len(args) > 1 else None
        return context, until

    def _encode_context_and_continuation(self, context, continuation):
        context_ids = self.tokenizer(
            context,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids
        full_ids = self.tokenizer(
            context + continuation,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids
        continuation_ids = full_ids[:, context_ids.size(1) :]
        if continuation_ids.size(1) == 0 and continuation:
            continuation_ids = self.tokenizer(
                continuation,
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids
        return full_ids, continuation_ids

    @torch.no_grad()
    def loglikelihood(self, requests):
        results = []

        for request in requests:
            context, continuation = self._parse_loglikelihood_request(request)
            full_ids, continuation_ids = self._encode_context_and_continuation(context, continuation)
            input_ids = full_ids
            input_ids = input_ids[:, -self.max_length :].to(self.device)
            continuation_ids = continuation_ids[:, -input_ids.size(1) :].to(self.device)

            logits = self.model(input_ids).logits
            if not torch.isfinite(logits).all():
                self.non_finite_logits_count += 1
                logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)
            logits = logits.to(torch.float32)
            log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)

            cont_len = min(continuation_ids.size(1), input_ids.size(1) - 1)
            if cont_len <= 0:
                results.append((0.0, False))
                continue

            target_ids = input_ids[:, -cont_len:]
            target_log_probs = log_probs[:, -cont_len:, :]
            token_log_probs = target_log_probs.gather(
                dim=-1,
                index=target_ids.unsqueeze(-1),
            ).squeeze(-1)

            lp = token_log_probs.sum().item()
            if not torch.isfinite(token_log_probs).all() or not torch.isfinite(torch.tensor(lp)):
                self.non_finite_logprob_count += 1
                lp = -1e30
            greedy_tokens = target_log_probs.argmax(dim=-1)
            is_greedy = bool(torch.equal(greedy_tokens[0], target_ids[0]))

            results.append((lp, is_greedy))

        return results

    def loglikelihood_rolling(self, requests):
        return [0.0 for _ in requests]

    def generate_until(self, requests):
        outputs = []
        for request in requests:
            context, until = self._parse_generate_request(request)
            enc = self.tokenizer(context, return_tensors="pt").to(self.device)
            out = self.model.generate(
                **enc,
                max_new_tokens=16,
                do_sample=False,
            )
            text = self.tokenizer.decode(out[0], skip_special_tokens=True)
            outputs.append(text)
        return outputs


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
parser.add_argument("--eval-only", action="store_true")
parser.add_argument("--fake-quant", action="store_true")
parser.add_argument("--weight-quant", action="store_true")
parser.add_argument(
        "--save-model-path",
        type=str,
        default="quant_llama_state.pt",
        help="Path used when saving a quantized state dict.",
    )
parser.add_argument(
        "--load-model-path",
        type=str,
        default="quant_llama_state.pt",
        help="Path used when loading a quantized state dict with --eval-only.",
    )
parser.add_argument(
        "--seed", type=int, default=0, help="Seed for sampling the calibration data."
    )
parser.add_argument(
        "--tasks",
        type=str,
        default="hellaswag,piqa,winogrande,openbookqa,rte,copa",
        help="Comma-separated lm_eval task names.",
    )
parser.add_argument(
        "--num-fewshot",
        type=int,
        default=0,
        help="Number of few-shot examples used by lm_eval.",
    )
parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Evaluation batch size for the lm_eval wrapper.",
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
        default=None,
        help="Where to extract calibration data from.",
    )

parser.add_argument(
    "--ckpt",
    type=str,
    default="vq_llama-2-7b-hf_smooth_cb8_sv2.pt",
    help="Path to GroupQLinear checkpoint",
)

parser.add_argument(
    "--device",
    type=str,
    default="cuda:0",
    help="Single device used for llama_eval.",
)
parser.add_argument(
    "--quant-device-map",
    type=str,
    default="auto",
    help="Device map used during smooth/VQ stage. Use 'none' for single-device loading.",
)
parser.add_argument(
    "--output-json",
    type=str,
    default="accuracy_eval_results.json",
    help="Path to save the full lm_eval results as JSON.",
)
parser.add_argument(
    "--hf-cache-dir",
    type=str,
    default=None,
    help="Cache directory for Hugging Face datasets/hub files.",
)
parser.add_argument(
    "--offline",
    action="store_true",
    help="Run in offline mode and avoid network access to Hugging Face.",
)
parser.add_argument(
    "--prepare-datasets-only",
    action="store_true",
    help="Download/cache lm_eval task datasets and exit without loading the model.",
)
parser.add_argument(
    "--force-redownload",
    action="store_true",
    help="Force re-download of lm_eval task datasets into the cache directory.",
)
parser.add_argument(
    "--vq-devices",
    type=str,
    default=None,
    help="comma-separated devices for VQ quantization, e.g. npu:0,npu:1; evaluation still runs on --device",
)
args = parser.parse_args()


def configure_hf_environment(args):
    if args.hf_cache_dir:
        cache_dir = os.path.abspath(args.hf_cache_dir)
        os.makedirs(cache_dir, exist_ok=True)
        datasets_cache_dir = os.path.join(cache_dir, "datasets")
        hub_cache_dir = os.path.join(cache_dir, "hub")
        os.makedirs(datasets_cache_dir, exist_ok=True)
        os.makedirs(hub_cache_dir, exist_ok=True)

        os.environ["HF_HOME"] = cache_dir
        os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
        os.environ["HUGGINGFACE_HUB_CACHE"] = hub_cache_dir
        os.environ["HF_HUB_CACHE"] = hub_cache_dir

    if args.offline:
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def build_task_dict(tasks, args):
    task_manager = TaskManager("INFO")
    if args.force_redownload:
        download_mode = datasets.DownloadMode.FORCE_REDOWNLOAD
    else:
        download_mode = datasets.DownloadMode.REUSE_DATASET_IF_EXISTS

    task_entries = []
    for task_name in tasks:
        task_entries.append(
            {
                "task": task_name,
                "dataset_kwargs": {
                    "cache_dir": os.environ.get("HF_DATASETS_CACHE"),
                    "download_mode": download_mode,
                },
            }
        )

    return get_task_dict(task_entries, task_manager)


def build_task_entries(tasks, args):
    if args.force_redownload:
        download_mode = datasets.DownloadMode.FORCE_REDOWNLOAD
    else:
        download_mode = datasets.DownloadMode.REUSE_DATASET_IF_EXISTS

    task_entries = []
    for task_name in tasks:
        task_entries.append(
            {
                "task": task_name,
                "dataset_kwargs": {
                    "cache_dir": os.environ.get("HF_DATASETS_CACHE"),
                    "download_mode": download_mode,
                },
            }
        )
    return task_entries


def load_groupql_checkpoint(model, ckpt_path):
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    except pickle.UnpicklingError:
        with torch.serialization.safe_globals([LlamaConfig]):
            ckpt = torch.load(ckpt_path, map_location="cpu")

    state_dict = ckpt["model"] if "model" in ckpt else ckpt

    missing, unexpected = model.load_state_dict(
        state_dict,
        strict=True,
    )

    print("[GroupQLinear] checkpoint loaded")

def build_model_for_quant_stage(args):
    load_kwargs = {"torch_dtype": torch.bfloat16}
    if args.quant_device_map and args.quant_device_map.lower() != "none":
        load_kwargs["device_map"] = args.quant_device_map
    # model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        attn_implementation="eager",
        **load_kwargs
    )
    model = get_llama(model)
    model.eval()
    return model

def move_to_single_eval_device(model, args):
    is_quantized = args.group_quantize or args.eval_only
    print(f"Rebuild model on {args.device} for llama_eval...")
    cpu_state = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
    del model
    torch.cuda.empty_cache()

    eval_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    eval_model = get_llama(eval_model)
    if is_quantized:
        eval_args = argparse.Namespace(**vars(args))
        eval_args.eval_only = True
        eval_model = quantize_model(eval_model, eval_args)

    eval_model.load_state_dict(cpu_state, strict=True)
    eval_model = eval_model.to(args.device)
    eval_model.eval()
    return eval_model

tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
configure_hf_environment(args)

if args.prepare_datasets_only:
    build_task_dict(tasks, args)
    cache_root = args.hf_cache_dir or os.environ.get("HF_DATASETS_CACHE") or "default HF cache"
    print(f"Prepared lm_eval datasets for tasks: {', '.join(tasks)}")
    print(f"Cache location: {cache_root}")
    raise SystemExit(0)

task_entries = build_task_entries(tasks, args)

model = build_model_for_quant_stage(args)
tokenizer = AutoTokenizer.from_pretrained(args.model)


if args.eval_only:
    model = quantize_model(
        model,
        args
    )
    load_groupql_checkpoint(model, args.ckpt)

model = move_to_single_eval_device(model, args)

lm = QuantLlamaLM(
    model=model,
    tokenizer=tokenizer,
    device=args.device,
    batch_size=args.batch_size,
)

results = evaluator.simple_evaluate(
    model=lm,
    tasks=task_entries,
    num_fewshot=args.num_fewshot,
)

with open(args.output_json, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False, default=str)

print(f"Saved full results to {args.output_json}")
if lm.non_finite_logits_count > 0 or lm.non_finite_logprob_count > 0:
    print(
        "Warning: detected non-finite values during lm_eval scoring: "
        f"non_finite_logits={lm.non_finite_logits_count}, "
        f"non_finite_logprobs={lm.non_finite_logprob_count}"
    )
print("Task summary:")

task_results = results.get("results", {})
for task_name, metrics in task_results.items():
    metric_items = []
    for metric_name, value in metrics.items():
        if metric_name.endswith("_stderr"):
            continue
        if isinstance(value, (int, float)):
            metric_items.append(f"{metric_name}={value:.4f}")
        else:
            metric_items.append(f"{metric_name}={value}")
    print(f"- {task_name}: " + ", ".join(metric_items))
