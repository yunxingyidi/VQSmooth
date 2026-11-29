import sys, os
sys.path.append(os.path.dirname(__file__))
import time

import torch
import torch_npu
import torch.nn as nn

import transformers

from smooth_vq import *
from modelutils import *
from vector_quant import *
import sys, os
sys.path.append(os.path.dirname(__file__))

def get_llama(model):
    import torch

    def skip(*_, **__):
        pass

    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip

    model.seqlen = 2048
    return model

@torch.no_grad()
def llama_sequential(model, dataloader, dev, args):
    print("Quantization....")
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    model.model.norm = model.model.norm.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {"i": 0, "attention_mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            cache["position_ids"] = kwargs.get("position_ids")
            cache["position_embeddings"] = kwargs.get("position_embeddings")
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass

    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    model.model.norm = model.model.norm.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache["attention_mask"]
    position_ids = cache["position_ids"]
    position_embeddings = cache.get("position_embeddings")

    print("Creating quantizer...")
    QClass = lambda: VectorQuantizer(
        sub_vector=args.sub_vector,
        assignment_chunk_size=args.assignment_chunk_size,
        kmeans_iters=args.kmeans_iters,
        codebook_width=args.codebook_width,
    )
    quantizers = {}

    for i in range(len(layers)):
        layer = layers[i].to(dev)

        full = find_layers(layer)

        if args.true_sequential:
            sequential = [
                ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
                ["self_attn.o_proj"],
                ["mlp.up_proj", "mlp.gate_proj"],
                ["mlp.down_proj"],
            ]
        else:
            sequential = [[k for k in list(full.keys()) if "block_sparse_moe.gate" not in k]]

        for names in sequential:
            subset = {n: full[n] for n in names}
            smoothvq = {}
            for name in subset:
                smoothvq[name] = SmoothVQ(subset[name])
                smoothvq[name].quantizer = QClass()
                smoothvq[name].quantizer.configure(codebook_width=args.codebook_width)

            def add_batch(name):
                def tmp(_, inp, out):
                    smoothvq[name].add_batch(inp[0].detach().clone(),
                out.detach().clone())
                return tmp

            handles = []
            for name in subset:
                handles.append(subset[name].register_forward_hook(add_batch(name)))
            for j in range(args.nsamples):
                layer_kwargs = {"attention_mask": attention_mask}
                if position_embeddings is not None:
                    layer_kwargs["position_embeddings"] = position_embeddings
                elif position_ids is not None:
                    layer_kwargs["position_ids"] = position_ids
                outs[j] = layer(inps[j].unsqueeze(0), **layer_kwargs)[0]
            for h in handles:
                h.remove()
            for name in subset:
                print(i, name)
                smoothvq[name].fasterquant(
                    use_vq=args.use_vq,
                    name=name
                )
                quantizers["model.layers.%d.%s" % (i, name)] = smoothvq[name].quantizer
                smoothvq[name].free()

        for j in range(args.nsamples):
            layer_kwargs = {"attention_mask": attention_mask}
            if position_embeddings is not None:
                layer_kwargs["position_embeddings"] = position_embeddings
            elif position_ids is not None:
                layer_kwargs["position_ids"] = position_ids
            outs[j] = layer(inps[j].unsqueeze(0), **layer_kwargs)[0]

        layers[i] = layer.cpu()
        del layer
        del smoothvq
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache

    return quantizers

@torch.no_grad()
def llama_eval(model, testenc, dev, profile=False):

    testenc = testenc.input_ids
    nsamples = testenc.numel() // model.seqlen
    profile_times = {
        "capture_s": 0.0,
        "decoder_layers_s": 0.0,
        "head_loss_s": 0.0,
    }

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros((nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev)
    cache = {"i": 0, "attention_mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            cache["position_ids"] = kwargs.get("position_ids")
            cache["position_embeddings"] = kwargs.get("position_embeddings")
            raise ValueError

    t_capture_0 = time.perf_counter() if profile else 0.0
    layers[0] = Catcher(layers[0])
    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)].to(dev)
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module
    if profile:
        profile_times["capture_s"] += time.perf_counter() - t_capture_0

    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache["attention_mask"]
    position_ids = cache["position_ids"]
    position_embeddings = cache.get("position_embeddings")

    final_layer = len(layers) - 1
    print(f"final layer: {final_layer}")
    layer_indices = range(final_layer + 1)
    t_layers_0 = time.perf_counter() if profile else 0.0
    for i in layer_indices:
        print(i)
        layer = layers[i].to(dev)
        for j in range(nsamples):
            layer_kwargs = {"attention_mask": attention_mask}
            if position_embeddings is not None:
                layer_kwargs["position_embeddings"] = position_embeddings
            elif position_ids is not None:
                layer_kwargs["position_ids"] = position_ids
            outs[j] = layer(inps[j].unsqueeze(0), **layer_kwargs)[0]
        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps
    if profile:
        profile_times["decoder_layers_s"] += time.perf_counter() - t_layers_0

    if model.model.norm is not None:
        model.model.norm = model.model.norm.to(dev)
    model.lm_head = model.lm_head.to(dev)

    testenc = testenc.to(dev)
    nlls = []
    t_head_0 = time.perf_counter() if profile else 0.0
    for i in range(nsamples):
        hidden_states = inps[i].unsqueeze(0)
        if model.model.norm is not None:
            hidden_states = model.model.norm(hidden_states)
        lm_logits = model.lm_head(hidden_states)
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)][:, 1:]
        loss_fct = nn.CrossEntropyLoss()
        # Compute CE in FP32 even when model/logits are BF16/FP16.  This keeps
        # the evaluation reduction numerically stable and makes a non-finite
        # result point to the model output rather than half-precision loss math.
        loss = loss_fct(
            shift_logits.float().view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    if profile:
        profile_times["head_loss_s"] += time.perf_counter() - t_head_0
    stacked_nll = torch.stack(nlls)
    mean_nll = stacked_nll.sum() / (nsamples * model.seqlen)
    if not torch.isfinite(mean_nll).item():
        bad = torch.nonzero(~torch.isfinite(stacked_nll)).flatten().cpu().tolist()
        raise RuntimeError(
            "PPL evaluation produced non-finite NLL values; "
            f"bad_samples={bad[:16]}, total_bad={len(bad)}. "
            "Check the selected quant backend's scale dtype/layout."
        )
    ppl = torch.exp(mean_nll)

    with open("ppl_log.txt", "a") as f:
        f.write(f"{ppl.item()}\n")

    print(ppl.item())
    if profile:
        total = profile_times["capture_s"] + profile_times["decoder_layers_s"] + profile_times["head_loss_s"]
        print("[Eval Profile] ----")
        print(f"[Eval Profile] capture_s={profile_times['capture_s']:.6f}")
        print(f"[Eval Profile] decoder_layers_s={profile_times['decoder_layers_s']:.6f}")
        print(f"[Eval Profile] head_loss_s={profile_times['head_loss_s']:.6f}")
        print(f"[Eval Profile] total_profiled_s={total:.6f}")
    model.config.use_cache = use_cache
