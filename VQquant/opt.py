"""Perplexity evaluation helpers for Hugging Face OPT causal language models."""

import time

import torch
import torch.nn as nn


@torch.no_grad()
def opt_eval(model, testenc, dev, profile=False):
    """Evaluate OPT through its public CausalLM forward contract.

    OPT stores decoder blocks under ``model.model.decoder.layers`` rather than
    LLaMA's ``model.model.layers``.  Calling the model directly also preserves
    OPT-specific final-layer normalization and future Transformers API changes.
    """
    input_ids = testenc.input_ids
    nsamples = input_ids.numel() // model.seqlen
    if nsamples < 1:
        raise ValueError(
            f"Evaluation input has {input_ids.numel()} tokens, fewer than "
            f"model.seqlen={model.seqlen}."
        )

    use_cache = model.config.use_cache
    model.config.use_cache = False
    nlls = []
    forward_seconds = 0.0
    loss_seconds = 0.0
    loss_fct = nn.CrossEntropyLoss()

    try:
        for i in range(nsamples):
            batch = input_ids[:, i * model.seqlen : (i + 1) * model.seqlen].to(dev)

            t0 = time.perf_counter() if profile else 0.0
            logits = model(input_ids=batch, use_cache=False).logits
            if profile and dev.type == "npu":
                torch.npu.synchronize(dev)
            if profile:
                forward_seconds += time.perf_counter() - t0

            t0 = time.perf_counter() if profile else 0.0
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = batch[:, 1:].contiguous()
            loss = loss_fct(
                shift_logits.float().view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            nlls.append(loss.float() * model.seqlen)
            if profile:
                loss_seconds += time.perf_counter() - t0
    finally:
        model.config.use_cache = use_cache

    stacked_nll = torch.stack(nlls)
    mean_nll = stacked_nll.sum() / (nsamples * model.seqlen)
    if not torch.isfinite(mean_nll).item():
        bad = torch.nonzero(~torch.isfinite(stacked_nll)).flatten().cpu().tolist()
        raise RuntimeError(
            "OPT PPL evaluation produced non-finite NLL values; "
            f"bad_samples={bad[:16]}, total_bad={len(bad)}. "
            "Check the selected quant backend's scale dtype/layout."
        )

    ppl = torch.exp(mean_nll)
    with open("ppl_log.txt", "a") as f:
        f.write(f"{ppl.item()}\n")
    print(ppl.item())

    if profile:
        print("[Eval Profile] ----")
        print(f"[Eval Profile] forward_s={forward_seconds:.6f}")
        print(f"[Eval Profile] loss_s={loss_seconds:.6f}")
        print(f"[Eval Profile] total_profiled_s={forward_seconds + loss_seconds:.6f}")
