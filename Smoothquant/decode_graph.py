"""Batch-one NPU graph replay for fixed-capacity Llama KV-cache decoding."""

import torch
import torch_npu
from transformers.cache_utils import StaticCache, StaticLayer


class _ScatterKVLayer(StaticLayer):
    def update(self, keys, values, *args, **kwargs):
        if not self.is_initialized or keys.shape[-2] != 1:
            return super().update(keys, values, *args, **kwargs)
        torch_npu.scatter_update_(self.keys, self.cumulative_length, keys, axis=2)
        torch_npu.scatter_update_(self.values, self.cumulative_length, values, axis=2)
        self.cumulative_length.add_(1)
        return self.keys, self.values


class DecodeGraph:
    """Owns the fixed input, output and KV buffers for one inference session."""

    @torch.inference_mode()
    def __init__(self, model, token, prefix, steps):
        if model.training or token.shape != (1, 1) or steps < 1:
            raise ValueError("DecodeGraph requires eval mode, one token and positive capacity")
        self.prefix_length = int(prefix.get_seq_length())
        self.capacity = self.prefix_length + steps
        self.cache = StaticCache(config=model.config, max_cache_len=self.capacity)
        for i, layer in enumerate(prefix.layers):
            if type(self.cache.layers[i]) is StaticLayer:
                self.cache.layers[i] = _ScatterKVLayer(self.capacity)
            self.cache.update(layer.keys, layer.values, i)
        self.token = token.clone()
        self.position = torch.full_like(token, self.prefix_length)
        # Graph replay references external tensor addresses. Keep their owners alive.
        self.model = model
        self.slots = torch.arange(self.capacity, device=token.device)
        self.graph = torch.npu.NPUGraph()

        def forward():
            valid = (self.slots <= self.position).view(1, 1, 1, -1)
            return model(self.token, past_key_values=self.cache, use_cache=True,
                         position_ids=self.position, attention_mask=valid).logits

        forward()
        self.reset()
        torch.npu.synchronize()
        self.capture_stream = torch.npu.Stream(device=token.device)
        with torch.npu.graph(self.graph, stream=self.capture_stream):
            self.logits = forward()
        self.capture_stream.synchronize()
        self.reset()

    @torch.inference_mode()
    def reset(self):
        """Restart from the original prompt. The valid-position mask hides stale slots."""
        for layer in self.cache.layers:
            layer.cumulative_length.fill_(self.prefix_length)
        self.position.fill_(self.prefix_length)
        self.steps = 0

    @torch.inference_mode()
    def __call__(self, token):
        """Return logits backed by the replay buffer, valid until the next step."""
        if token.shape != self.token.shape or token.device != self.token.device or token.dtype != self.token.dtype:
            raise ValueError("Decode token must match captured shape, device and dtype")
        if self.steps >= self.capacity - self.prefix_length:
            raise ValueError("Decode graph KV cache is full")
        self.token.copy_(token)
        self.graph.replay()
        self.position.add_(1)
        self.steps += 1
        return self.logits
