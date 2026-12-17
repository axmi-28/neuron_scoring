"""Subject model access (MLX): read one MLP neuron's activation, or overwrite it, during a forward pass.

Neuron activation = swiglu(gate_proj(x), up_proj(x))[..., n] = silu(gate) * up, i.e. the input to
down_proj, matching Neuronpedia's dashboards (`act`, `gate`, `up`).
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nscore import llm


class _Hook:
    def __init__(self, mlp, neuron: int):
        self.mlp, self.neuron = mlp, neuron
        self.record: np.ndarray | None = None
        self.override: np.ndarray | None = None  # [T] values or NaN = keep
        self.onehot = None

    def __call__(self, x):
        m = self.mlp
        h = nn.silu(m.gate_proj(x)) * m.up_proj(x)
        a = h[..., self.neuron]
        self.record = a
        if self.override is not None:
            ov = mx.array(self.override, dtype=h.dtype)[None]
            keep = mx.isnan(ov)
            new = mx.where(keep, a, ov)
            if self.onehot is None or self.onehot.shape[-1] != h.shape[-1]:
                oh = np.zeros(h.shape[-1], dtype=np.float32)
                oh[self.neuron] = 1.0
                self.onehot = mx.array(oh, dtype=h.dtype)
            h = h + (new - a)[..., None] * self.onehot
        return m.down_proj(h)


class Subject:
    def __init__(self, path: str):
        self.path = path
        self.model, self.tok = llm.load(path)
        self.layers = self.model.model.layers

    def _install(self, layer: int, neuron: int) -> _Hook:
        blk = self.layers[layer]
        orig = blk.mlp
        hook = _Hook(orig, neuron)

        class Wrapped(nn.Module):
            def __call__(self_inner, x):  # noqa: N805
                return hook(x)

        w = Wrapped()
        blk.mlp = w
        hook._orig = orig
        hook._blk = blk
        return hook

    @staticmethod
    def _remove(hook: _Hook):
        hook._blk.mlp = hook._orig

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def activations(self, ids: list[int], layer: int, neuron: int) -> np.ndarray:
        hook = self._install(layer, neuron)
        try:
            h = self.model.model(mx.array(ids)[None])
            mx.eval(h, hook.record)
            return np.array(hook.record[0].astype(mx.float32))
        finally:
            self._remove(hook)

    def batch_max_activation(self, texts: list[str], layer: int, neuron: int) -> list[np.ndarray]:
        return [self.activations(self.encode(t), layer, neuron) for t in texts]

    def logprobs(self, ids: list[int], layer: int, neuron: int, override: np.ndarray | None = None) -> tuple[mx.array, np.ndarray]:
        """Full next-token log-probs [T, V] with the neuron optionally overridden (NaN = keep)."""
        hook = self._install(layer, neuron)
        hook.override = override
        try:
            logits = self.model(mx.array(ids)[None])[0].astype(mx.float32)
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            mx.eval(lp, hook.record)
            return lp, np.array(hook.record[0].astype(mx.float32))
        finally:
            self._remove(hook)


def kl_per_position(lp_ref: mx.array, lp_new: mx.array) -> np.ndarray:
    """KL(ref || new) at each position."""
    p = mx.exp(lp_ref)
    kl = (p * (lp_ref - lp_new)).sum(-1)
    mx.eval(kl)
    return np.array(kl)
