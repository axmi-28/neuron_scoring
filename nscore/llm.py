"""Local LLM backend (MLX) for logprob-based simulation and for text generation.

The simulator never generates: it reads, in one forward pass, the next-token distribution at chosen
"slot" positions restricted to a small set of answer tokens (e.g. the digits 0-9). Only the hidden states
at the slots go through the LM head, so a 10k-token prompt costs one prefill and almost no memory.

Any OpenAI-compatible server that returns top logprobs could replace this (OpenRouter does not return
prompt logprobs, which is why Neuronpedia's current fuzz/detection runs with log_prob=False).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

_MODELS: dict[str, tuple] = {}

# Keep MLX's Metal buffer cache small: several scoring processes share a 24 GB laptop.
try:
    mx.set_cache_limit(512 * 1024**2)
except AttributeError:  # older mlx
    mx.metal.set_cache_limit(512 * 1024**2)


def load(path: str):
    if path not in _MODELS:
        from mlx_lm import load as _load

        model, tok = _load(path)
        _MODELS[path] = (model, tok)
    return _MODELS[path]


@dataclass
class SlotResult:
    probs: np.ndarray  # [n_slots, n_answers], renormalized over the answer tokens
    mass: np.ndarray  # [n_slots] total probability the model put on the answer tokens
    n_tokens: int
    seconds: float


def _lm_head_rows(model, token_ids: list[int]):
    inner = model.model if hasattr(model, "model") else model.language_model.model
    if getattr(model, "args", None) is not None and getattr(model.args, "tie_word_embeddings", False):
        emb = inner.embed_tokens
        return lambda h: emb.as_linear(h)[..., mx.array(token_ids)]
    head = model.lm_head
    return lambda h: head(h)[..., mx.array(token_ids)]


def slot_distributions(path: str, ids: list[int], slots: list[int], answer_ids: list[int]) -> SlotResult:
    """Distribution over `answer_ids` for the token that would follow each position in `slots`."""
    model, _ = load(path)
    t0 = time.time()
    inner = model.model
    h = inner(mx.array(ids)[None])  # [1, T, d] (final norm applied by the inner model)
    hs = h[0, mx.array(slots)]
    # full-vocab logsumexp is needed for `mass`; compute it only at the slots
    if getattr(model.args, "tie_word_embeddings", False):
        full = inner.embed_tokens.as_linear(hs)
    else:
        full = model.lm_head(hs)
    full = full.astype(mx.float32)
    lse = mx.logsumexp(full, axis=-1, keepdims=True)
    sub = full[:, mx.array(answer_ids)] - lse
    mx.eval(sub)
    logp = np.array(sub)
    p = np.exp(logp)
    mass = p.sum(-1)
    probs = p / np.clip(mass[:, None], 1e-12, None)
    return SlotResult(probs=probs, mass=mass, n_tokens=len(ids), seconds=time.time() - t0)


def chat_prefix_ids(path: str, system: str, user: str, assistant_start: str = "") -> list[int]:
    """Token ids of a chat prompt up to (and including) the start of the assistant turn."""
    _, tok = load(path)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    kwargs = {"add_generation_prompt": True, "tokenize": False}
    try:
        text = tok.apply_chat_template(msgs, enable_thinking=False, **kwargs)
    except TypeError:
        text = tok.apply_chat_template(msgs, **kwargs)
    return tok.encode(text + assistant_start, add_special_tokens=False)


def encode(path: str, text: str) -> list[int]:
    _, tok = load(path)
    return tok.encode(text, add_special_tokens=False)


def generate(path: str, system: str, user: str, max_tokens: int = 800, temp: float = 0.7, seed: int = 0) -> str:
    from mlx_lm import generate as _gen
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(path)
    mx.random.seed(seed)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return _gen(model, tok, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(temp=temp), verbose=False)


def prefix_then_suffixes(path: str, prefix: list[int], suffixes: list[list[int]], answer_ids: list[int]) -> tuple[np.ndarray, int]:
    """Run `prefix` once, then each suffix on top of the cached prefix (trimmed back after each), and return the
    distribution over `answer_ids` for the token following each suffix: [n_suffixes, n_answers]. Also returns
    the number of tokens actually processed."""
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

    model, _ = load(path)
    inner = model.model
    cache = make_prompt_cache(model)
    h = inner(mx.array(prefix)[None], cache=cache)
    mx.eval(h)
    tied = getattr(model.args, "tie_word_embeddings", False)
    out, n_tok = [], len(prefix)
    for suf in suffixes:
        h = inner(mx.array(suf)[None], cache=cache)
        last = h[0, -1:]
        full = (inner.embed_tokens.as_linear(last) if tied else model.lm_head(last)).astype(mx.float32)
        sub = full[:, mx.array(answer_ids)] - mx.logsumexp(full, axis=-1, keepdims=True)
        mx.eval(sub)
        p = np.exp(np.array(sub))[0]
        out.append(p / max(p.sum(), 1e-12))
        n_tok += len(suf)
        trim_prompt_cache(cache, len(suf))
    return np.array(out), n_tok
