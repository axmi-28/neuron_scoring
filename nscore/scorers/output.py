"""Output-side scoring for STEERING-aspect labels (what a pole *writes*), cheapest first.

logit_fit: the pole's top promoted tokens (Neuronpedia's `pos_str` / `neg_str`, i.e. the down_proj column
through the unembedding) are shown to a judge model with the label; score = P("Yes") that the tokens fit
the label, read from logprobs in one forward pass. Reported against a null of other neurons' tokens,
so a label that fits any token list (e.g. "words") does not win.

The more faithful but costlier test (steer the pole at matched KL, generate, and have a judge pick the
steered set among random-neuron sets; Gur-Arieh et al. 2025) is `steer_judge` in scripts/run_output.py.
"""

from __future__ import annotations

import numpy as np

from nscore import llm

SYSTEM = "You judge whether a description matches a list of tokens. Answer Yes or No."
USER = """A component of a language model, when active, pushes the model to output these tokens next:
{tokens}

Description of what this component does: "{label}"

Is the description a good match for these tokens (most of the meaningful tokens fit the description)? Answer Yes or No."""


def _clean(tokens: list[str], k: int = 15) -> str:
    toks = [t.replace("\n", "↵") for t in tokens if t and t.strip()][:k]
    return ", ".join(repr(t) for t in toks)


def p_yes(model_path: str, label: str, tokens: list[str]) -> float:
    ids = llm.chat_prefix_ids(model_path, SYSTEM, USER.format(tokens=_clean(tokens), label=label.strip()))
    yes = [llm.encode(model_path, "Yes")[0], llm.encode(model_path, "No")[0]]
    r = llm.slot_distributions(model_path, ids, [len(ids) - 1], yes)
    return float(r.probs[0, 0])


def logit_fit(model_path: str, label: str, own_tokens: list[str], null_token_lists: list[list[str]]) -> dict:
    own = p_yes(model_path, label, own_tokens)
    null = np.array([p_yes(model_path, label, t) for t in null_token_lists]) if null_token_lists else np.array([])
    return {
        "logit_fit": own,
        "logit_fit_null_mean": float(null.mean()) if len(null) else float("nan"),
        "logit_fit_lift": own - float(null.mean()) if len(null) else float("nan"),
        "logit_fit_pct": float((own > null).mean() + 0.5 * (own == null).mean()) if len(null) else float("nan"),
    }
