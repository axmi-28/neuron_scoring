"""Null calibration: turn a raw score into "how much better than an unrelated label" so that scores are
comparable across neurons, layers and score types.

Two versions:
  - per-neuron null (exact, costs K extra simulations per neuron-pole): percentile of the label's score
    among K labels written for other neurons, scored on the same neuron-pole.
  - global null table (free at scoring time): the distribution of the score for random (label, neuron)
    pairs, estimated once per (model, score type, optionally layer band). Gives a percentile and a z-score.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class NullTable:
    metric: str
    values: np.ndarray  # sorted null scores

    def percentile(self, x: float) -> float:
        return float(np.searchsorted(self.values, x, side="right") / max(len(self.values), 1))

    def z(self, x: float) -> float:
        sd = self.values.std()
        return float((x - self.values.mean()) / sd) if sd > 0 else float("nan")

    def save(self, path: Path):
        path.write_text(json.dumps({"metric": self.metric, "values": self.values.tolist()}))

    @classmethod
    def load(cls, path: Path) -> NullTable:
        d = json.loads(path.read_text())
        return cls(d["metric"], np.array(d["values"]))

    @classmethod
    def from_rows(cls, rows: list[dict], metric: str) -> NullTable:
        vals = np.array(sorted(r[metric] for r in rows if r.get(metric) is not None and not np.isnan(r[metric])))
        return cls(metric, vals)


def per_neuron_percentile(own: float, nulls: list[float]) -> float:
    nulls = [x for x in nulls if not np.isnan(x)]
    if not nulls or np.isnan(own):
        return float("nan")
    return float(np.mean([1.0 if own > x else 0.5 if own == x else 0.0 for x in nulls]))
