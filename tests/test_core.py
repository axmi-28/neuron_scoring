import numpy as np

from nscore.data import Example, pole_threshold
from nscore.metrics import auprc, balanced_accuracy, pearson
from nscore.scorers.simulation import crop_bounds, show_token, window
from nscore.scorers.substitution import fit_table


def test_window_crops_around_peak():
    ex = Example([str(i) for i in range(64)], [0.0] * 64, "top", 0.0, {"peak": 40})
    lo, hi = crop_bounds(ex, before=24, after=8)
    assert (lo, hi) == (16, 49)
    toks, acts = window(ex)
    assert toks[24] == "40" and len(acts) == 33


def test_show_token_visible_whitespace():
    assert show_token("\n") == "↵"
    assert show_token("  ") == "␣␣"
    assert show_token(" wine") == " wine"


def test_metrics_basic():
    assert abs(pearson([0, 1, 2], [0, 2, 4]) - 1) < 1e-9
    assert pearson([1, 1, 1], [0, 1, 2]) == 0.0
    assert auprc([0.9, 0.1], [1, 0]) == 1.0
    assert balanced_accuracy([1, 0, 0, 0], [1, 1, 0, 0]) == 0.75


def test_fit_table_monotone_and_zero_floor():
    lv = np.array([0, 0, 0, 5, 5, 9, 9])
    tr = np.array([0.0, 0.1, -1.0, 4.0, 6.0, 10.0, 12.0])
    t = fit_table(lv, tr)
    assert len(t) == 10 and np.all(np.diff(t) >= 0) and t[0] <= 0.1 and abs(t[9] - 11) < 1e-6


def test_pole_threshold_orientation():
    rec = {"quantiles": {"q": [0.001, 0.5, 0.999], "v": [-5.0, 0.0, 2.0]}}
    assert abs(pole_threshold(rec, "POSITIVE", 0.999) - 2.0) < 1e-9
    assert abs(pole_threshold(rec, "NEGATIVE", 0.999) - 5.0) < 1e-9
