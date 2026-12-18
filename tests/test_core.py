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


def test_null_table_and_percentile():
    from nscore.calibrate import NullTable, per_neuron_percentile

    t = NullTable.from_rows([{"m": v} for v in [0.0, 0.1, 0.2, 0.3]], "m")
    assert t.percentile(0.25) == 0.75 and t.percentile(-1) == 0.0
    assert per_neuron_percentile(0.5, [0.1, 0.5, 0.9]) == 0.5


def test_permutation_p_detects_real_signal():
    from nscore.metrics import permutation_p
    from nscore.scorers.simulation import SimOutput

    rng = np.random.default_rng(0)
    true = [np.where(rng.random(20) < 0.2, rng.random(20) * 10, 0.0) for _ in range(30)]
    good = SimOutput(expected=[t / 2 + rng.random(20) * 0.1 for t in true], p_fire=[np.zeros(20)] * 30, true=true, sources=["band"] * 30, n_prompt_tokens=0, seconds=0, mass=1)
    bad = SimOutput(expected=[rng.random(20) for _ in true], p_fire=[np.zeros(20)] * 30, true=true, sources=["band"] * 30, n_prompt_tokens=0, seconds=0, mass=1)
    assert permutation_p(good, 100) < 0.05 and permutation_p(bad, 100) > 0.05


def test_label_diagnostics():
    import numpy as np

    from nscore.metrics import label_diagnostics
    from nscore.scorers.simulation import SimOutput

    true = [np.array([0, 9.0, 0]), np.array([0, 8.0, 0]), np.array([0, 0.1, 0]), np.array([0, 0.2, 0])]
    src = ["top", "top", "band:0.9-0.99", "anti"]
    exl = SimOutput([np.array([v]) for v in (8, 2, 1, 7)], [np.array([0.5])] * 4, true, src, 0, 0, 1)
    d = label_diagnostics(exl_sim=exl)
    assert d["recall"] == 0.5 and d["false_alarm"] == 0.5 and d["false_alarm_opp"] == 1.0
    tok = SimOutput([np.array([0, 5, 0]), np.array([5, 0, 0]), np.zeros(3), np.zeros(3)], [np.zeros(3)] * 4, true, src, 0, 0, 1)
    assert label_diagnostics(tok_sim=tok)["localization"] == 0.5
