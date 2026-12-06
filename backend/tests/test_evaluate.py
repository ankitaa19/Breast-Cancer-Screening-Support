import numpy as np

from src.evaluate import choose_threshold, exact_ci, metrics_at, ppv_at_prevalence


def test_metrics_malignant_positive():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([.9, .8, .4, .2, .6, .3, .1, .05])
    m = metrics_at(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 2, 1, 3)
    assert m["recall"] == 0.5 and abs(m["precision"] - 2 / 3) < 1e-9 and m["specificity"] == 0.75


def test_threshold_is_inclusive():
    assert metrics_at(np.array([1, 0]), np.array([0.5, 0.1]), 0.5)["tp"] == 1


def test_choose_threshold_meets_target_with_highest_value():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(100), np.zeros(200)].astype(int)
    p = np.r_[rng.beta(5, 2, 100), rng.beta(2, 5, 200)]
    sel = choose_threshold(y, p, 0.98)
    assert sel["recall"] >= 0.98 and sel["target_met_on_selection_data"]
    higher = metrics_at(y, p, sel["threshold"] + 0.001)
    assert higher["recall"] < 0.98                      # any higher threshold would break the target


def test_lower_threshold_never_lowers_recall():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300); p = rng.random(300)
    rec = [metrics_at(y, p, t)["recall"] for t in (0.9, 0.5, 0.1)]
    assert rec == sorted(rec)


def test_confidence_interval_and_ppv():
    lo, hi = exact_ci(41, 42)
    assert 0.85 < lo < 0.97 < hi <= 1.0
    assert ppv_at_prevalence(0.98, 0.93, 0.01) < 0.15   # low prevalence -> low PPV
