"""Metrics, threshold selection, ROC and calibration helpers. Malignant (1) is the positive class."""
from __future__ import annotations

import numpy as np
from scipy.stats import beta
from sklearn.metrics import (brier_score_loss, confusion_matrix, roc_auc_score, roc_curve)

from .config import TARGET_RECALL


def metrics_at(y_true, p, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    div = lambda a, b: float(a / b) if b else 0.0
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "threshold": float(threshold),
        "accuracy": div(tp + tn, tp + tn + fp + fn),
        "recall": recall,                       # malignant recall = sensitivity (primary metric)
        "precision": precision,                 # positive predictive value
        "f1": div(2 * precision * recall, precision + recall),
        "specificity": div(tn, tn + fp),
        "npv": div(tn, tn + fn),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "n_flagged": tp + fp,
    }


def exact_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    """Clopper-Pearson exact binomial confidence interval for a proportion k/n."""
    if n == 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def full_metrics(y_true, p, threshold: float) -> dict:
    m = metrics_at(y_true, p, threshold)
    y_true = np.asarray(y_true)
    m["roc_auc"] = float(roc_auc_score(y_true, p))
    m["brier"] = float(brier_score_loss(y_true, p))
    m["recall_ci95"] = exact_ci(m["tp"], m["tp"] + m["fn"])
    m["specificity_ci95"] = exact_ci(m["tn"], m["tn"] + m["fp"])
    m["n"] = int(len(y_true)); m["n_malignant"] = int(y_true.sum())
    return m


def choose_threshold(y_true, p, target_recall: float = TARGET_RECALL, step: float = 0.001) -> dict:
    """Highest threshold (on a 0.001 grid) whose recall on the SELECTION data is >= target.

    Using the highest feasible threshold keeps as many benign cases as possible below the
    flag line, i.e. it loses the least precision while still meeting the recall constraint.
    """
    y_true = np.asarray(y_true)
    grid = np.round(np.arange(step, 1.0, step), 6)
    best = None
    for t in grid[::-1]:
        m = metrics_at(y_true, p, t)
        if m["recall"] >= target_recall:
            best = t
            break
    if best is None:                      # cannot meet target at any threshold in (0,1)
        best = float(grid[0])
    out = metrics_at(y_true, p, best)
    out["target_met_on_selection_data"] = bool(out["recall"] >= target_recall)
    return out


def threshold_table(y_true, p, thresholds: list[float]) -> list[dict]:
    rows = []
    for t in thresholds:
        m = metrics_at(y_true, p, t)
        rows.append({k: m[k] for k in ("threshold", "recall", "precision", "specificity", "f1",
                                       "accuracy", "tp", "fp", "fn", "tn", "n_flagged")})
    return rows


def roc_points(y_true, p, max_points: int = 120) -> dict:
    fpr, tpr, thr = roc_curve(y_true, p)
    if len(fpr) > max_points:                     # keep shape, drop redundant collinear points
        keep = np.unique(np.concatenate([[0, len(fpr) - 1], np.linspace(0, len(fpr) - 1, max_points).astype(int)]))
        fpr, tpr, thr = fpr[keep], tpr[keep], thr[keep]
    thr = np.where(np.isinf(thr), 1.0, thr)
    return {"fpr": [round(float(v), 5) for v in fpr], "tpr": [round(float(v), 5) for v in tpr],
            "thresholds": [round(float(v), 5) for v in thr], "auc": float(roc_auc_score(y_true, p))}


def calibration_bins(y_true, p, n_bins: int = 5) -> list[dict]:
    """Equal-count (quantile) reliability bins: mean predicted score vs observed malignant rate."""
    y_true, p = np.asarray(y_true), np.asarray(p)
    order = np.argsort(p)
    out = []
    for chunk in np.array_split(order, n_bins):
        if len(chunk) == 0:
            continue
        out.append({"mean_score": float(p[chunk].mean()), "observed_rate": float(y_true[chunk].mean()),
                    "n": int(len(chunk))})
    return out


def ppv_at_prevalence(sensitivity: float, specificity: float, prevalence: float) -> float:
    """Bayes' rule: PPV for an *illustrative* disease prevalence."""
    tp = sensitivity * prevalence
    fp = (1 - specificity) * (1 - prevalence)
    return float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
