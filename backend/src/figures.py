"""Static figures for the reports (all drawn from the real experiment objects)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap

from . import config as C
from .evaluate import roc_points

NAVY, BLUE, TEAL, AMBER, RED, GREY = "#0B2545", "#2F6FDE", "#0F9D8A", "#E8A33D", "#D64545", "#8A94A6"
MODEL_COLORS = {"logistic_regression": BLUE, "svm": TEAL, "decision_tree": AMBER}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#C9D1DE", "axes.labelcolor": NAVY,
                     "text.color": NAVY, "xtick.color": NAVY, "ytick.color": NAVY, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130, "savefig.bbox": "tight"})


def _save(fig, d: Path, name: str):
    fig.savefig(d / name, dpi=160, facecolor="white")
    plt.close(fig)


def make_all_figures(X, y, split, meta, pipes, explainers, shap_test, test_proba, figures_dir, verbose=True):
    d = Path(figures_dir)
    d.mkdir(parents=True, exist_ok=True)
    names = list(X.columns)
    Xte, yte = X.iloc[split["test"]], y.iloc[split["test"]]

    # class distribution
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    counts = [int((y == 0).sum()), int((y == 1).sum())]
    ax.bar(["Benign", "Malignant"], counts, color=[TEAL, RED], width=0.55)
    for i, v in enumerate(counts):
        ax.text(i, v + 5, f"{v} ({100 * v / len(y):.1f}%)", ha="center", fontsize=10)
    ax.set_ylabel("Samples"); ax.set_title("Class distribution (n=569)", loc="left", fontsize=11)
    _save(fig, d, "class_distribution.png")

    # correlation heatmap (hierarchically ordered so redundant blocks are visible)
    from scipy.cluster.hierarchy import leaves_list, linkage
    corr = X.corr()
    order = leaves_list(linkage(1 - corr.abs().to_numpy()[np.triu_indices(30, 1)], "average"))
    cm = corr.iloc[order, order]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#FFFFFF", RED])
    im = ax.imshow(cm, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(30)); ax.set_xticklabels(cm.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(30)); ax.set_yticklabels(cm.index, fontsize=8)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04); cb.set_label("Pearson r")
    ax.set_title("Feature correlation heatmap (clustered order)", loc="left", fontsize=13)
    _save(fig, d, "correlation_heatmap.png")

    # ROC curves (test) with operating points
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for k in C.MODEL_KEYS:
        m = meta["models"][k]; r = m["roc_test"]
        ax.plot(r["fpr"], r["tpr"], color=MODEL_COLORS[k], lw=2, label=f"{m['display_name']} (AUC {r['auc']:.3f})")
        op = m["roc_operating_point"]
        ax.scatter([op["fpr"]], [op["tpr"]], color=MODEL_COLORS[k], edgecolor=NAVY, zorder=5, s=55)
    ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=1)
    ax.axhline(C.TARGET_RECALL, color=RED, lw=0.8, ls=":")
    ax.text(0.55, C.TARGET_RECALL - 0.045, "98% recall target", color=RED, fontsize=8)
    ax.set_xlabel("False positive rate (1 − specificity)"); ax.set_ylabel("True positive rate (malignant recall)")
    ax.set_title("ROC curves on the test set\n(dots = tuned operating thresholds)", loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    _save(fig, d, "roc_curves.png")

    # confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, k in zip(axes, C.MODEL_KEYS):
        m = meta["models"][k]; cmx = np.array(m["confusion_matrix"]["matrix"])
        ax.imshow(cmx, cmap=LinearSegmentedColormap.from_list("b", ["#FFFFFF", BLUE]), vmin=0, vmax=cmx.max() * 1.1)
        for (i, j), v in np.ndenumerate(cmx):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=16, color=RED if (i == 1 and j == 0 and v > 0) else NAVY)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Not flagged", "Flagged"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "Malignant"])
        ax.set_xlabel("Model decision"); ax.set_ylabel("True label")
        ax.set_title(f"{m['display_name']}\nthreshold {m['threshold']:.3f}", fontsize=10)
        ax.spines[:].set_visible(False)
    fig.suptitle("Confusion matrices on the test set (malignant = positive class)", x=0.01, ha="left", fontsize=12)
    _save(fig, d, "confusion_matrices.png")

    # threshold sweep (out-of-fold, selection data) for the primary model
    pk = meta["primary_model"]; tt = meta["models"][pk]["threshold_table"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    t = [r["threshold"] for r in tt]
    ax.plot(t, [r["recall"] for r in tt], color=RED, marker="o", ms=3, label="Malignant recall")
    ax.plot(t, [r["specificity"] for r in tt], color=TEAL, marker="o", ms=3, label="Specificity")
    ax.plot(t, [r["precision"] for r in tt], color=BLUE, marker="o", ms=3, label="Precision")
    ax.axhline(C.TARGET_RECALL, color=RED, ls=":", lw=0.8)
    ax.axvline(meta["models"][pk]["threshold"], color=NAVY, ls="--", lw=1)
    ax.set_xlabel("Decision threshold on P(malignant)"); ax.set_ylabel("Metric (out-of-fold, selection data)")
    ax.set_title(f"Threshold trade-off – {meta['models'][pk]['display_name']}", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, d, "threshold_tradeoff.png")

    # feature selection: number of features per strategy
    comp = pd.DataFrame(meta["feature_selection"]["comparison"])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    w = 0.26
    for i, st in enumerate(C.STRATEGIES):
        sub = comp[comp.strategy == st]
        ax.bar(np.arange(3) + (i - 1) * w, sub.n_features, w, label=C.STRATEGY_NAMES[st], color=[GREY, BLUE, TEAL][i])
    ax.set_xticks(range(3)); ax.set_xticklabels([C.MODEL_NAMES[k].split(" (")[0] for k in C.MODEL_KEYS])
    ax.set_ylabel("Features used"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Features retained by each selection strategy", loc="left", fontsize=11)
    _save(fig, d, "feature_selection_counts.png")

    # SHAP: beeswarm for every model, bar for primary, force + waterfall for 3 cases of primary
    for k in C.MODEL_KEYS:
        plt.figure(figsize=(8, 7))
        shap.summary_plot(shap_test[k], Xte, feature_names=names, max_display=15, show=False, plot_size=None)
        plt.title(f"SHAP summary – {C.MODEL_NAMES[k]} ({explainers[k].units})", loc="left", fontsize=11)
        plt.savefig(d / f"shap_summary_{k}.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close()
    plt.figure(figsize=(7, 6))
    shap.summary_plot(shap_test[pk], Xte, feature_names=names, max_display=15, plot_type="bar", show=False, plot_size=None)
    plt.title(f"Global feature importance (mean |SHAP|) – {C.MODEL_NAMES[pk]}", loc="left", fontsize=11)
    plt.savefig(d / "shap_importance_bar.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close()

    ex = explainers[pk]
    for c in meta["cases"]:
        sid = c["sample_id"]; row = X.loc[[sid]]
        sv = ex.shap_full(row)[0]
        shap.force_plot(ex.base, sv, row.iloc[0].round(3), feature_names=names, matplotlib=True, show=False,
                        figsize=(18, 3.6), contribution_threshold=0.04, text_rotation=12)
        plt.title(f"{c['title']} – sample #{sid} ({ex.units})", fontsize=10, loc="left", y=1.18)
        plt.savefig(d / f"shap_force_case_{c['id']}.png", dpi=140, bbox_inches="tight", facecolor="white"); plt.close()
        expl = shap.Explanation(values=sv, base_values=ex.base, data=row.iloc[0].to_numpy(), feature_names=names)
        plt.figure(figsize=(8, 5))
        shap.plots.waterfall(expl, max_display=10, show=False)
        plt.title(f"{c['title']} – sample #{sid}", fontsize=10, loc="left")
        plt.savefig(d / f"shap_waterfall_case_{c['id']}.png", dpi=140, bbox_inches="tight", facecolor="white"); plt.close()
    if verbose:
        print(f"[figs] wrote {len(list(d.glob('*.png')))} figures to {d}", flush=True)
