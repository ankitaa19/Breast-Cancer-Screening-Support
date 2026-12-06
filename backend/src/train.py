"""End-to-end experiment: validation -> feature selection comparison -> model training ->
threshold selection (cross-validation, no test data) -> ONE evaluation on the untouched test set ->
SHAP. Everything the API/frontend/reports display is written to disk by this script.

Run:  python -m src.train          (about 1-2 minutes)
      python -m src.train --fast   (reduced grids, used by the unit tests)
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from . import config as C
from .data import correlation_analysis, load_data, split_data, validate_dataset
from .evaluate import (calibration_bins, choose_threshold, full_metrics, metrics_at, ppv_at_prevalence,
                       roc_points, threshold_table)
from .explain import Explainer
from .models import build_pipeline, param_grid, positive_proba, selected_features


def _log(msg: str, verbose: bool = True):
    if verbose:
        print(msg, flush=True)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def run(models_dir: Path = C.MODELS_DIR, reports_dir: Path = C.REPORTS_DIR, figures_dir: Path = C.FIGURES_DIR,
        data_dir: Path = C.DATA_DIR, fast: bool = False, make_figures: bool = True, verbose: bool = True) -> dict:
    t0 = time.time()
    for d in (models_dir, reports_dir, figures_dir, data_dir):
        Path(d).mkdir(parents=True, exist_ok=True)
    seed = C.SEED
    cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=seed)

    # ---------------------------------------------------------------- 1. data
    X, y = load_data()
    names = list(X.columns)
    dataset = validate_dataset(X, y)
    assert dataset["all_checks_passed"], f"dataset validation failed: {dataset['checks']}"
    corr = correlation_analysis(X)
    split = split_data(X, y, seed)
    Xtr, ytr = X.iloc[split["train"]], y.iloc[split["train"]]
    Xva, yva = X.iloc[split["val"]], y.iloc[split["val"]]
    Xdev, ydev = X.iloc[split["dev"]], y.iloc[split["dev"]]
    Xte, yte = X.iloc[split["test"]], y.iloc[split["test"]]
    dataset["splits"] = {k: {"n": int(len(split[k])), "n_malignant": int(y.iloc[split[k]].sum()),
                             "n_benign": int((1 - y.iloc[split[k]]).sum())} for k in ("train", "val", "test", "dev")}
    pd.concat([X, y.rename("malignant")], axis=1).assign(
        split=np.select([X.index.isin(split["train"]), X.index.isin(split["val"])], ["train", "val"], "test")
    ).to_csv(Path(data_dir) / "breast_cancer_wisconsin_diagnostic.csv", index_label="sample_id")
    _log(f"[1/6] data ok: {dataset['splits']}", verbose)

    # ---------------------------------------------- 2. feature-selection comparison (CV on TRAIN only)
    comparison: list[dict] = []
    fitted: dict[tuple, GridSearchCV] = {}
    for mk in C.MODEL_KEYS:
        for st in C.STRATEGIES:
            gs = GridSearchCV(build_pipeline(mk, st, seed), param_grid(mk, st, fast), scoring="roc_auc",
                              cv=cv, n_jobs=-1, refit=True)
            gs.fit(Xtr, ytr)
            fitted[(mk, st)] = gs
            best = gs.best_estimator_
            sel = selected_features(best, names)
            idx = gs.best_index_
            oof = cross_val_predict(clone(best), Xtr, ytr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
            oof_thr = choose_threshold(ytr, oof)
            pva = positive_proba(best, Xva)
            m05 = metrics_at(ytr, oof, 0.5)
            v05 = metrics_at(yva, pva, 0.5)
            comparison.append({
                "model": mk, "strategy": st, "n_features": len(sel), "selected_features": sel,
                "best_params": {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in gs.best_params_.items()},
                "cv_auc_mean": float(gs.cv_results_["mean_test_score"][idx]),
                "cv_auc_std": float(gs.cv_results_["std_test_score"][idx]),
                "cv_recall_at_0.5": m05["recall"], "cv_specificity_at_0.5": m05["specificity"],
                "cv_threshold_for_98_recall": oof_thr["threshold"],
                "cv_recall_at_that_threshold": oof_thr["recall"],
                "cv_specificity_at_98_recall": oof_thr["specificity"],
                "val_auc": float(roc_auc_score(yva, pva)),
                "val_recall_at_0.5": v05["recall"], "val_specificity_at_0.5": v05["specificity"],
                "val_fn_at_0.5": v05["fn"],
            })
            _log(f"    {mk:20s} {st:9s} k={len(sel):2d} cvAUC={comparison[-1]['cv_auc_mean']:.4f} "
                 f"valRecall@.5={v05['recall']:.3f}", verbose)

    # selection rule fixed BEFORE looking at test data: fewest features among strategies whose CV AUC is
    # within 0.005 of the best strategy for that model (ties -> higher CV AUC)
    chosen: dict[str, str] = {}
    for mk in C.MODEL_KEYS:
        rows = [r for r in comparison if r["model"] == mk]
        best_auc = max(r["cv_auc_mean"] for r in rows)
        ok = [r for r in rows if r["cv_auc_mean"] >= best_auc - 0.005]
        pick = sorted(ok, key=lambda r: (r["n_features"], -r["cv_auc_mean"]))[0]
        chosen[mk] = pick["strategy"]
        for r in rows:
            r["chosen"] = r["strategy"] == pick["strategy"]
    _log(f"[2/6] strategy per model: {chosen}", verbose)

    # ----------------------- 3. final models: threshold from OOF on DEV, then one test evaluation
    models_out: dict[str, dict] = {}
    pipes: dict[str, object] = {}
    test_proba: dict[str, np.ndarray] = {}
    grid_thr = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    for mk in C.MODEL_KEYS:
        st = chosen[mk]
        gs = fitted[(mk, st)]
        template = clone(gs.best_estimator_)                       # best hyper-parameters, unfitted
        oof = cross_val_predict(clone(template), Xdev, ydev, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        sel = choose_threshold(ydev, oof, C.TARGET_RECALL)
        thr = sel["threshold"]
        pva = positive_proba(gs.best_estimator_, Xva)               # validation check: fitted on train only
        val_metrics = full_metrics(yva, pva, thr)

        final = clone(template).fit(Xdev, ydev)                    # refit on train+validation
        pte = positive_proba(final, Xte)                           # ---- the single test evaluation ----
        test_at_thr = full_metrics(yte, pte, thr)
        test_at_05 = full_metrics(yte, pte, 0.5)
        sel_names = selected_features(final, names)
        pipes[mk], test_proba[mk] = final, pte
        thr_rows = threshold_table(ydev, oof, sorted(set(grid_thr + [thr])))
        for r in thr_rows:
            r["is_selected"] = abs(r["threshold"] - thr) < 1e-9
        fpr_o, tpr_o = test_at_thr["fp"] / (test_at_thr["fp"] + test_at_thr["tn"]), test_at_thr["recall"]
        models_out[mk] = {
            "key": mk, "display_name": C.MODEL_NAMES[mk], "strategy": st, "strategy_name": C.STRATEGY_NAMES[st],
            "needs_scaling": mk != "decision_tree",
            "best_params": comparison[[r["model"] == mk and r["strategy"] == st for r in comparison].index(True)]["best_params"],
            "n_features_used": len(sel_names), "selected_features": sel_names,
            "threshold": thr,
            "selection": {"data": "5-fold cross-validated out-of-fold predictions on train+validation (n=%d)" % len(Xdev),
                          "rule": f"highest threshold with out-of-fold malignant recall >= {C.TARGET_RECALL:.0%}",
                          "oof_metrics": full_metrics(ydev, oof, thr), "oof_auc": float(roc_auc_score(ydev, oof)),
                          "target_met_on_selection_data": sel["target_met_on_selection_data"]},
            "threshold_table": thr_rows,
            "validation_check": val_metrics,
            "test": test_at_thr, "test_at_default_0.5": test_at_05,
            "test_target_met": bool(test_at_thr["recall"] >= C.TARGET_RECALL),
            "roc_test": roc_points(yte, pte), "roc_operating_point": {"fpr": fpr_o, "tpr": tpr_o, "threshold": thr},
            "confusion_matrix": {"labels": ["Benign", "Malignant"],
                                 "matrix": [[test_at_thr["tn"], test_at_thr["fp"]], [test_at_thr["fn"], test_at_thr["tp"]]]},
            "calibration_test": calibration_bins(yte, pte),
            "ppv_illustration": [{"prevalence": p, "ppv": ppv_at_prevalence(test_at_thr["recall"], test_at_thr["specificity"], p)}
                                 for p in (0.01, 0.05)],
        }
        joblib.dump(final, Path(models_dir) / f"{mk}.joblib")
        _log(f"[3/6] {mk:20s} thr={thr:.3f} TEST recall={test_at_thr['recall']:.3f} "
             f"prec={test_at_thr['precision']:.3f} spec={test_at_thr['specificity']:.3f} auc={test_at_thr['roc_auc']:.4f} "
             f"FN={test_at_thr['fn']}", verbose)

    primary = sorted(C.MODEL_KEYS, key=lambda k: (-models_out[k]["selection"]["oof_metrics"]["specificity"],
                                                  -models_out[k]["selection"]["oof_auc"]))[0]
    for k in C.MODEL_KEYS:
        models_out[k]["is_primary"] = k == primary
    primary_reason = ("Model with the highest cross-validated specificity (fewest unnecessary referrals) among models "
                      "all constrained to >=98% out-of-fold malignant recall on train+validation data; ties broken "
                      "by out-of-fold ROC-AUC. Chosen without looking at the test set.")
    _log(f"[4/6] primary model: {primary}", verbose)

    # -------------------------------------------------------------------- 5. SHAP
    explainers = {k: Explainer(k, pipes[k], Xdev, names) for k in C.MODEL_KEYS}
    shap_global: dict[str, dict] = {}
    shap_test: dict[str, np.ndarray] = {}
    for k in C.MODEL_KEYS:
        sv = explainers[k].shap_full(Xte)
        shap_test[k] = sv
        mean_abs = np.abs(sv).mean(0)
        order = np.argsort(-mean_abs)
        ranks_pct = Xte.rank(pct=True)
        out_ = explainers[k].model_output(Xte)
        shap_global[k] = {
            "units": explainers[k].units, "base_value": explainers[k].base, "n_explained": int(len(Xte)),
            "additivity_max_abs_error": float(np.max(np.abs(explainers[k].base + sv.sum(1) - out_))),
            "importance": [{"rank": r + 1, "feature": names[i], "mean_abs_shap": float(mean_abs[i]),
                            "used_by_model": names[i] in models_out[k]["selected_features"]} for r, i in enumerate(order)],
            "beeswarm": {names[i]: {"shap": [round(float(v), 5) for v in sv[:, i]],
                                    "value_pct": [round(float(v), 4) for v in ranks_pct[names[i]]],
                                    "sample_ids": [int(s) for s in Xte.index]} for i in order[:15]},
        }
        _log(f"[5/6] SHAP {k}: top3={[names[i] for i in order[:3]]} additivity_err={shap_global[k]['additivity_max_abs_error']:.2e}", verbose)

    # three demonstration cases, chosen by a fixed rule on the primary model's test predictions
    thr_p = models_out[primary]["threshold"]
    pp = pd.Series(test_proba[primary], index=Xte.index)
    tp_ids = pp[(yte == 1) & (pp >= thr_p)]
    tn_ids = pp[(yte == 0) & (pp < thr_p)]
    case_a = int((tp_ids - tp_ids.median()).abs().idxmin())
    case_b = int((tn_ids - tn_ids.median()).abs().idxmin())
    rest = pp.drop([case_a, case_b])
    case_c = int((rest - thr_p).abs().idxmin())
    cases = [
        {"id": "A", "sample_id": case_a, "title": "Case A – clearly flagged malignant",
         "why_chosen": "Test sample with true label malignant, correctly flagged; score closest to the median of such cases."},
        {"id": "B", "sample_id": case_b, "title": "Case B – clearly not flagged (benign)",
         "why_chosen": "Test sample with true label benign, correctly not flagged; score closest to the median of such cases."},
        {"id": "C", "sample_id": case_c, "title": "Case C – borderline / near the threshold",
         "why_chosen": "Test sample whose score is closest to the decision threshold (hardest call for the model)."},
    ]
    for c in cases:
        c["true_label"] = "malignant" if int(y.iloc[c["sample_id"]]) == 1 else "benign"
        c["score_primary"] = float(pp.loc[c["sample_id"]])

    # ------------------------------------------------------------------ 6. persist
    meta = {
        "meta": {"project": "OncoScreen AI – Breast Cancer Screening Support (educational prototype)",
                 "seed": seed, "target_recall": C.TARGET_RECALL, "cv_folds": C.CV_FOLDS,
                 "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "python": platform.python_version(), "sklearn": sklearn.__version__,
                 "fast_mode": fast, "train_seconds": round(time.time() - t0, 1),
                 "disclaimer": C.DISCLAIMER,
                 "protocol": [
                     "Stratified 60/20/20 train/validation/test split (seed 42).",
                     "Hyper-parameters and feature-selection settings tuned by 5-fold CV on the training set only.",
                     "Feature selectors live inside the scikit-learn Pipeline, so they are fitted on training folds only.",
                     "Threshold = highest value with >=98% malignant recall in 5-fold out-of-fold predictions on train+validation.",
                     "Final models refit on train+validation; evaluated exactly once on the untouched test set."]},
        "dataset": dataset, "correlation": corr,
        "feature_selection": {"comparison": comparison, "chosen_strategy_per_model": chosen,
                              "rule": "Fewest features among strategies whose CV ROC-AUC is within 0.005 of the best strategy for that model.",
                              "original_n_features": len(names)},
        "models": models_out, "primary_model": primary, "primary_reason": primary_reason,
        "cases": cases, "shap_global_summary": {k: {kk: vv for kk, vv in v.items() if kk != "beeswarm"} for k, v in shap_global.items()},
        "split_indices": {k: [int(i) for i in split[k]] for k in ("train", "val", "test")},
        "feature_names": names,
    }
    meta = _jsonable(meta)
    (Path(models_dir) / "metadata.json").write_text(json.dumps(meta, indent=1))
    (Path(models_dir) / "shap_global.json").write_text(json.dumps(_jsonable(shap_global)))
    (Path(reports_dir) / "results.json").write_text(json.dumps(meta, indent=1))
    _log(f"[6/6] artefacts written to {models_dir}", verbose)

    if make_figures:
        from .figures import make_all_figures
        make_all_figures(X, y, split, meta, pipes, explainers, shap_test, test_proba, figures_dir, verbose)
    _log(f"done in {time.time() - t0:.0f}s", verbose)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="reduced hyper-parameter grids")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    run(fast=a.fast, make_figures=not a.no_figures)
