"""Create and execute notebooks/Model_Notebook.ipynb (outputs are real, produced at build time)."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from . import config as C

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# Model Notebook — Breast Cancer Screening Support (Case Study 10)
**Three classifiers, ROC curves and the threshold table.** Educational prototype — not a diagnostic device.

Protocol: stratified 60/20/20 split · pipelines with selection/scaling inside · 5-fold CV tuning on the training set only · threshold from out-of-fold predictions on train+validation (target malignant recall ≥ 98%) · one evaluation on the untouched test set.
Class coding everywhere: **malignant = 1**, benign = 0.""")
code("""import sys, json, warnings, tempfile
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))          # backend/ on the path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from src import config as C
from src.data import load_data, split_data, validate_dataset, correlation_analysis
from src.models import build_pipeline, param_grid, positive_proba
from src.evaluate import metrics_at, choose_threshold, full_metrics, threshold_table
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)""")
md("## 1. Data, label mapping and validation")
code("""X, y = load_data()
v = validate_dataset(X, y)
print("shape:", X.shape, "| malignant:", int(y.sum()), "| benign:", int((1 - y).sum()))
print("missing:", v["missing_values"], "| duplicates:", v["duplicate_rows"], "| all checks passed:", v["all_checks_passed"])
pd.DataFrame({"check": list(v["checks"]), "passed": list(v["checks"].values())})""")
md("## 2. Stratified train / validation / test split")
code("""split = split_data(X, y, C.SEED)
pd.DataFrame({k: {"n": len(split[k]), "malignant": int(y.iloc[split[k]].sum()), "% malignant": round(100*y.iloc[split[k]].mean(), 1)}
              for k in ("train", "val", "test")}).T""")
md("""## 3. Pipelines
Feature selection (filter or embedded L1) and scaling are **steps of the pipeline**, so they are fitted on training folds only. The decision tree has no scaler (trees are invariant to monotone scaling).""")
code("""for m in C.MODEL_KEYS:
    for s in C.STRATEGIES:
        print(f"{m:20s} {s:9s} ->", " > ".join(n for n, _ in build_pipeline(m, s).steps))""")
md("""## 4. Full experiment
`src.train.run` performs: CV tuning of every model × selection strategy on the training set → strategy choice by a pre-fixed rule → out-of-fold threshold selection on train+validation → refit → **single** test evaluation. It is executed here into a temporary folder and then compared with the deployed model files.""")
code("""from src.train import run
tmp = Path(tempfile.mkdtemp())
meta = run(models_dir=tmp/"m", reports_dir=tmp/"r", figures_dir=tmp/"f", data_dir=tmp/"d", make_figures=False, verbose=False)
deployed = json.load(open(C.MODELS_DIR / "metadata.json"))
for k in C.MODEL_KEYS:
    assert abs(meta["models"][k]["test"]["roc_auc"] - deployed["models"][k]["test"]["roc_auc"]) < 1e-12
    assert meta["models"][k]["threshold"] == deployed["models"][k]["threshold"]
print("Notebook run reproduces the deployed models exactly (same AUCs and thresholds).")""")
md("## 5. Feature selection: filter vs embedded (30 original features)")
code("""fs = pd.DataFrame(meta["feature_selection"]["comparison"])
fs["strategy"] = fs["strategy"].map(C.STRATEGY_NAMES)
fs[["model","strategy","n_features","cv_auc_mean","cv_auc_std","cv_recall_at_0.5","cv_specificity_at_98_recall","val_auc","val_recall_at_0.5","val_fn_at_0.5","chosen"]].round(4)""")
code("""for k in C.MODEL_KEYS:
    m = meta["models"][k]
    print(f"{m['display_name']:30s} {m['strategy_name']}: {m['n_features_used']} of 30 features -> {m['selected_features']}")""")
md("""Recall is **not assumed** to be preserved: compare `cv_recall_at_0.5` and `val_recall_at_0.5` across strategies above.""")
md("## 6. Threshold selection — out-of-fold table (selection data, not test)")
code("""for k in C.MODEL_KEYS:
    m = meta["models"][k]
    print(f"\\n== {m['display_name']} | rule: {m['selection']['rule']} | selected threshold = {m['threshold']} | target met on selection data: {m['selection']['target_met_on_selection_data']}")
    display(pd.DataFrame(m["threshold_table"]).round(3))""")
md("## 7. Test-set results (evaluated once)")
code("""rows = []
for k in C.MODEL_KEYS:
    m = meta["models"][k]
    for label, t in (("tuned", m["test"]), ("default 0.5", m["test_at_default_0.5"])):
        rows.append({"model": m["display_name"], "threshold": label + f" ({t['threshold']:.3f})", "accuracy": t["accuracy"], "recall (malignant)": t["recall"],
                     "precision": t["precision"], "F1": t["f1"], "specificity": t["specificity"], "ROC-AUC": t["roc_auc"], "TP": t["tp"], "FP": t["fp"], "FN": t["fn"], "TN": t["tn"]})
res = pd.DataFrame(rows).round(4); res""")
code("""for k in C.MODEL_KEYS:
    m = meta["models"][k]; t = m["test"]
    print(f"{m['display_name']:30s} recall {t['recall']:.3f} (95% CI {t['recall_ci95'][0]:.3f}-{t['recall_ci95'][1]:.3f}) -> 98% target {'MET' if m['test_target_met'] else 'NOT MET'} on the test set")""")
md("## 8. ROC curves and confusion matrices (test set)")
code("""colors = {"logistic_regression": "#2F6FDE", "svm": "#0F9D8A", "decision_tree": "#C9820F"}
fig, axes = plt.subplots(1, 4, figsize=(20, 4.4), gridspec_kw={"width_ratios": [1.25, 1, 1, 1]})
ax = axes[0]
for k in C.MODEL_KEYS:
    m = meta["models"][k]; r = m["roc_test"]
    ax.plot(r["fpr"], r["tpr"], color=colors[k], lw=2, label=f"{m['display_name'].split(' (')[0]} (AUC {r['auc']:.3f})")
    ax.scatter(m["roc_operating_point"]["fpr"], m["roc_operating_point"]["tpr"], color=colors[k], edgecolor="k", zorder=5)
ax.plot([0, 1], [0, 1], "--", color="grey"); ax.axhline(0.98, color="red", ls=":", lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("Malignant recall (TPR)"); ax.set_title("ROC (dots = tuned thresholds)"); ax.legend(loc="lower right", fontsize=8)
for ax, k in zip(axes[1:], C.MODEL_KEYS):
    m = meta["models"][k]; cm = np.array(m["confusion_matrix"]["matrix"])
    ax.imshow(cm, cmap="Blues")
    for (i, j), val in np.ndenumerate(cm): ax.text(j, i, val, ha="center", va="center", fontsize=16)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Not flagged", "Flagged"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "Malignant"])
    ax.set_title(f"{m['display_name'].split(' (')[0]}\\nthr={m['threshold']:.3f}")
plt.tight_layout(); plt.show()""")
md("## 9. Reload the persisted pipelines and re-score the test set")
code("""X_te, y_te = X.iloc[split["test"]], y.iloc[split["test"]]
for k in C.MODEL_KEYS:
    pipe = joblib.load(C.MODELS_DIR / f"{k}.joblib")
    p = positive_proba(pipe, X_te)
    t = deployed["models"][k]["threshold"]
    m = metrics_at(y_te, p, t)
    assert m["tp"] == deployed["models"][k]["test"]["tp"] and m["fn"] == deployed["models"][k]["test"]["fn"]
    print(f"{k:20s} persisted model reproduces test TP/FN: {m['tp']}/{m['fn']}  (recall {m['recall']:.3f})")""")
md("## 10. Interpretation")
code("""p = meta["models"][meta["primary_model"]]; t = p["test"]; o = p["test_at_default_0.5"]
print(f"Selected model: {p['display_name']} (highest out-of-fold specificity under the >=98% recall constraint).")
print(f"Tuned threshold {p['threshold']:.3f}: recall {t['recall']:.1%}, precision {t['precision']:.1%}, specificity {t['specificity']:.1%}, {t['fn']} malignant missed, {t['fp']} benign flagged.")
print(f"Default 0.5     : recall {o['recall']:.1%}, precision {o['precision']:.1%}, {o['fn']} missed, {o['fp']} benign flagged.")
print("98% recall target on the test set:", "MET" if p["test_target_met"] else "NOT MET -- reported honestly; not re-tuned on test data.")""")
md("""**Take-aways.** (1) Logistic Regression and the SVM reach test ROC-AUC ≈ 0.996–0.997; the Decision Tree is clearly weaker and cannot reach 98% recall without flagging almost every sample. (2) With 42 malignant test samples, 98% recall means *no* misses, so a single miss gives 97.6% and the confidence interval is wide. (3) Prioritising recall costs precision (see tuned vs default 0.5 rows). (4) The probability is an uncalibrated model score — a below-threshold score never proves cancer is absent.""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
C.NOTEBOOKS_DIR.mkdir(exist_ok=True)
ExecutePreprocessor(timeout=900, kernel_name="python3", resources={"metadata": {"path": str(C.NOTEBOOKS_DIR)}}).preprocess(nb, {"metadata": {"path": str(C.NOTEBOOKS_DIR)}})
nbf.write(nb, C.NOTEBOOKS_DIR / "Model_Notebook.ipynb")
print("notebook executed and saved")
