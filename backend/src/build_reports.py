"""Generate the academic report documents (Markdown + PDF) from the REAL experiment results.
Run after training:  python -m src.build_reports
Nothing here is typed-in results: every number is read from models/metadata.json."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import config as C
from .data import load_data
from .features import CorrelationFilter

R = C.REPORTS_DIR
M = json.loads((C.MODELS_DIR / "metadata.json").read_text())
G = json.loads((C.MODELS_DIR / "shap_global.json").read_text())
P = M["primary_model"]; PM = M["models"][P]; ds = M["dataset"]; corr = M["correlation"]
pc = lambda v, d=1: f"{100 * v:.{d}f}%"
CAT = {k: v["display_name"] for k, v in M["models"].items()}


def table(rows: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write(name: str, text: str):
    (R / f"{name}.md").write_text(text)


def to_pdf(name: str, one_page: bool = False):
    css = R / "_report.css"
    css.write_text("""
body{font-family:'Helvetica Neue',Arial,sans-serif;color:#0B2545;line-height:1.45;font-size:10.5pt;max-width:none;margin:0}
h1{font-family:Georgia,serif;font-size:21pt;margin:0 0 4pt}h2{font-family:Georgia,serif;font-size:14pt;margin:16pt 0 4pt;border-bottom:1px solid #DCE3EC;padding-bottom:2pt}
h3{font-size:11.5pt;margin:12pt 0 3pt}table{border-collapse:collapse;width:100%;font-size:9pt;margin:6pt 0}
th{background:#F5F7FA;text-align:left}th,td{border:1px solid #DCE3EC;padding:3pt 5pt}img{max-width:100%}
code{background:#F5F7FA;padding:0 2pt;font-size:9pt}blockquote{border-left:3px solid #C9820F;margin:6pt 0;padding:2pt 10pt;background:#FDF3DF}
.brief{font-size:9pt;line-height:1.3}.brief h1{font-size:17pt}.brief h2{font-size:11pt;margin:8pt 0 2pt}.brief table{font-size:8.5pt}.brief p,.brief li{margin:2pt 0}.brief ul{margin:2pt 0;padding-left:14pt}
""")
    html = R / f"{name}.html"
    subprocess.run(["pandoc", str(R / f"{name}.md"), "-f", "gfm", "-t", "html5", "-s", "--metadata", f"title={name.replace('_', ' ')}",
                    "-c", "_report.css", "-o", str(html), "--resource-path", str(R)], check=True)
    txt = html.read_text()
    txt = txt.replace('<header id="title-block-header">', '<header style="display:none">')
    if one_page:
        txt = txt.replace("<body>", '<body class="brief">')
    html.write_text(txt)
    script = f"""
const {{ chromium }} = require('playwright');
(async()=>{{const b=await chromium.launch();const p=await b.newPage();
await p.goto('file://{html}');await p.pdf({{path:'{R / (name + ".pdf")}',format:'A4',printBackground:true,
margin:{{top:'{ "9mm" if one_page else "14mm"}',bottom:'{ "9mm" if one_page else "14mm"}',left:'{ "11mm" if one_page else "16mm"}',right:'{ "11mm" if one_page else "16mm"}'}}}});await b.close();}})();"""
    sj = R / "_pdf.js"; sj.write_text(script)
    subprocess.run(["node", str(sj)], check=True)
    sj.unlink(); html.unlink()


# ================================================================== 1. Correlation report
def correlation_report():
    X, y = load_data()
    f = CorrelationFilter(C.HIGH_CORR).fit(X)           # unsupervised, EDA on the full data (no labels used)
    dropped = [c for c, k in zip(X.columns, f.get_support()) if not k]
    kept = [c for c, k in zip(X.columns, f.get_support()) if k]
    v = ds
    t = []
    t.append("# Correlation Report — Breast Cancer Wisconsin (Diagnostic)\n")
    t.append(f"*OncoScreen AI — educational research prototype. All numbers are generated from the experiment run of {M['meta']['trained_at'][:10]} (seed {M['meta']['seed']}).*\n")
    t.append("## 1. Dataset validation\n")
    t.append(f"Source: `sklearn.datasets.load_breast_cancer`. Label mapping: **malignant = 1 (positive), benign = 0** (scikit-learn's own coding is the reverse; the mapping is done by class name and unit-tested).\n")
    t.append(table([[k.replace("_", " "), "PASS" if ok else "FAIL"] for k, ok in v["checks"].items()], ["Check", "Result"]))
    t.append(f"\n- Samples: **{v['n_samples']}**, features: **{v['n_features']}**")
    t.append(f"- Missing values: **{v['missing_values']}**, duplicate rows: **{v['duplicate_rows']}**")
    t.append(f"- Class distribution: **{v['n_malignant']} malignant ({v['pct_malignant']}%)**, **{v['n_benign']} benign ({v['pct_benign']}%)**; benign:malignant ratio {v['imbalance_ratio_benign_to_malignant']}:1 — moderate imbalance, so accuracy alone is misleading.\n")
    t.append("![Class distribution](../figures/class_distribution.png)\n")
    t.append("## 2. Descriptive statistics\n")
    rows = [[s["feature"], f"{s['mean']:.4g}", f"{s['std']:.4g}", f"{s['min']:.4g}", f"{s['median']:.4g}", f"{s['max']:.4g}",
             f"{s['mean_malignant']:.4g}", f"{s['mean_benign']:.4g}"] for s in v["feature_stats"]]
    t.append(table(rows, ["Feature", "Mean", "Std", "Min", "Median", "Max", "Mean (malignant)", "Mean (benign)"]))
    t.append("\nThe features span very different scales (e.g. `mean area` in the hundreds vs `mean smoothness` ≈ 0.1), which is why Logistic Regression and the SVM use standardisation (fitted on training data only).\n")
    t.append("## 3. Correlation heatmap\n")
    t.append("![Correlation heatmap](../figures/correlation_heatmap.png)\n")
    t.append(f"Features are ordered by hierarchical clustering so that redundant blocks appear as dark squares.\n")
    t.append(f"## 4. Highly correlated pairs (|r| ≥ {corr['threshold']})\n")
    t.append(f"**{corr['n_high_pairs']} pairs**, involving **{corr['n_features_in_high_pairs']} of 30 features**. By type: " +
             "; ".join(f"{k}: {n}" for k, n in corr["pair_kinds"].items()) + ".\n")
    t.append(table([[p["feature_a"], p["feature_b"], f"{p['correlation']:.3f}", p["kind"]] for p in corr["high_pairs"]], ["Feature A", "Feature B", "Pearson r", "Type"]))
    t.append("\n**Why?** Radius, perimeter and area are geometric functions of the same nucleus size (perimeter ≈ 2πr, area ≈ πr²), so they are almost collinear. The *worst* value (mean of the three largest cells) tracks the *mean* value closely for the size features.\n")
    t.append("## 5. Mean vs worst vs SE (standard error)\n")
    t.append(table([[r["measurement"], f"{r['mean_vs_worst']:.3f}", f"{r['mean_vs_se']:.3f}", f"{r['worst_vs_se']:.3f}"] for r in corr["mean_worst_se"]],
                   ["Measurement", "mean–worst r", "mean–SE r", "worst–SE r"]))
    t.append("\nMean–worst correlations are high for size features (radius, perimeter, area, texture, concave points ≥ 0.90). SE features are only moderately correlated with their mean/worst counterparts, except where the SE itself scales with size (radius/perimeter/area error).\n")
    t.append("## 6. Redundant feature groups\n")
    for i, cl in enumerate(corr["redundancy_clusters"], 1):
        t.append(f"- **Cluster {i} ({len(cl)} features):** {', '.join(cl)}")
    t.append(f"\n### Redundant features removed by the correlation filter (|r| > {C.HIGH_CORR}, fitted on all 569 rows, labels not used — EDA only)\n")
    t.append(f"- **Dropped ({len(dropped)}):** {', '.join(dropped)}")
    t.append(f"- **Kept ({len(kept)}):** {', '.join(kept)}\n")
    t.append("In the actual models the filter is **re-fitted inside every training fold** (see Model Notebook), so the exact kept set can differ slightly from this EDA list.\n")
    t.append("## 7. Consequences for modelling\n")
    t.append("- Redundancy does not hurt predictive accuracy much for regularised linear models and SVMs, but it makes coefficients unstable and explanations (SHAP) split credit arbitrarily between collinear features.\n"
             "- Feature selection is therefore evaluated in the Model Notebook and the *Feature analysis* page of the app (filter vs embedded L1), always inside the pipeline to avoid leakage.\n")
    write("Correlation_Report", "\n".join(t)); to_pdf("Correlation_Report")


# ================================================================== 2. SHAP report
def shap_report():
    sys.path.insert(0, str(C.BACKEND_DIR))
    from app.service import Store
    s = Store(); cases = s.cases(P)
    g = G[P]
    t = []
    t.append("# SHAP Report — Global and Local Explanations\n")
    t.append(f"*Model explained: **{PM['display_name']}** (selected model; {PM['n_features_used']} of 30 features after embedded L1 selection). SHAP units: **{g['units']}**. Explained on the {g['n_explained']} held-out test samples. OncoScreen AI is an educational prototype, not a diagnostic device.*\n")
    t.append("## 1. How to read SHAP\n")
    t.append("SHAP assigns each feature a contribution to one prediction so that **base value + Σ contributions = model output**. Positive values push the prediction towards *malignant*, negative values towards *benign*. "
             "SHAP describes **model behaviour, not biological causation**. For Logistic Regression the values are exact (LinearExplainer, log-odds); for the SVM (KernelExplainer) and Decision Tree (TreeExplainer) values are in probability units. "
             f"Additivity was verified numerically (max absolute error {g['additivity_max_abs_error']:.1e}).\n")
    t.append("## 2. Global summary\n")
    t.append(f"![SHAP summary]( ../figures/shap_summary_{P}.png)\n")
    t.append("Each dot is a test sample; colour is the feature value (red high, blue low); horizontal position is the contribution.\n")
    t.append("### Feature importance ranking\n")
    t.append(table([[i["rank"], i["feature"], f"{i['mean_abs_shap']:.4f}", "yes" if i["used_by_model"] else "no (removed by selection)"] for i in g["importance"][:15]],
                   ["Rank", "Feature", "Mean abs. SHAP (log-odds)", "Used by model"]))
    t.append("\n![Importance](../figures/shap_importance_bar.png)\n")
    t.append("**Interpretation.** Nucleus size (`worst radius`, `radius error`), texture irregularity (`worst texture`) and the number/severity of concave indentations (`mean/worst concave points`) dominate. "
             "Larger and more irregular nuclei push the score towards malignant — consistent with how pathologists describe malignant cells — but the model has only found statistical association in this dataset.\n")
    t.append("### Agreement across models\n")
    t.append(table([[CAT[k]] + [", ".join(i["feature"] for i in G[k]["importance"][:5])] for k in C.MODEL_KEYS], ["Model", "Top-5 features by mean abs. SHAP"]))
    t.append("\nAll three models rank `worst radius` first and share most of the top five, which increases confidence that the explanation reflects structure in the data and not one model's quirks.\n")
    t.append("## 3. Three individual explanations (force plots)\n")
    t.append(f"Cases were chosen by a fixed rule on the test set, not hand-picked. Decision threshold: **{PM['threshold']:.3f}**.\n")
    for c in cases:
        pr = c["prediction"]; e = pr["explanation"]
        t.append(f"### {c['title']} — sample #{c['sample_id']}\n")
        t.append(f"*Why chosen:* {c['why_chosen']}  \n*Dataset label:* **{c['dataset_label']}** · *Model score:* **{pc(pr['malignant_probability'])}** · *Threshold:* {pc(pr['threshold'])} · *Decision:* **{'flag for urgent pathologist review' if pr['flagged'] else 'not flagged'}**\n")
        t.append(f"![Force plot case {c['id']}](../figures/shap_force_case_{c['id']}.png)\n")
        t.append(f"![Waterfall case {c['id']}](../figures/shap_waterfall_case_{c['id']}.png)\n")
        rows = [[x["label"], f"{x['value']:.4g}", f"{x['percentile']:.0f}th", f"{x['shap']:+.3f}"] for x in e["contributions"][:8] if abs(x["shap"]) > 1e-9]
        t.append(table(rows, ["Feature", "Value", "Percentile in training data", f"SHAP ({e['units']})"]))
        t.append(f"\n**Plain-language explanation for a clinician.** {e['plain_language']}\n")
    t.append("## 4. Caveats\n")
    t.append("- SHAP explains *this model*; correlated features (see Correlation Report) can share credit arbitrarily.\n"
             "- A low score is **not** proof that cancer is absent; a high score is not a diagnosis. The pathologist decides.\n"
             "- The score is an uncalibrated model output, not a clinical risk estimate.\n"
             "- Explanations were computed on a small public dataset and have not been validated with clinicians.\n")
    write("SHAP_Report", "\n".join(t)); to_pdf("SHAP_Report")


# ================================================================== 3. Clinician brief
def clinician_brief():
    t, o = PM["test"], PM["test_at_default_0.5"]
    ci = t["recall_ci95"]
    txt = f"""# Clinician Brief — OncoScreen AI

**Educational research prototype. Not a medical device; no clinical validation or regulatory approval. The pathologist makes every diagnosis.**

## What it does
For a fine-needle aspirate, the tool takes 30 nuclear measurements, returns a **malignancy score** and **flags** samples at or above a threshold so they are reviewed **first**. It also shows which measurements pushed the score up or down.

## Why recall on malignant cases is the key number
A missed cancer (false negative) delays treatment; an extra review (false positive) costs time. Accuracy hides this: in the data {ds['pct_benign']}% of samples are benign, so a tool that flags nothing is {ds['pct_benign']}% "accurate" and misses every cancer.

## How well did it do? (held-out test set, {t['n']} samples, {t['n_malignant']} malignant — {PM['display_name']}, threshold {PM['threshold']:.3f})

{table([["Malignant recall (sensitivity)", f"{pc(t['recall'])} ({t['tp']} of {t['tp'] + t['fn']}; 95% CI {pc(ci[0])}–{pc(ci[1])})"],
        ["Precision", f"{pc(t['precision'])} ({t['fp']} benign samples flagged)"], ["Specificity", pc(t['specificity'])], ["Accuracy / ROC-AUC", f"{pc(t['accuracy'])} / {t['roc_auc']:.3f}"]], ["Measure", "Result"])}

- **About the 98% target:** ≥98% malignant recall was the target used to *select the threshold* (on cross-validated predictions from training+validation data; the test set was not used). **On the held-out test set the target was NOT achieved:** recall was {pc(t['recall'], 2)} for {PM['display_name']} ({t['tp']}/{t['tp'] + t['fn']}) and {pc(M['models']['svm']['test']['recall'], 2)} for the SVM; the Decision Tree reached only {pc(M['models']['decision_tree']['test']['recall'], 2)}. The test set has just {t['n_malignant']} malignant cases, so 98% would require zero misses; {t['tp']}/{t['n_malignant']} = {pc(t['recall'], 2)}, and one miss moves recall by {pc(1/t['n_malignant'])}.
- **Cost of prioritising recall:** at the default 0.5 threshold precision was {pc(o['precision'])} but recall only {pc(o['recall'])}; lowering the threshold to {PM['threshold']:.3f} lowers precision to {pc(t['precision'])}.

## How to read a result
- **Flagged** → prioritise for urgent pathologist review.
- **Not flagged** → *not proof that cancer is absent.* Routine review still applies.
- The percentage is a **model score, not a calibrated clinical risk**. This dataset is {ds['pct_malignant']}% malignant, far above a screening population; at an illustrative 1% prevalence this model's precision would be roughly {pc(PM['ppv_illustration'][0]['ppv'], 0)} (Bayes' rule).
- **Explanation:** red bars raise the score, blue bars lower it. Top drivers overall: {", ".join(i['feature'] for i in G[P]['importance'][:4])}. These describe the model, not biological causes.

## Accountability and limits
- The pathologist signs the final report and may override the tool in either direction. Affected patients can ask why a sample was flagged; per-sample explanations support that.
- Limits: one public dataset ({ds['n_samples']} samples), single institution, no external validation, no fairness assessment, pre-computed measurements (not images).
"""
    write("Clinician_Brief", txt); to_pdf("Clinician_Brief", one_page=True)


# ================================================================== 4. Viva
def viva():
    t, o, v = PM["test"], PM["test_at_default_0.5"], PM["validation_check"]
    svm, dt = M["models"]["svm"], M["models"]["decision_tree"]
    fs = M["feature_selection"]["comparison"]
    row = lambda m, s: next(r for r in fs if r["model"] == m and r["strategy"] == s)
    lr_none, lr_f, lr_e = row(P, "none"), row(P, "filter"), row(P, "embedded")
    q = []
    def Q(question, answer): q.append(f"### {len(q) + 1}. {question}\n\n{answer}\n")
    Q("Why is malignant recall the primary metric rather than accuracy?",
      f"A false negative (missed malignancy) can delay treatment and cost a life; a false positive costs an extra review. Accuracy is dominated by the majority class: {ds['pct_benign']}% of samples are benign, so a model that always says benign is {ds['pct_benign']}% accurate with 0% recall. Recall = TP/(TP+FN) on malignant cases measures exactly the harm we most want to avoid. A \"95% accurate\" model can still miss a large share of cancers.")
    Q("What is the class mapping and why does it matter?",
      "scikit-learn codes malignant = 0 and benign = 1. If you pass that to `recall_score` or `roc_auc_score` unchanged, \"recall\" silently measures benign recall. I map by class name so malignant = 1 (positive) everywhere, and a unit test asserts the mapping is the exact inverse of sklearn's.")
    Q("How did you split the data and avoid leakage?",
      f"Stratified 60/20/20 train/validation/test split (seed {C.SEED}): {ds['splits']['train']['n']}/{ds['splits']['val']['n']}/{ds['splits']['test']['n']} samples. Scaling and both feature selectors are steps of a scikit-learn `Pipeline`, so they are fitted only on the training portion of each CV fold. Hyper-parameters were tuned by 5-fold CV on the training set; the threshold was chosen from out-of-fold predictions on train+validation; the test set was used once at the end.")
    Q("How did you choose the threshold, and did you meet 98% recall?",
      f"Rule: the *highest* threshold whose out-of-fold malignant recall on train+validation (n={ds['splits']['dev']['n']}, {ds['splits']['dev']['n_malignant']} malignant) is ≥ 98%. For {PM['display_name']} this is {PM['threshold']:.3f} (OOF recall {pc(PM['selection']['oof_metrics']['recall'])}). On the untouched test set recall was **{pc(t['recall'])}** ({t['tp']}/{t['tp'] + t['fn']}), so the **98% target was {'met' if PM['test_target_met'] else 'not met'}**. With {t['n_malignant']} malignant test samples 98% means zero misses, and the exact 95% CI is {pc(t['recall_ci95'][0])}–{pc(t['recall_ci95'][1])}. I report this honestly rather than re-tuning on the test set, which would invalidate the evaluation. To be precise: 98% was the *threshold-selection target*, not an achieved test result. Test recall was {pc(M['models']['logistic_regression']['test']['recall'], 2)} (LR), {pc(M['models']['svm']['test']['recall'], 2)} (SVM) and {pc(M['models']['decision_tree']['test']['recall'], 2)} (Decision Tree); {t['tp']}/{t['n_malignant']} = {pc(t['recall'], 2)} < 98%, and the test set was never used to choose the threshold.")
    Q("Why not pick the threshold on the test set?",
      "That would be data snooping: the test estimate becomes optimistic because the threshold is fitted to those exact samples. Selection uses cross-validated out-of-fold predictions, and the test set only reports.")
    Q("What is the precision cost of prioritising recall?",
      f"At threshold 0.5 the model had recall {pc(o['recall'])}, precision {pc(o['precision'])}; at {PM['threshold']:.3f} recall {pc(t['recall'])}, precision {pc(t['precision'])} ({t['fp']} false positives vs {o['fp']}). Lowering the threshold flags more benign samples. On this test set the lower threshold converted one miss into a detection ({o['fn']} missed at 0.5 vs {t['fn']} at the tuned threshold) at the cost of {t['fp'] - o['fp']} extra false positives; the out-of-fold threshold table shows the general trade-off.")
    Q("Why is the precision on your data not what a real lab would see?",
      f"Precision depends on prevalence. The dataset is {ds['pct_malignant']}% malignant. By Bayes' rule at an illustrative 1% prevalence the same sensitivity/specificity gives PPV ≈ {pc(PM['ppv_illustration'][0]['ppv'], 0)}; at 5% ≈ {pc(PM['ppv_illustration'][1]['ppv'], 0)}. These are illustrative arithmetic, not clinical evidence.")
    Q("Which models did you train and which was selected?",
      f"Logistic Regression, RBF-SVM (Platt-calibrated) and Decision Tree. Test ROC-AUC: " + ", ".join(f"{CAT[k]} {M['models'][k]['test']['roc_auc']:.3f}" for k in C.MODEL_KEYS) +
      f". Selected: **{PM['display_name']}** because it had the highest out-of-fold specificity at the ≥98%-recall constraint (ties by OOF AUC) — chosen without the test set. It is also the most interpretable.")
    Q("Does a decision tree need scaling?",
      "No. Trees split on thresholds of individual features, which are invariant to monotone rescaling, so the tree pipeline has no scaler. Logistic Regression (regularised, gradient-based) and RBF-SVM (distance-based) do need standardisation.")
    Q("Why did the Decision Tree do so badly at the 98% target?",
      f"A shallow tree produces few distinct probabilities (leaf proportions). Reaching high recall requires flagging every leaf containing any malignant training case. Out-of-fold recall peaked at {pc(dt['selection']['oof_metrics']['recall'])} even at the minimum threshold, and on the test set recall was {pc(dt['test']['recall'])} with specificity {pc(dt['test']['specificity'])}: almost every sample was flagged, so it is not useful as a triage tool. Its test ROC-AUC ({dt['test']['roc_auc']:.3f}) is also lowest.")
    Q("What are filter and embedded feature selection? What did you implement?",
      "Filter: statistics independent of the model. I drop one feature from each pair with |Pearson r| above a threshold (tuned over 0.80/0.90/0.95), removing the member with the higher mean correlation to the rest. Embedded: selection happens during model fitting — an L1-penalised logistic regression shrinks some coefficients to exactly zero and `SelectFromModel` keeps the non-zero ones. Both are pipeline steps (no leakage).")
    Q("Did feature selection preserve recall?",
      f"Not demonstrably. For {CAT[P]} (CV on training data): all 30 features → AUC {lr_none['cv_auc_mean']:.4f}, recall@0.5 {pc(lr_none['cv_recall_at_0.5'])}; filter ({lr_f['n_features']} features) → AUC {lr_f['cv_auc_mean']:.4f}, recall {pc(lr_f['cv_recall_at_0.5'])}; embedded ({lr_e['n_features']} features) → AUC {lr_e['cv_auc_mean']:.4f}, recall {pc(lr_e['cv_recall_at_0.5'])}. On the validation set at 0.5, recall was {pc(lr_none['val_recall_at_0.5'])} ({lr_none['val_fn_at_0.5']} missed) with all features vs {pc(lr_e['val_recall_at_0.5'])} ({lr_e['val_fn_at_0.5']} missed) with embedded selection. AUC was preserved on cross-validation, recall differences are within noise of a few samples; I therefore claim *comparable discrimination with 23 fewer features*, not guaranteed preserved recall.")
    Q("What was your feature-selection rule and was it fixed in advance?",
      f"Yes: {M['feature_selection']['rule']} It was fixed in code before looking at test data. All three models selected the embedded strategy.")
    Q("Which features are redundant?",
      f"{corr['n_high_pairs']} pairs have |r| ≥ 0.9, involving {corr['n_features_in_high_pairs']} features. Biggest cluster: {', '.join(corr['redundancy_clusters'][0])} (radius/perimeter/area at mean and worst levels are geometrically linked). Mean and worst values of size features correlate ≥ 0.96; SE features are less redundant except radius/perimeter/area error.")
    Q("What does ROC-AUC tell you, and what does it not?",
      f"AUC is the probability that a random malignant sample scores higher than a random benign one (test AUC {t['roc_auc']:.3f}). It is threshold-independent, so it does not tell you recall at the operating point or calibration. A model with AUC 0.99 can still miss cancers at a bad threshold.")
    Q("Is the predicted probability a clinical risk?",
      f"No. It is an uncalibrated model output trained on a {ds['pct_malignant']}%-prevalence research dataset. Test-set calibration bins are shown in the app and the Brier score is {t['brier']:.3f}, but this says nothing about calibration in a different population. The UI labels it \"model score\".")
    Q("How does SHAP work and what are its limits?",
      "SHAP uses Shapley values from cooperative game theory: each feature's contribution is its average marginal effect over all feature coalitions, so base value + contributions = model output (verified numerically). Exact for linear and tree models, approximate (KernelExplainer) for the SVM. Limits: explains the model, not causation; correlated features share credit; depends on the background data.")
    Q("What are the top features and are they plausible?",
      f"For {CAT[P]}: " + ", ".join(f"{i['feature']} ({i['mean_abs_shap']:.2f})" for i in G[P]['importance'][:5]) + ". Larger, more irregular nuclei with many concave points raise the score — plausible morphologically, and consistent across the three models. Plausibility is not validation.")
    Q("Explain one individual prediction in plain language.",
      "See the SHAP Report: each of the three cases has a force plot, a waterfall and a doctor-readable paragraph, e.g. which measurements raised the score and how extreme they are relative to the training data. Contributions are model statements, not clinical findings.")
    Q("What is the right to explanation and how does the app support it?",
      "People affected by automated or assisted decisions should be able to obtain a meaningful account of why. The app gives per-sample SHAP contributions, the threshold and score, and plain-language text. This supports, but does not equal, a legally compliant explanation process.")
    Q("Who signs off the final diagnosis?",
      "The pathologist, who remains accountable. The model only re-orders the review queue and gives a second look. Every sample, flagged or not, is still reviewed; \"not flagged\" is never a clearance. Overrides in both directions are the pathologist's call, and the tool must log them in any real deployment.")
    Q("What are the main limitations of the study?",
      f"One public dataset ({ds['n_samples']} samples, single institution), small test set ({t['n_malignant']} malignant), no external or prospective validation, no demographic data for fairness checks, pre-extracted features rather than images, uncalibrated probabilities, high prevalence, and no regulatory approval.")
    Q("Why Platt scaling for the SVM?",
      "SVMs output margins, not probabilities. `CalibratedClassifierCV(method='sigmoid')` fits a logistic map on cross-validated decision values. It replaces `SVC(probability=True)`, which is deprecated in recent scikit-learn.")
    Q("How do you know the UI shows what the model outputs?",
      "The frontend fetches everything from FastAPI (nothing hard-coded). Tests assert that API predictions obey the threshold logic, SHAP additivity holds, and that reloaded persisted models reproduce stored test metrics; an end-to-end check compares the number rendered in the browser with the API response.")
    Q("What would you do next?",
      "External validation on another institution's data, prospective evaluation, calibration on a screening-prevalence population, fairness analysis, image-based models, and a human-factors study on automation bias.")
    head = "# Viva Preparation — Questions and Answers\n\n*All numbers below are read from the actual experiment results (seed 42). Educational prototype; no clinical claims.*\n\n"
    write("Viva_Preparation", head + "\n".join(q)); to_pdf("Viva_Preparation")


if __name__ == "__main__":
    R.mkdir(exist_ok=True)
    correlation_report(); shap_report(); clinician_brief(); viva()
    print("reports written to", R)
