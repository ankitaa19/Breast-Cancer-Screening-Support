# Viva Preparation — Questions and Answers

*All numbers below are read from the actual experiment results (seed 42). Educational prototype; no clinical claims.*

### 1. Why is malignant recall the primary metric rather than accuracy?

A false negative (missed malignancy) can delay treatment and cost a life; a false positive costs an extra review. Accuracy is dominated by the majority class: 62.74% of samples are benign, so a model that always says benign is 62.74% accurate with 0% recall. Recall = TP/(TP+FN) on malignant cases measures exactly the harm we most want to avoid. A "95% accurate" model can still miss a large share of cancers.

### 2. What is the class mapping and why does it matter?

scikit-learn codes malignant = 0 and benign = 1. If you pass that to `recall_score` or `roc_auc_score` unchanged, "recall" silently measures benign recall. I map by class name so malignant = 1 (positive) everywhere, and a unit test asserts the mapping is the exact inverse of sklearn's.

### 3. How did you split the data and avoid leakage?

Stratified 60/20/20 train/validation/test split (seed 42): 341/114/114 samples. Scaling and both feature selectors are steps of a scikit-learn `Pipeline`, so they are fitted only on the training portion of each CV fold. Hyper-parameters were tuned by 5-fold CV on the training set; the threshold was chosen from out-of-fold predictions on train+validation; the test set was used once at the end.

### 4. How did you choose the threshold, and did you meet 98% recall?

Rule: the *highest* threshold whose out-of-fold malignant recall on train+validation (n=455, 170 malignant) is ≥ 98%. For Logistic Regression this is 0.088 (OOF recall 98.2%). On the untouched test set recall was **97.6%** (41/42), so the **98% target was not met**. With 42 malignant test samples 98% means zero misses, and the exact 95% CI is 87.4%–99.9%. I report this honestly rather than re-tuning on the test set, which would invalidate the evaluation. To be precise: 98% was the *threshold-selection target*, not an achieved test result. Test recall was 97.62% (LR), 97.62% (SVM) and 92.86% (Decision Tree); 41/42 = 97.62% < 98%, and the test set was never used to choose the threshold.

### 5. Why not pick the threshold on the test set?

That would be data snooping: the test estimate becomes optimistic because the threshold is fitted to those exact samples. Selection uses cross-validated out-of-fold predictions, and the test set only reports.

### 6. What is the precision cost of prioritising recall?

At threshold 0.5 the model had recall 95.2%, precision 97.6%; at 0.088 recall 97.6%, precision 89.1% (5 false positives vs 1). Lowering the threshold flags more benign samples. On this test set the lower threshold converted one miss into a detection (2 missed at 0.5 vs 1 at the tuned threshold) at the cost of 4 extra false positives; the out-of-fold threshold table shows the general trade-off.

### 7. Why is the precision on your data not what a real lab would see?

Precision depends on prevalence. The dataset is 37.26% malignant. By Bayes' rule at an illustrative 1% prevalence the same sensitivity/specificity gives PPV ≈ 12%; at 5% ≈ 43%. These are illustrative arithmetic, not clinical evidence.

### 8. Which models did you train and which was selected?

Logistic Regression, RBF-SVM (Platt-calibrated) and Decision Tree. Test ROC-AUC: Logistic Regression 0.997, Support Vector Machine (RBF) 0.996, Decision Tree 0.906. Selected: **Logistic Regression** because it had the highest out-of-fold specificity at the ≥98%-recall constraint (ties by OOF AUC) — chosen without the test set. It is also the most interpretable.

### 9. Does a decision tree need scaling?

No. Trees split on thresholds of individual features, which are invariant to monotone rescaling, so the tree pipeline has no scaler. Logistic Regression (regularised, gradient-based) and RBF-SVM (distance-based) do need standardisation.

### 10. Why did the Decision Tree do so badly at the 98% target?

A shallow tree produces few distinct probabilities (leaf proportions). Reaching high recall requires flagging every leaf containing any malignant training case. Out-of-fold recall peaked at 93.5% even at the minimum threshold, and on the test set recall was 92.9% with specificity 4.2%: almost every sample was flagged, so it is not useful as a triage tool. Its test ROC-AUC (0.906) is also lowest.

### 11. What are filter and embedded feature selection? What did you implement?

Filter: statistics independent of the model. I drop one feature from each pair with |Pearson r| above a threshold (tuned over 0.80/0.90/0.95), removing the member with the higher mean correlation to the rest. Embedded: selection happens during model fitting — an L1-penalised logistic regression shrinks some coefficients to exactly zero and `SelectFromModel` keeps the non-zero ones. Both are pipeline steps (no leakage).

### 12. Did feature selection preserve recall?

Not demonstrably. For Logistic Regression (CV on training data): all 30 features → AUC 0.9929, recall@0.5 94.5%; filter (25 features) → AUC 0.9911, recall 94.5%; embedded (6 features) → AUC 0.9933, recall 96.1%. On the validation set at 0.5, recall was 97.7% (1 missed) with all features vs 95.3% (2 missed) with embedded selection. AUC was preserved on cross-validation, recall differences are within noise of a few samples; I therefore claim *comparable discrimination with 23 fewer features*, not guaranteed preserved recall.

### 13. What was your feature-selection rule and was it fixed in advance?

Yes: Fewest features among strategies whose CV ROC-AUC is within 0.005 of the best strategy for that model. It was fixed in code before looking at test data. All three models selected the embedded strategy.

### 14. Which features are redundant?

21 pairs have |r| ≥ 0.9, involving 14 features. Biggest cluster: mean area, mean perimeter, mean radius, worst area, worst perimeter, worst radius (radius/perimeter/area at mean and worst levels are geometrically linked). Mean and worst values of size features correlate ≥ 0.96; SE features are less redundant except radius/perimeter/area error.

### 15. What does ROC-AUC tell you, and what does it not?

AUC is the probability that a random malignant sample scores higher than a random benign one (test AUC 0.997). It is threshold-independent, so it does not tell you recall at the operating point or calibration. A model with AUC 0.99 can still miss cancers at a bad threshold.

### 16. Is the predicted probability a clinical risk?

No. It is an uncalibrated model output trained on a 37.26%-prevalence research dataset. Test-set calibration bins are shown in the app and the Brier score is 0.022, but this says nothing about calibration in a different population. The UI labels it "model score".

### 17. How does SHAP work and what are its limits?

SHAP uses Shapley values from cooperative game theory: each feature's contribution is its average marginal effect over all feature coalitions, so base value + contributions = model output (verified numerically). Exact for linear and tree models, approximate (KernelExplainer) for the SVM. Limits: explains the model, not causation; correlated features share credit; depends on the background data.

### 18. What are the top features and are they plausible?

For Logistic Regression: worst radius (4.39), worst texture (2.12), radius error (1.79), mean concave points (0.86), worst concave points (0.82). Larger, more irregular nuclei with many concave points raise the score — plausible morphologically, and consistent across the three models. Plausibility is not validation.

### 19. Explain one individual prediction in plain language.

See the SHAP Report: each of the three cases has a force plot, a waterfall and a doctor-readable paragraph, e.g. which measurements raised the score and how extreme they are relative to the training data. Contributions are model statements, not clinical findings.

### 20. What is the right to explanation and how does the app support it?

People affected by automated or assisted decisions should be able to obtain a meaningful account of why. The app gives per-sample SHAP contributions, the threshold and score, and plain-language text. This supports, but does not equal, a legally compliant explanation process.

### 21. Who signs off the final diagnosis?

The pathologist, who remains accountable. The model only re-orders the review queue and gives a second look. Every sample, flagged or not, is still reviewed; "not flagged" is never a clearance. Overrides in both directions are the pathologist's call, and the tool must log them in any real deployment.

### 22. What are the main limitations of the study?

One public dataset (569 samples, single institution), small test set (42 malignant), no external or prospective validation, no demographic data for fairness checks, pre-extracted features rather than images, uncalibrated probabilities, high prevalence, and no regulatory approval.

### 23. Why Platt scaling for the SVM?

SVMs output margins, not probabilities. `CalibratedClassifierCV(method='sigmoid')` fits a logistic map on cross-validated decision values. It replaces `SVC(probability=True)`, which is deprecated in recent scikit-learn.

### 24. How do you know the UI shows what the model outputs?

The frontend fetches everything from FastAPI (nothing hard-coded). Tests assert that API predictions obey the threshold logic, SHAP additivity holds, and that reloaded persisted models reproduce stored test metrics; an end-to-end check compares the number rendered in the browser with the API response.

### 25. What would you do next?

External validation on another institution's data, prospective evaluation, calibration on a screening-prevalence population, fairness analysis, image-based models, and a human-factors study on automation bias.
