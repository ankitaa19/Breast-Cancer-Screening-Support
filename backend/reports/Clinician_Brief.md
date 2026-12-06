# Clinician Brief — OncoScreen AI

**Educational research prototype. Not a medical device; no clinical validation or regulatory approval. The pathologist makes every diagnosis.**

## What it does
For a fine-needle aspirate, the tool takes 30 nuclear measurements, returns a **malignancy score** and **flags** samples at or above a threshold so they are reviewed **first**. It also shows which measurements pushed the score up or down.

## Why recall on malignant cases is the key number
A missed cancer (false negative) delays treatment; an extra review (false positive) costs time. Accuracy hides this: in the data 62.74% of samples are benign, so a tool that flags nothing is 62.74% "accurate" and misses every cancer.

## How well did it do? (held-out test set, 114 samples, 42 malignant — Logistic Regression, threshold 0.088)

| Measure | Result |
|---|---|
| Malignant recall (sensitivity) | 97.6% (41 of 42; 95% CI 87.4%–99.9%) |
| Precision | 89.1% (5 benign samples flagged) |
| Specificity | 93.1% |
| Accuracy / ROC-AUC | 94.7% / 0.997 |

- **About the 98% target:** ≥98% malignant recall was the target used to *select the threshold* (on cross-validated predictions from training+validation data; the test set was not used). **On the held-out test set the target was NOT achieved:** recall was 97.62% for Logistic Regression (41/42) and 97.62% for the SVM; the Decision Tree reached only 92.86%. The test set has just 42 malignant cases, so 98% would require zero misses; 41/42 = 97.62%, and one miss moves recall by 2.4%.
- **Cost of prioritising recall:** at the default 0.5 threshold precision was 97.6% but recall only 95.2%; lowering the threshold to 0.088 lowers precision to 89.1%.

## How to read a result
- **Flagged** → prioritise for urgent pathologist review.
- **Not flagged** → *not proof that cancer is absent.* Routine review still applies.
- The percentage is a **model score, not a calibrated clinical risk**. This dataset is 37.26% malignant, far above a screening population; at an illustrative 1% prevalence this model's precision would be roughly 12% (Bayes' rule).
- **Explanation:** red bars raise the score, blue bars lower it. Top drivers overall: worst radius, worst texture, radius error, mean concave points. These describe the model, not biological causes.

## Accountability and limits
- The pathologist signs the final report and may override the tool in either direction. Affected patients can ask why a sample was flagged; per-sample explanations support that.
- Limits: one public dataset (569 samples), single institution, no external validation, no fairness assessment, pre-computed measurements (not images).
