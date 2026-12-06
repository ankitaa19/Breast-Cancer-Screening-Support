# Demonstration Cases (five real test-split samples)

*Educational prototype. Each row is one sample from the public Breast Cancer Wisconsin (Diagnostic) dataset's held-out test split, scored by the actual `/api/predict` endpoint. These are research-dataset samples, not patients. They were selected by a fixed rule for demonstration; they were not used to tune any threshold. No synthetic inputs were required: 114 test samples are available in the app.*

To reproduce in the app: **Patient screening → Dataset sample → choose the sample ID**.

| Case | Sample ID | Role | Dataset label | Logistic Regression score → decision | Support Vector Machine score → decision | Decision Tree score → decision |
|---|---|---|---|---|---|---|
| A | 34 | clearly flagged malignant | malignant | 100.0% (thr 8.8%) → FLAG | 99.7% (thr 12.0%) → FLAG | 100.0% (thr 0.1%) → FLAG |
| B | 130 | clearly not flagged (benign) | benign | 0.0% (thr 8.8%) → not flagged | 0.1% (thr 12.0%) → not flagged | 1.1% (thr 0.1%) → FLAG |
| C | 410 | borderline / near the threshold | benign | 6.4% (thr 8.8%) → not flagged | 16.0% (thr 12.0%) → FLAG | 1.1% (thr 0.1%) → FLAG |
| D | 73 | false negative: malignant sample not flagged | malignant | 5.4% (thr 8.8%) → not flagged | 7.6% (thr 12.0%) → not flagged | 25.0% (thr 0.1%) → FLAG |
| E | 455 | false positive: benign sample flagged | benign | 74.2% (thr 8.8%) → FLAG | 18.7% (thr 12.0%) → FLAG | 1.1% (thr 0.1%) → FLAG |

Cases D and E show the model's errors on purpose: a *not flagged* result is never proof of absence, and a flag is not a diagnosis.
