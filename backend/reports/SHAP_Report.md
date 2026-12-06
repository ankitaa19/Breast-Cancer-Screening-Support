# SHAP Report — Global and Local Explanations

*Model explained: **Logistic Regression** (selected model; 7 of 30 features after embedded L1 selection). SHAP units: **log-odds**. Explained on the 114 held-out test samples. OncoScreen AI is an educational prototype, not a diagnostic device.*

## 1. How to read SHAP

SHAP assigns each feature a contribution to one prediction so that **base value + Σ contributions = model output**. Positive values push the prediction towards *malignant*, negative values towards *benign*. SHAP describes **model behaviour, not biological causation**. For Logistic Regression the values are exact (LinearExplainer, log-odds); for the SVM (KernelExplainer) and Decision Tree (TreeExplainer) values are in probability units. Additivity was verified numerically (max absolute error 3.6e-15).

## 2. Global summary

![SHAP summary]( ../figures/shap_summary_logistic_regression.png)

Each dot is a test sample; colour is the feature value (red high, blue low); horizontal position is the contribution.

### Feature importance ranking

| Rank | Feature | Mean abs. SHAP (log-odds) | Used by model |
|---|---|---|---|
| 1 | worst radius | 4.3899 | yes |
| 2 | worst texture | 2.1154 | yes |
| 3 | radius error | 1.7921 | yes |
| 4 | mean concave points | 0.8648 | yes |
| 5 | worst concave points | 0.8238 | yes |
| 6 | worst smoothness | 0.7627 | yes |
| 7 | worst symmetry | 0.6538 | yes |
| 8 | mean perimeter | 0.0000 | no (removed by selection) |
| 9 | mean concavity | 0.0000 | no (removed by selection) |
| 10 | mean symmetry | 0.0000 | no (removed by selection) |
| 11 | mean fractal dimension | 0.0000 | no (removed by selection) |
| 12 | mean radius | 0.0000 | no (removed by selection) |
| 13 | mean area | 0.0000 | no (removed by selection) |
| 14 | mean smoothness | 0.0000 | no (removed by selection) |
| 15 | mean compactness | 0.0000 | no (removed by selection) |

![Importance](../figures/shap_importance_bar.png)

**Interpretation.** Nucleus size (`worst radius`, `radius error`), texture irregularity (`worst texture`) and the number/severity of concave indentations (`mean/worst concave points`) dominate. Larger and more irregular nuclei push the score towards malignant — consistent with how pathologists describe malignant cells — but the model has only found statistical association in this dataset.

### Agreement across models

| Model | Top-5 features by mean abs. SHAP |
|---|---|
| Logistic Regression | worst radius, worst texture, radius error, mean concave points, worst concave points |
| Support Vector Machine (RBF) | worst radius, worst texture, mean concave points, radius error, worst symmetry |
| Decision Tree | worst radius, worst concave points, worst texture, worst symmetry, mean radius |

All three models rank `worst radius` first and share most of the top five, which increases confidence that the explanation reflects structure in the data and not one model's quirks.

## 3. Three individual explanations (force plots)

Cases were chosen by a fixed rule on the test set, not hand-picked. Decision threshold: **0.088**.

### Case A – clearly flagged malignant — sample #34

*Why chosen:* Test sample with true label malignant, correctly flagged; score closest to the median of such cases.  
*Dataset label:* **malignant** · *Model score:* **100.0%** · *Threshold:* 8.8% · *Decision:* **flag for urgent pathologist review**

![Force plot case A](../figures/shap_force_case_A.png)

![Waterfall case A](../figures/shap_waterfall_case_A.png)

| Feature | Value | Percentile in training data | SHAP (log-odds) |
|---|---|---|---|
| Worst-case radius | 20.21 | 79th | +4.698 |
| Worst-case symmetry | 0.427 | 97th | +2.010 |
| Worst-case concave points | 0.1864 | 84th | +1.127 |
| Average concave points | 0.07752 | 77th | +0.846 |
| Variation in radius | 0.334 | 53th | -0.785 |
| Worst-case smoothness | 0.1446 | 72th | +0.624 |
| Worst-case texture | 27.26 | 62th | +0.550 |

**Plain-language explanation for a clinician.** The model score for malignancy is 100.0%, at or above the review threshold of 8.8%, so this sample is flagged for urgent pathologist review. Features pushing the score towards malignant: worst-case radius (value 20.21, higher than ~79% of training samples); worst-case symmetry (value 0.427, higher than ~97% of training samples); worst-case concave points (value 0.1864, higher than ~84% of training samples). Features pushing the score towards benign: variation in radius (value 0.334, higher than ~53% of training samples). These are statements about how the model weighed the measurements, not about the biological cause of the findings.

### Case B – clearly not flagged (benign) — sample #130

*Why chosen:* Test sample with true label benign, correctly not flagged; score closest to the median of such cases.  
*Dataset label:* **benign** · *Model score:* **0.0%** · *Threshold:* 8.8% · *Decision:* **not flagged**

![Force plot case B](../figures/shap_force_case_B.png)

![Waterfall case B](../figures/shap_waterfall_case_B.png)

| Feature | Value | Percentile in training data | SHAP (log-odds) |
|---|---|---|---|
| Worst-case radius | 13.34 | 31th | -3.667 |
| Worst-case texture | 17.81 | 8th | -3.284 |
| Variation in radius | 0.2005 | 15th | -2.143 |
| Worst-case symmetry | 0.3469 | 85th | +0.823 |
| Average concave points | 0.02882 | 45th | -0.600 |
| Worst-case concave points | 0.08187 | 38th | -0.534 |
| Worst-case smoothness | 0.1427 | 70th | +0.529 |

**Plain-language explanation for a clinician.** The model score for malignancy is 0.0%, below the review threshold of 8.8%, so this sample is not flagged. This does not show that cancer is absent – the pathologist still reviews the slide. Features pushing the score towards malignant: worst-case symmetry (value 0.3469, higher than ~85% of training samples); worst-case smoothness (value 0.1427, higher than ~70% of training samples). Features pushing the score towards benign: worst-case radius (value 13.34, lower than ~69% of training samples); worst-case texture (value 17.81, lower than ~92% of training samples); variation in radius (value 0.2005, lower than ~85% of training samples). These are statements about how the model weighed the measurements, not about the biological cause of the findings.

### Case C – borderline / near the threshold — sample #410

*Why chosen:* Test sample whose score is closest to the decision threshold (hardest call for the model).  
*Dataset label:* **benign** · *Model score:* **6.4%** · *Threshold:* 8.8% · *Decision:* **not flagged**

![Force plot case C](../figures/shap_force_case_C.png)

![Waterfall case C](../figures/shap_waterfall_case_C.png)

| Feature | Value | Percentile in training data | SHAP (log-odds) |
|---|---|---|---|
| Worst-case texture | 36.32 | 96th | +4.226 |
| Worst-case radius | 13.05 | 26th | -4.020 |
| Variation in radius | 0.1916 | 13th | -2.234 |
| Average concave points | 0.021 | 29th | -0.832 |
| Worst-case smoothness | 0.1453 | 74th | +0.659 |
| Worst-case concave points | 0.08698 | 43th | -0.453 |
| Worst-case symmetry | 0.2973 | 62th | +0.088 |

**Plain-language explanation for a clinician.** The model score for malignancy is 6.4%, below the review threshold of 8.8%, so this sample is not flagged. This does not show that cancer is absent – the pathologist still reviews the slide. Features pushing the score towards malignant: worst-case texture (value 36.32, higher than ~96% of training samples); worst-case smoothness (value 0.1453, higher than ~74% of training samples); worst-case symmetry (value 0.2973, higher than ~62% of training samples). Features pushing the score towards benign: worst-case radius (value 13.05, lower than ~74% of training samples); variation in radius (value 0.1916, lower than ~87% of training samples); average concave points (value 0.021, lower than ~71% of training samples). These are statements about how the model weighed the measurements, not about the biological cause of the findings.

## 4. Caveats

- SHAP explains *this model*; correlated features (see Correlation Report) can share credit arbitrarily.
- A low score is **not** proof that cancer is absent; a high score is not a diagnosis. The pathologist decides.
- The score is an uncalibrated model output, not a clinical risk estimate.
- Explanations were computed on a small public dataset and have not been validated with clinicians.
