# Correlation Report — Breast Cancer Wisconsin (Diagnostic)

*OncoScreen AI — educational research prototype. All numbers are generated from the experiment run of 2026-12-06 (seed 42).*

## 1. Dataset validation

Source: `sklearn.datasets.load_breast_cancer`. Label mapping: **malignant = 1 (positive), benign = 0** (scikit-learn's own coding is the reverse; the mapping is done by class name and unit-tested).

| Check | Result |
|---|---|
| shape matches expected | PASS |
| malignant count matches expected | PASS |
| benign count matches expected | PASS |
| no missing values | PASS |
| no duplicate rows | PASS |
| all features numeric | PASS |
| all features non negative | PASS |

- Samples: **569**, features: **30**
- Missing values: **0**, duplicate rows: **0**
- Class distribution: **212 malignant (37.26%)**, **357 benign (62.74%)**; benign:malignant ratio 1.684:1 — moderate imbalance, so accuracy alone is misleading.

![Class distribution](../figures/class_distribution.png)

## 2. Descriptive statistics

| Feature | Mean | Std | Min | Median | Max | Mean (malignant) | Mean (benign) |
|---|---|---|---|---|---|---|---|
| mean radius | 14.13 | 3.524 | 6.981 | 13.37 | 28.11 | 17.46 | 12.15 |
| mean texture | 19.29 | 4.301 | 9.71 | 18.84 | 39.28 | 21.6 | 17.91 |
| mean perimeter | 91.97 | 24.3 | 43.79 | 86.24 | 188.5 | 115.4 | 78.08 |
| mean area | 654.9 | 351.9 | 143.5 | 551.1 | 2501 | 978.4 | 462.8 |
| mean smoothness | 0.09636 | 0.01406 | 0.05263 | 0.09587 | 0.1634 | 0.1029 | 0.09248 |
| mean compactness | 0.1043 | 0.05281 | 0.01938 | 0.09263 | 0.3454 | 0.1452 | 0.08008 |
| mean concavity | 0.0888 | 0.07972 | 0 | 0.06154 | 0.4268 | 0.1608 | 0.04606 |
| mean concave points | 0.04892 | 0.0388 | 0 | 0.0335 | 0.2012 | 0.08799 | 0.02572 |
| mean symmetry | 0.1812 | 0.02741 | 0.106 | 0.1792 | 0.304 | 0.1929 | 0.1742 |
| mean fractal dimension | 0.0628 | 0.00706 | 0.04996 | 0.06154 | 0.09744 | 0.06268 | 0.06287 |
| radius error | 0.4052 | 0.2773 | 0.1115 | 0.3242 | 2.873 | 0.6091 | 0.2841 |
| texture error | 1.217 | 0.5516 | 0.3602 | 1.108 | 4.885 | 1.211 | 1.22 |
| perimeter error | 2.866 | 2.022 | 0.757 | 2.287 | 21.98 | 4.324 | 2 |
| area error | 40.34 | 45.49 | 6.802 | 24.53 | 542.2 | 72.67 | 21.14 |
| smoothness error | 0.007041 | 0.003003 | 0.001713 | 0.00638 | 0.03113 | 0.00678 | 0.007196 |
| compactness error | 0.02548 | 0.01791 | 0.002252 | 0.02045 | 0.1354 | 0.03228 | 0.02144 |
| concavity error | 0.03189 | 0.03019 | 0 | 0.02589 | 0.396 | 0.04182 | 0.026 |
| concave points error | 0.0118 | 0.00617 | 0 | 0.01093 | 0.05279 | 0.01506 | 0.009858 |
| symmetry error | 0.02054 | 0.008266 | 0.007882 | 0.01873 | 0.07895 | 0.02047 | 0.02058 |
| fractal dimension error | 0.003795 | 0.002646 | 0.0008948 | 0.003187 | 0.02984 | 0.004062 | 0.003636 |
| worst radius | 16.27 | 4.833 | 7.93 | 14.97 | 36.04 | 21.13 | 13.38 |
| worst texture | 25.68 | 6.146 | 12.02 | 25.41 | 49.54 | 29.32 | 23.52 |
| worst perimeter | 107.3 | 33.6 | 50.41 | 97.66 | 251.2 | 141.4 | 87.01 |
| worst area | 880.6 | 569.4 | 185.2 | 686.5 | 4254 | 1422 | 558.9 |
| worst smoothness | 0.1324 | 0.02283 | 0.07117 | 0.1313 | 0.2226 | 0.1448 | 0.125 |
| worst compactness | 0.2543 | 0.1573 | 0.02729 | 0.2119 | 1.058 | 0.3748 | 0.1827 |
| worst concavity | 0.2722 | 0.2086 | 0 | 0.2267 | 1.252 | 0.4506 | 0.1662 |
| worst concave points | 0.1146 | 0.06573 | 0 | 0.09993 | 0.291 | 0.1822 | 0.07444 |
| worst symmetry | 0.2901 | 0.06187 | 0.1565 | 0.2822 | 0.6638 | 0.3235 | 0.2702 |
| worst fractal dimension | 0.08395 | 0.01806 | 0.05504 | 0.08004 | 0.2075 | 0.09153 | 0.07944 |

The features span very different scales (e.g. `mean area` in the hundreds vs `mean smoothness` ≈ 0.1), which is why Logistic Regression and the SVM use standardisation (fitted on training data only).

## 3. Correlation heatmap

![Correlation heatmap](../figures/correlation_heatmap.png)

Features are ordered by hierarchical clustering so that redundant blocks appear as dark squares.

## 4. Highly correlated pairs (|r| ≥ 0.9)

**21 pairs**, involving **14 of 30 features**. By type: geometric size (radius / perimeter / area): 15; same measurement (mean / SE / worst): 5; related measurements: 1.

| Feature A | Feature B | Pearson r | Type |
|---|---|---|---|
| mean radius | mean perimeter | 0.998 | geometric size (radius / perimeter / area) |
| worst radius | worst perimeter | 0.994 | geometric size (radius / perimeter / area) |
| mean radius | mean area | 0.987 | geometric size (radius / perimeter / area) |
| mean perimeter | mean area | 0.987 | geometric size (radius / perimeter / area) |
| worst radius | worst area | 0.984 | geometric size (radius / perimeter / area) |
| worst perimeter | worst area | 0.978 | geometric size (radius / perimeter / area) |
| radius error | perimeter error | 0.973 | geometric size (radius / perimeter / area) |
| mean perimeter | worst perimeter | 0.970 | same measurement (mean / SE / worst) |
| mean radius | worst radius | 0.970 | same measurement (mean / SE / worst) |
| mean perimeter | worst radius | 0.970 | geometric size (radius / perimeter / area) |
| mean radius | worst perimeter | 0.965 | geometric size (radius / perimeter / area) |
| mean area | worst radius | 0.963 | geometric size (radius / perimeter / area) |
| mean area | worst area | 0.959 | same measurement (mean / SE / worst) |
| mean area | worst perimeter | 0.959 | geometric size (radius / perimeter / area) |
| radius error | area error | 0.952 | geometric size (radius / perimeter / area) |
| mean perimeter | worst area | 0.942 | geometric size (radius / perimeter / area) |
| mean radius | worst area | 0.941 | geometric size (radius / perimeter / area) |
| perimeter error | area error | 0.938 | geometric size (radius / perimeter / area) |
| mean concavity | mean concave points | 0.921 | related measurements |
| mean texture | worst texture | 0.912 | same measurement (mean / SE / worst) |
| mean concave points | worst concave points | 0.910 | same measurement (mean / SE / worst) |

**Why?** Radius, perimeter and area are geometric functions of the same nucleus size (perimeter ≈ 2πr, area ≈ πr²), so they are almost collinear. The *worst* value (mean of the three largest cells) tracks the *mean* value closely for the size features.

## 5. Mean vs worst vs SE (standard error)

| Measurement | mean–worst r | mean–SE r | worst–SE r |
|---|---|---|---|
| area | 0.959 | 0.800 | 0.811 |
| compactness | 0.866 | 0.739 | 0.679 |
| concave points | 0.910 | 0.616 | 0.602 |
| concavity | 0.884 | 0.691 | 0.663 |
| fractal dimension | 0.767 | 0.688 | 0.591 |
| perimeter | 0.970 | 0.693 | 0.721 |
| radius | 0.970 | 0.679 | 0.715 |
| smoothness | 0.805 | 0.332 | 0.315 |
| symmetry | 0.700 | 0.449 | 0.389 |
| texture | 0.912 | 0.386 | 0.409 |

Mean–worst correlations are high for size features (radius, perimeter, area, texture, concave points ≥ 0.90). SE features are only moderately correlated with their mean/worst counterparts, except where the SE itself scales with size (radius/perimeter/area error).

## 6. Redundant feature groups

- **Cluster 1 (6 features):** mean area, mean perimeter, mean radius, worst area, worst perimeter, worst radius
- **Cluster 2 (3 features):** mean concave points, mean concavity, worst concave points
- **Cluster 3 (3 features):** area error, perimeter error, radius error
- **Cluster 4 (2 features):** mean texture, worst texture

### Redundant features removed by the correlation filter (|r| > 0.9, fitted on all 569 rows, labels not used — EDA only)

- **Dropped (10):** mean radius, mean perimeter, mean concavity, radius error, perimeter error, worst radius, worst texture, worst perimeter, worst area, worst concave points
- **Kept (20):** mean texture, mean area, mean smoothness, mean compactness, mean concave points, mean symmetry, mean fractal dimension, texture error, area error, smoothness error, compactness error, concavity error, concave points error, symmetry error, fractal dimension error, worst smoothness, worst compactness, worst concavity, worst symmetry, worst fractal dimension

In the actual models the filter is **re-fitted inside every training fold** (see Model Notebook), so the exact kept set can differ slightly from this EDA list.

## 7. Consequences for modelling

- Redundancy does not hurt predictive accuracy much for regularised linear models and SVMs, but it makes coefficients unstable and explanations (SHAP) split credit arbitrarily between collinear features.
- Feature selection is therefore evaluated in the Model Notebook and the *Feature analysis* page of the app (filter vs embedded L1), always inside the pipeline to avoid leakage.
