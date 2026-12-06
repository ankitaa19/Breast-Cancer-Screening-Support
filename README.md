# OncoScreen AI — Breast Cancer Screening Support
**Case Study No. 10 · "When a False Negative Costs a Life" · B.Tech CSE Semester VII (Foundations of AI, ML & DS + ML Model Building)**

An interpretable machine-learning decision-support prototype for fine-needle-aspirate (FNA) screening: it estimates a malignancy score, flags samples for urgent pathologist review, and explains each flag with SHAP.

> **Educational research prototype.** It does not diagnose cancer, has no clinical validation or regulatory approval, and never replaces a pathologist. The percentage it shows is an *uncalibrated model score*, not a clinical risk. A score below the threshold is *not* proof that cancer is absent.

## Headline results (all produced by the code in this repo, seed 42)
Dataset: Breast Cancer Wisconsin (Diagnostic) from `sklearn.datasets.load_breast_cancer` — 569 samples, 30 features, 212 malignant / 357 benign, 0 missing, 0 duplicates. Label mapping: **malignant = 1**, benign = 0.
Split (stratified): train 341 / validation 114 / test 114 (42 malignant in test).

| Model (selection) | Threshold | Test malignant recall | Precision | Specificity | ROC-AUC | Missed |
|---|---|---|---|---|---|---|
| **Logistic Regression** (embedded L1, 7 features) — *selected* | 0.088 | **97.62%** (41/42) | 89.1% | 93.1% | 0.997 | 1 |
| SVM RBF (embedded L1, 7 features) | 0.120 | 97.62% (41/42) | 87.2% | 91.7% | 0.996 | 1 |
| Decision Tree (embedded L1, 6 features) | 0.001 | 92.86% (39/42) | 36.1% | 4.2% | 0.906 | 3 |

### What the 98% recall target means here — and what was achieved
- **98% malignant recall was the threshold-selection target.** The threshold is the highest value whose cross-validated (out-of-fold) recall on train+validation data is ≥ 98%. The test set played no part in choosing it.
- **The 98% target was NOT achieved on the held-out test set.** Final test recall: **97.62%** for Logistic Regression (41/42) and **97.62%** for the SVM (41/42); **92.86%** for the Decision Tree (39/42).
- The test set contains only **42 malignant cases**, so 98% would require zero misses. 41/42 = 97.62% < 98%. One miss moves recall by 2.4 percentage points, and the exact 95% CI for 41/42 is 87.4–99.9%.
- The Decision Tree could not reach 98% recall even in cross-validation (93.5% on train+validation at its lowest threshold, 0.001) and flags almost every sample, so it is unsuitable for triage.
- Results are reported as obtained; the threshold was not re-tuned after seeing test data.

Precision cost: for Logistic Regression, threshold 0.5 gives precision 97.6% / recall 95.2%; threshold 0.088 gives precision 89.1% / recall 97.6%.
Feature selection: 30 → 25 (correlation filter) or 30 → 6–7 (embedded L1) features; cross-validated AUC was preserved (≈0.993), but recall at fixed thresholds differed by a few samples, so recall preservation is **not** claimed (see Feature analysis page and Viva Q12).
SHAP top features (all three models): worst radius, worst texture, concave-points features, radius error.

## Project structure
```
Breast_Cancer_Screening_Support/
├── README.md · requirements.txt · .gitignore
├── scripts/            setup.sh · run_backend.sh · run_frontend.sh
├── backend/
│   ├── src/            ML code only (data, features, models, evaluate, explain, train, figures, report builders)
│   ├── app/            FastAPI service (main, schemas, service) — never trains; loads saved models
│   ├── models/         logistic_regression.joblib · svm.joblib · decision_tree.joblib · metadata.json · shap_global.json
│   ├── data/           dataset CSV copy with split labels
│   ├── figures/        16 PNGs (heatmap, ROC, confusion matrices, SHAP summary/force/waterfall, ...)
│   ├── reports/        Correlation_Report · SHAP_Report · Clinician_Brief · Viva_Preparation (.md + .pdf) · results.json
│   ├── notebooks/      Model_Notebook.ipynb (executed) + .html
│   └── tests/          42 tests (41 backend + 1 UI-vs-API browser test)
└── frontend/           Next.js 15 · React 19 · TypeScript · Tailwind · Recharts · Lucide
    ├── app/            Overview · screening · explainability · models · features · about
    └── components/     charts, UI primitives, shell
```

## Setup (macOS)
Requirements: Python 3.12 (models trained on 3.13; loading and tests verified on 3.12.3) and Node.js 20+ (tested with Node 22). Note: `httpx2` in requirements.txt is intentional: Starlette 1.7's `TestClient` requires it (plain `httpx` only triggers a deprecation warning).
```bash
cd ~/Desktop/Breast_Cancer_Screening_Support
bash scripts/setup.sh          # venv, pip install, (re)trains models if missing, npm install
```
Manual equivalent:
```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
cd frontend && npm install
```
The saved `.joblib` models are tied to scikit-learn 1.9.1 (pinned). If you use a different version the API tells you to retrain: `cd backend && python -m src.train` (≈40 s).

## Run
Terminal 1 — backend (http://127.0.0.1:8000, docs at /docs):
```bash
bash scripts/run_backend.sh
#  or: cd backend && source ../.venv/bin/activate && python -m uvicorn app.main:app --port 8000
```
Terminal 2 — frontend (http://localhost:3000):
```bash
bash scripts/run_frontend.sh          # production build + start   (use "dev" for hot reload)
#  or: cd frontend && npm run build && npm run start
```
The frontend proxies `/api/*` to `http://127.0.0.1:8000` (override with `BACKEND_URL`). Every number, chart and explanation on screen comes from the backend; nothing is hard-coded.

## Regenerate everything
```bash
cd backend
python -m src.train              # models, metadata, figures (seeded; deterministic)
python -m src.build_reports      # Markdown + PDF reports from the real results
python -m src.build_notebook     # executes Model_Notebook.ipynb
python -m pytest -q              # tests
```

## Methodology (what to defend in the viva)
1. **Leakage control:** scaling and both feature selectors are pipeline steps fitted on training folds only.
2. **Split roles:** train = fit + CV tuning; train+validation = out-of-fold threshold selection (5-fold); test = evaluated once.
3. **Threshold rule:** highest threshold whose out-of-fold malignant recall ≥ 98%.
4. **Strategy rule (fixed in code beforehand):** fewest features among strategies within 0.005 CV-AUC of the best.
5. **Model choice:** highest out-of-fold specificity under the recall constraint (not test-based).
6. **Decision tree:** no scaler (scale-invariant). **SVM probabilities:** Platt scaling via `CalibratedClassifierCV`.
7. **SHAP:** exact LinearExplainer (LR, log-odds), TreeExplainer (DT), KernelExplainer (SVM, probability); additivity verified; explains the model, not biology.

## API (FastAPI, `/docs` for interactive docs)
`GET /api/health` · `/api/overview` · `/api/dataset` · `/api/correlation` · `/api/feature-selection` · `/api/models` · `/api/performance?model=` · `/api/comparison` · `/api/roc` · `/api/confusion-matrix` · `/api/samples` · `/api/samples/{id}` · `/api/feature-ranges` · `POST /api/predict` · `POST /api/explain` · `GET /api/shap/global?model=` · `/api/shap/cases?model=` · `/api/figures/<png>`
`POST /api/predict` body: `{"model": "logistic_regression"|"svm"|"decision_tree", "features": {<all 30 names>: number ≥ 0}}`. Missing/unknown/negative/non-numeric values return HTTP 422 with a readable message; out-of-range values return a warning.

## Tests
`python -m pytest -q` (from `backend/`): dataset loading and counts, label mapping, stratified reproducible splits, correlation analysis, selectors, threshold logic, full training run + persistence + determinism + no-test-leakage checks, every API endpoint, prediction/threshold consistency, SHAP additivity, input validation and the app start-up. The browser test (`tests/test_e2e_ui.py`) runs only when both servers are up and Playwright is installed (`playwright install chromium`).

## Demonstration cases
Five distinct real test-split samples, scored by the actual `/api/predict` endpoint, are listed in `backend/reports/Demo_Cases.md` (regenerate with `cd backend && python -m app.demo_cases`): A typical flagged malignant, B typical not-flagged benign, C borderline, **D a false negative (malignant, not flagged by Logistic Regression)** and **E a false positive**. Pick the sample ID in *Patient screening → Dataset sample*. No synthetic inputs are used; all 114 test samples are loadable. They are research-dataset samples, not patients.

## Academic deliverables
| Deliverable | File |
|---|---|
| Correlation Report | `backend/reports/Correlation_Report.pdf` (+ `.md`) |
| Model Notebook | `backend/notebooks/Model_Notebook.ipynb` (+ `.html`) |
| SHAP Report | `backend/reports/SHAP_Report.pdf` (+ `.md`) |
| Clinician Brief (1 page) | `backend/reports/Clinician_Brief.pdf` (+ `.md`) |
| README | this file |
| requirements.txt | `requirements.txt` |
| Viva Preparation | `backend/reports/Viva_Preparation.pdf` (+ `.md`) |
| Demonstration cases | `backend/reports/Demo_Cases.md` |

## Limitations
Single public dataset (569 samples, one institution), small test set (42 malignant), no external or prospective validation, no demographic data for fairness checks, pre-extracted features rather than images, uncalibrated scores, 37% malignant prevalence (a real screening population is far lower, so real-world precision would be lower), no regulatory approval. The saved models were trained under Python 3.13.18 (recorded in `backend/models/metadata.json`, deliberately not edited). They were then verified, unchanged, in a clean Python 3.12.3 virtualenv with the pinned scikit-learn 1.9.1: all three load without warnings and reproduce the stored test TP/FN/FP counts, the full pytest suite passes (42 tests) and the Next.js build succeeds on Node 22. Retraining under 3.12 (`python -m src.train`) was not done, so numbers from a 3.12 retrain are not guaranteed to be bit-identical. Not yet run on macOS.
