"""Five demonstration screening cases, run through the REAL prediction endpoint.

All five are genuine samples from the held-out TEST split of the public dataset (no synthetic data was needed:
114 distinct test samples are loadable in the Patient screening page). They are chosen by a fixed rule from the
primary model's test predictions (A-C were selected at training time, D-E here) and are used for demonstration only, never for tuning:
  A  typical flagged malignant       (held-out TEST sample; the curated case A stored in metadata.json)
  B  typical not-flagged benign      (held-out TEST sample; curated case B)
  C  borderline, closest to threshold (held-out TEST sample; curated case C)
  D  the false negative: malignant sample the primary model did NOT flag (highest-scoring one)
  E  the false positive: benign sample the primary model flagged (highest-scoring one)
Run:  python -m app.demo_cases      -> writes reports/Demo_Cases.md
"""
from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from src import config as C
from src.models import positive_proba

from .main import app, state


def select_cases(store) -> list[dict]:
    pk = store.meta["primary_model"]; thr = store.meta["models"][pk]["threshold"]
    te = store.meta["split_indices"]["test"]
    p = pd.Series(positive_proba(store.pipes[pk], store.X.iloc[te]), index=te)
    y = store.y.iloc[te].set_axis(te)
    fn = p[(y == 1) & (p < thr)]; fp = p[(y == 0) & (p >= thr)]
    out = [{"label": c["id"], "sample_id": c["sample_id"], "role": c["title"].split(" – ")[1]} for c in store.meta["cases"]]
    if len(fn):
        out.append({"label": "D", "sample_id": int(fn.idxmax()), "role": "false negative: malignant sample not flagged"})
    if len(fp):
        out.append({"label": "E", "sample_id": int(fp.idxmax()), "role": "false positive: benign sample flagged"})
    return out


def run() -> list[dict]:
    rows = []
    with TestClient(app) as c:
        store = state["store"]
        for case in select_cases(store):
            s = c.get(f"/api/samples/{case['sample_id']}").json()
            r = {"case": case, "sample": s, "predictions": {}}
            for m in C.MODEL_KEYS:
                resp = c.post("/api/predict", json={"model": m, "features": s["features"]})
                assert resp.status_code == 200, resp.text
                r["predictions"][m] = resp.json()
            rows.append(r)
    return rows


if __name__ == "__main__":
    rows = run()
    L = ["# Demonstration Cases (five real test-split samples)\n",
         "*Educational prototype. Each row is one sample from the public Breast Cancer Wisconsin (Diagnostic) dataset's held-out test split, "
         "scored by the actual `/api/predict` endpoint. These are research-dataset samples, not patients. They were selected by a fixed rule for "
         "demonstration; they were not used to tune any threshold. No synthetic inputs were required: 114 test samples are available in the app.*\n",
         "To reproduce in the app: **Patient screening → Dataset sample → choose the sample ID**.\n",
         "| Case | Sample ID | Role | Dataset label | " + " | ".join(f"{C.MODEL_NAMES[m].split(' (')[0]} score → decision" for m in C.MODEL_KEYS) + " |",
         "|---|---|---|---|" + "---|" * len(C.MODEL_KEYS)]
    for r in rows:
        cells = []
        for m in C.MODEL_KEYS:
            p = r["predictions"][m]
            cells.append(f"{p['malignant_probability'] * 100:.1f}% (thr {p['threshold'] * 100:.1f}%) → {'FLAG' if p['flagged'] else 'not flagged'}")
        L.append(f"| {r['case']['label']} | {r['sample']['sample_id']} | {r['case']['role']} | {r['sample']['dataset_label']} | " + " | ".join(cells) + " |")
    L.append("\nCases D and E show the model's errors on purpose: a *not flagged* result is never proof of absence, and a flag is not a diagnosis.")
    (C.REPORTS_DIR / "Demo_Cases.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
