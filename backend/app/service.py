"""Model store: loads the persisted pipelines + experiment results ONCE at start-up (never trains)."""
from __future__ import annotations

import json
import sklearn
import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.data import load_data
from src.explain import Explainer, plain_language, summarise_local
from src.models import positive_proba


class ModelNotReady(RuntimeError):
    pass


class Store:
    def __init__(self, models_dir=C.MODELS_DIR):
        meta_path = models_dir / "metadata.json"
        if not meta_path.exists():
            raise ModelNotReady("Trained models not found. Run:  python -m src.train")
        self.meta = json.loads(meta_path.read_text())
        trained_sk = self.meta["meta"]["sklearn"]
        if trained_sk != sklearn.__version__:
            raise ModelNotReady(f"Models were trained with scikit-learn {trained_sk} but {sklearn.__version__} is "
                                f"installed. Re-run:  python -m src.train")
        self.shap_global = json.loads((models_dir / "shap_global.json").read_text())
        self.X, self.y = load_data()
        self.names: list[str] = list(self.X.columns)
        self.pipes = {k: joblib.load(models_dir / f"{k}.joblib") for k in C.MODEL_KEYS}
        sp = self.meta["split_indices"]
        self.split_of = {i: s for s in ("train", "val", "test") for i in sp[s]}
        dev = sorted(sp["train"] + sp["val"])
        self.explainers = {k: Explainer(k, self.pipes[k], self.X.iloc[dev], self.names) for k in C.MODEL_KEYS}
        self.ref = self.X.iloc[sp["train"]]            # reference distribution for percentiles
        self._case_cache: dict[str, list] = {}
        self.lo, self.hi = self.X.min(), self.X.max()

    # ------------------------------------------------------------------
    def model_meta(self, key: str) -> dict:
        if key not in self.meta["models"]:
            raise KeyError(key)
        return self.meta["models"][key]

    def predict(self, key: str, feats: dict[str, float]) -> dict:
        m = self.model_meta(key)
        row = pd.DataFrame([feats])[self.names]
        p = float(positive_proba(self.pipes[key], row)[0])
        thr = m["threshold"]
        flagged = p >= thr
        ex = self.explainers[key]
        sv = ex.shap_full(row)[0]
        local = summarise_local(sv, row.iloc[0], self.ref, self.names)
        out_range = [f for f in self.names if not (self.lo[f] <= feats[f] <= self.hi[f])]
        return {
            "model": key, "model_name": m["display_name"],
            "malignant_probability": p, "threshold": thr, "flagged": bool(flagged),
            "predicted_class": "Potentially malignant – flag for urgent pathologist review" if flagged
                               else "Below review threshold – not flagged",
            "urgent_review_recommended": bool(flagged),
            "margin_to_threshold": p - thr,
            "probability_kind": "Uncalibrated model score (not a clinically calibrated risk)",
            "interpretation": (
                "Flagged: this sample should be prioritised for urgent pathologist review." if flagged else
                "Not flagged by the model. This is NOT proof that cancer is absent; every sample still needs "
                "routine pathologist review."),
            "warnings": ([f"{len(out_range)} value(s) fall outside the range seen in the dataset "
                          f"({', '.join(out_range[:4])}{'...' if len(out_range) > 4 else ''}); the model may be unreliable."]
                         if out_range else []),
            "explanation": {
                "units": ex.units, "base_value": ex.base,
                "model_output": float(ex.model_output(row)[0]),
                "features_used_by_model": ex.selected,
                **local,
                "plain_language": plain_language(local, p, thr, flagged, ex.units),
            },
            "disclaimer": C.DISCLAIMER,
        }

    def sample(self, sid: int) -> dict:
        if sid < 0 or sid >= len(self.X):
            raise IndexError(sid)
        return {"sample_id": sid, "split": self.split_of[sid],
                "dataset_label": "malignant" if int(self.y.iloc[sid]) == 1 else "benign",
                "features": {f: float(self.X.iloc[sid][f]) for f in self.names}}

    def cases(self, key: str) -> list[dict]:
        if key not in self._case_cache:
            out = []
            for c in self.meta["cases"]:
                s = self.sample(c["sample_id"])
                pred = self.predict(key, s["features"])
                out.append({**c, "dataset_label": s["dataset_label"], "split": s["split"], "features": s["features"],
                            "prediction": pred})
            self._case_cache[key] = out
        return self._case_cache[key]
