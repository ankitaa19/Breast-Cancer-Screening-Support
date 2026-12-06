"""SHAP explanations for all three pipelines + plain-language rendering.

Units of SHAP values differ by model, and this is stated in every response:
  * Logistic Regression -> log-odds (exact LinearExplainer)
  * SVM                 -> probability (KernelExplainer, model-agnostic approximation)
  * Decision Tree       -> probability (exact TreeExplainer)
SHAP describes how the *model* reached its score. It is not evidence of biological causation.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from .config import SEED
from .models import preprocess, selected_features

UNITS = {"logistic_regression": "log-odds", "svm": "probability", "decision_tree": "probability"}

PLAIN = {
    "radius": "size of the cell nucleus (average distance from centre to edge)",
    "texture": "how uneven the grey-level pattern inside the nucleus looks",
    "perimeter": "length of the nucleus outline",
    "area": "area covered by the nucleus",
    "smoothness": "how smooth or ragged the nucleus outline is (local variation in radius)",
    "compactness": "how compact the nucleus shape is (perimeter² / area − 1)",
    "concavity": "how deep the dents in the nucleus outline are",
    "concave points": "how many separate dents the nucleus outline has",
    "symmetry": "how symmetric the nucleus is",
    "fractal dimension": "how complex or 'coastline-like' the nucleus outline is",
}
SCOPE = {"mean": "average across the sampled cells", "worst": "the most extreme (largest) cell value",
         "se": "how much the value varies from cell to cell"}


def pretty(feature: str) -> str:
    if feature.startswith("mean "):
        return f"Average {feature[5:]}"
    if feature.startswith("worst "):
        return f"Worst-case {feature[6:]}"
    return f"Variation in {feature[:-6]}"


def plain_meaning(feature: str) -> str:
    if feature.startswith("mean "):
        base, scope = feature[5:], "mean"
    elif feature.startswith("worst "):
        base, scope = feature[6:], "worst"
    else:
        base, scope = feature[:-6], "se"
    return f"{PLAIN[base].capitalize()} – {SCOPE[scope]}"


class Explainer:
    """Wraps one fitted pipeline and returns SHAP values mapped back onto all 30 features."""

    def __init__(self, key: str, pipe: Pipeline, background: pd.DataFrame, feature_names: list[str]):
        self.key, self.pipe, self.names = key, pipe, list(feature_names)
        self.selected = selected_features(pipe, self.names)
        self.idx = [self.names.index(f) for f in self.selected]
        self.units = UNITS[key]
        clf = pipe.steps[-1][1]
        bg = preprocess(pipe, background)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if key == "logistic_regression":
                self._exp = shap.LinearExplainer(clf, shap.maskers.Independent(bg, max_samples=len(bg)))
                self.base = float(np.ravel(self._exp.expected_value)[0])
            elif key == "decision_tree":
                self._exp = shap.TreeExplainer(clf)
                self.base = float(np.ravel(self._exp.expected_value)[-1])
            else:
                f = lambda x: clf.predict_proba(x)[:, list(clf.classes_).index(1)]
                self._exp = shap.KernelExplainer(f, shap.kmeans(bg, 20, round_values=False), link="identity")
                self.base = float(np.ravel(self._exp.expected_value)[0])

    def _values(self, Xp: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.key == "svm":
                sv = self._exp.shap_values(Xp, nsamples=400, silent=True)
            else:
                sv = self._exp.shap_values(Xp)
        sv = np.asarray(sv)
        if sv.ndim == 3:                       # (n, features, classes) -> malignant class
            sv = sv[:, :, -1]
        elif isinstance(sv, list):
            sv = sv[-1]
        return sv.reshape(len(Xp), -1)

    def shap_full(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP matrix (n, 30). Features removed by selection get exactly 0."""
        sv = self._values(preprocess(self.pipe, X))
        out = np.zeros((len(X), len(self.names)))
        out[:, self.idx] = sv
        return out

    def model_output(self, X: pd.DataFrame) -> np.ndarray:
        """The quantity SHAP values add up to (log-odds for LR, probability otherwise)."""
        if self.key == "logistic_regression":
            return self.pipe.decision_function(X)
        return self.pipe.predict_proba(X)[:, list(self.pipe.classes_).index(1)]


def summarise_local(shap_row: np.ndarray, x_row: pd.Series, ref: pd.DataFrame, names: list[str],
                    top_k: int = 8) -> dict:
    """Ranked contributions for one patient, with each value placed on the training distribution."""
    rows = []
    for i, f in enumerate(names):
        pct = float((ref[f] < x_row[f]).mean() * 100)
        rows.append({"feature": f, "label": pretty(f), "value": float(x_row[f]),
                     "shap": float(shap_row[i]), "percentile": round(pct, 1),
                     "meaning": plain_meaning(f)})
    rows.sort(key=lambda r: -abs(r["shap"]))
    up = [r for r in rows if r["shap"] > 0][:top_k]
    down = [r for r in rows if r["shap"] < 0][:top_k]
    return {"contributions": rows, "top_towards_malignant": up, "top_towards_benign": down}


def plain_language(local: dict, prob: float, threshold: float, flagged: bool, units: str) -> str:
    """Doctor-friendly explanation built only from the real SHAP values of this case."""
    def desc(r):
        rel = "higher" if r["percentile"] >= 50 else "lower"
        pct = r["percentile"] if r["percentile"] >= 50 else 100 - r["percentile"]
        return f"{r['label'].lower()} (value {r['value']:.4g}, {rel} than ~{pct:.0f}% of training samples)"

    up = local["top_towards_malignant"][:3]
    down = local["top_towards_benign"][:3]
    parts = []
    if flagged:
        parts.append(f"The model score for malignancy is {prob:.1%}, at or above the review threshold of "
                     f"{threshold:.1%}, so this sample is flagged for urgent pathologist review.")
    else:
        parts.append(f"The model score for malignancy is {prob:.1%}, below the review threshold of "
                     f"{threshold:.1%}, so this sample is not flagged. This does not show that cancer is "
                     f"absent – the pathologist still reviews the slide.")
    if up:
        parts.append("Features pushing the score towards malignant: " + "; ".join(desc(r) for r in up) + ".")
    if down:
        parts.append("Features pushing the score towards benign: " + "; ".join(desc(r) for r in down) + ".")
    parts.append("These are statements about how the model weighed the measurements, not about the "
                 "biological cause of the findings.")
    return " ".join(parts)
