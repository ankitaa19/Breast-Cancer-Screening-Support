"""Pipeline factory and hyper-parameter grids for the three classifiers x three feature strategies."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import SEED
from .features import CorrelationFilter, make_embedded_selector

NEEDS_SCALING = {"logistic_regression": True, "svm": True, "decision_tree": False}


def build_pipeline(model: str, strategy: str, seed: int = SEED) -> Pipeline:
    """[feature selector (optional)] -> [StandardScaler (only for LR/SVM)] -> classifier.

    Decision trees split on thresholds of single features, so they are invariant to monotone
    scaling and no scaler is used for them.
    """
    steps: list[tuple[str, object]] = []
    if strategy == "filter":
        steps.append(("select", CorrelationFilter(0.90)))
    elif strategy == "embedded":
        steps.append(("select", make_embedded_selector(0.1, seed)))
    elif strategy != "none":
        raise ValueError(f"unknown strategy {strategy}")
    if NEEDS_SCALING[model]:
        steps.append(("scale", StandardScaler()))
    if model == "logistic_regression":
        clf = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=seed)
    elif model == "svm":
        # Platt scaling (sigmoid) turns SVM margins into probabilities; replaces the deprecated SVC(probability=True)
        clf = CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed), method="sigmoid", cv=5, ensemble=False)
    elif model == "decision_tree":
        clf = DecisionTreeClassifier(random_state=seed)
    else:
        raise ValueError(f"unknown model {model}")
    steps.append(("clf", clf))
    return Pipeline(steps)


def param_grid(model: str, strategy: str, fast: bool = False) -> dict:
    grid: dict = {}
    if model == "logistic_regression":
        grid["clf__C"] = [0.01, 0.1, 1, 10] if fast else [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
    elif model == "svm":
        grid["clf__estimator__C"] = [1, 10] if fast else [0.3, 1, 3, 10, 30]
        grid["clf__estimator__gamma"] = ["scale"] if fast else ["scale", 0.003, 0.01, 0.03]
    elif model == "decision_tree":
        grid["clf__max_depth"] = [3, 4] if fast else [2, 3, 4, 5, 6]
        grid["clf__min_samples_leaf"] = [2, 5] if fast else [1, 2, 5, 10]
        grid["clf__ccp_alpha"] = [0.0, 0.005] if fast else [0.0, 0.002, 0.005, 0.01]
    if strategy == "filter":
        grid["select__threshold"] = [0.90] if fast else [0.80, 0.90, 0.95]
    elif strategy == "embedded":
        grid["select__estimator__l1__C"] = [0.1] if fast else [0.05, 0.1, 0.2, 0.5]
    return grid


def _chain(pipe: Pipeline, names: list[str]) -> list[str]:
    """Propagate feature names through every selector step of a fitted pipeline."""
    for _, step in pipe.steps[:-1]:
        if hasattr(step, "get_support"):
            mask = step.get_support()
            names = [n for n, keep in zip(names, mask) if keep]
    return names


def selected_features(pipe: Pipeline, all_names: list[str]) -> list[str]:
    return _chain(pipe, list(all_names))


def preprocess(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Apply every step except the final classifier (selection + scaling)."""
    if len(pipe.steps) == 1:
        return X.to_numpy()
    return pipe[:-1].transform(X)


def positive_proba(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """P(malignant) – class 1 is malignant everywhere in this project."""
    classes = list(pipe.classes_)
    return pipe.predict_proba(X)[:, classes.index(1)]
