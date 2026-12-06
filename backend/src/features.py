"""Feature selection components. Both selectors are scikit-learn transformers that are fitted
*inside* the pipeline, so they only ever see the training fold (no data leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .config import SEED


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Filter selector: repeatedly find the most correlated pair (|Pearson r| > threshold) and
    drop the member that is on average more correlated with all remaining features.

    Unsupervised (uses X only), so it cannot leak the label. Pearson r is scale-invariant, so no
    scaling is required before it.
    """

    def __init__(self, threshold: float = 0.90):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        corr = X.corr().abs().to_numpy().copy()
        np.fill_diagonal(corr, 0.0)
        keep = np.ones(corr.shape[0], dtype=bool)
        while True:
            sub = np.where(np.outer(keep, keep), corr, 0.0)
            i, j = np.unravel_index(np.argmax(sub), sub.shape)
            if sub[i, j] <= self.threshold:
                break
            mean_i = sub[i][keep].sum() / max(keep.sum() - 1, 1)
            mean_j = sub[j][keep].sum() / max(keep.sum() - 1, 1)
            keep[i if mean_i >= mean_j else j] = False
        self.support_ = keep
        self.n_features_in_ = corr.shape[0]
        return self

    def get_support(self, indices: bool = False):
        check_is_fitted(self, "support_")
        return np.flatnonzero(self.support_) if indices else self.support_

    def transform(self, X):
        check_is_fitted(self, "support_")
        arr = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        return arr[:, self.support_]


def make_embedded_selector(c: float = 0.1, seed: int = SEED) -> SelectFromModel:
    """Embedded selector: L1-regularised logistic regression on standardised features; features
    whose coefficient is shrunk to exactly zero are removed. The scaler lives *inside* the
    selector so that it is fitted on training data only."""
    base = Pipeline([
        ("scale", StandardScaler()),
        ("l1", LogisticRegression(l1_ratio=1, solver="liblinear", C=c, max_iter=5000, random_state=seed)),
    ])
    return SelectFromModel(base, threshold=1e-8, importance_getter="named_steps.l1.coef_")
