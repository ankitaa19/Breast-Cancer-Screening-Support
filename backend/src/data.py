"""Dataset loading, label mapping, validation and correlation analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from .config import (BENIGN, HIGH_CORR, MALIGNANT, SEED, TEST_FRAC, VAL_FRAC)

EXPECTED_SHAPE = (569, 30)
EXPECTED_MALIGNANT, EXPECTED_BENIGN = 212, 357


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) from sklearn's official Breast Cancer Wisconsin (Diagnostic) data.

    The target is re-mapped *by class name* so that malignant = 1 and benign = 0.
    """
    ds = load_breast_cancer(as_frame=True)
    names = np.asarray(ds.target_names)
    labels = names[ds.target.to_numpy()]
    y = pd.Series(np.where(labels == "malignant", MALIGNANT, BENIGN), name="malignant", index=ds.data.index)
    X = ds.data.copy()
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series, seed: int = SEED) -> dict[str, np.ndarray]:
    """Stratified 60/20/20 train/validation/test split. Returns positional indices."""
    idx = np.arange(len(X))
    dev_idx, test_idx = train_test_split(idx, test_size=TEST_FRAC, stratify=y, random_state=seed)
    val_share = VAL_FRAC / (1 - TEST_FRAC)
    train_idx, val_idx = train_test_split(dev_idx, test_size=val_share, stratify=y.iloc[dev_idx], random_state=seed)
    return {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx),
            "dev": np.sort(dev_idx)}


def feature_group(name: str) -> str:
    if name.startswith("mean "):
        return "mean"
    if name.startswith("worst "):
        return "worst"
    return "se"


def base_measurement(name: str) -> str:
    if name.startswith("mean "):
        return name[len("mean "):]
    if name.startswith("worst "):
        return name[len("worst "):]
    if name.endswith(" error"):
        return name[: -len(" error")]
    return name


GEOMETRIC = {"radius", "perimeter", "area"}


def pair_kind(a: str, b: str) -> str:
    ba, bb = base_measurement(a), base_measurement(b)
    if ba == bb:
        return "same measurement (mean / SE / worst)"
    if ba in GEOMETRIC and bb in GEOMETRIC:
        return "geometric size (radius / perimeter / area)"
    return "related measurements"


def validate_dataset(X: pd.DataFrame, y: pd.Series) -> dict:
    """Dataset validation: shape, class counts, missing values, duplicates, statistics."""
    counts = y.value_counts()
    n_mal, n_ben = int(counts.get(MALIGNANT, 0)), int(counts.get(BENIGN, 0))
    checks = {
        "shape_matches_expected": tuple(X.shape) == EXPECTED_SHAPE,
        "malignant_count_matches_expected": n_mal == EXPECTED_MALIGNANT,
        "benign_count_matches_expected": n_ben == EXPECTED_BENIGN,
        "no_missing_values": int(X.isna().sum().sum()) == 0,
        "no_duplicate_rows": int(X.duplicated().sum()) == 0,
        "all_features_numeric": bool(all(np.issubdtype(t, np.number) for t in X.dtypes)),
        "all_features_non_negative": bool((X.min() >= 0).all()),
    }
    desc = X.describe().T
    stats = [
        {"feature": f, "group": feature_group(f), "mean": float(r["mean"]), "std": float(r["std"]),
         "min": float(r["min"]), "p25": float(r["25%"]), "median": float(r["50%"]),
         "p75": float(r["75%"]), "max": float(r["max"])}
        for f, r in desc.iterrows()
    ]
    by_class = X.groupby(y).mean().T
    for s in stats:
        s["mean_malignant"] = float(by_class.loc[s["feature"], MALIGNANT])
        s["mean_benign"] = float(by_class.loc[s["feature"], BENIGN])
    return {
        "source": "sklearn.datasets.load_breast_cancer (Breast Cancer Wisconsin – Diagnostic)",
        "n_samples": int(len(X)), "n_features": int(X.shape[1]),
        "n_malignant": n_mal, "n_benign": n_ben,
        "pct_malignant": round(100 * n_mal / len(X), 2), "pct_benign": round(100 * n_ben / len(X), 2),
        "imbalance_ratio_benign_to_malignant": round(n_ben / n_mal, 3),
        "missing_values": int(X.isna().sum().sum()),
        "duplicate_rows": int(X.duplicated().sum()),
        "label_mapping": "malignant = 1 (positive class), benign = 0 (scikit-learn default is the reverse)",
        "checks": checks, "all_checks_passed": all(checks.values()),
        "feature_stats": stats,
    }


def correlation_analysis(X: pd.DataFrame, threshold: float = HIGH_CORR) -> dict:
    corr = X.corr(method="pearson")
    cols = list(X.columns)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = float(corr.iloc[i, j])
            if abs(r) >= threshold:
                pairs.append({"feature_a": cols[i], "feature_b": cols[j], "correlation": round(r, 4),
                              "kind": pair_kind(cols[i], cols[j])})
    pairs.sort(key=lambda p: -abs(p["correlation"]))

    # connected components of the |r| >= threshold graph = redundancy clusters
    parent = {c: c for c in cols}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    for p in pairs:
        parent[find(p["feature_a"])] = find(p["feature_b"])
    clusters: dict[str, list[str]] = {}
    for c in cols:
        clusters.setdefault(find(c), []).append(c)
    redundancy_clusters = sorted([sorted(v) for v in clusters.values() if len(v) > 1], key=lambda v: -len(v))

    # mean <-> worst <-> SE relationship for each of the 10 base measurements
    triples = []
    for base in sorted({base_measurement(c) for c in cols}):
        m, w, e = f"mean {base}", f"worst {base}", f"{base} error"
        triples.append({"measurement": base,
                        "mean_vs_worst": round(float(corr.loc[m, w]), 4),
                        "mean_vs_se": round(float(corr.loc[m, e]), 4),
                        "worst_vs_se": round(float(corr.loc[w, e]), 4)})
    in_pairs = {p["feature_a"] for p in pairs} | {p["feature_b"] for p in pairs}
    kinds: dict[str, int] = {}
    for p in pairs:
        kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
    return {
        "threshold": threshold,
        "features": cols,
        "matrix": [[round(float(v), 4) for v in row] for row in corr.to_numpy()],
        "high_pairs": pairs, "n_high_pairs": len(pairs),
        "n_features_in_high_pairs": len(in_pairs),
        "pair_kinds": kinds,
        "redundancy_clusters": redundancy_clusters,
        "mean_worst_se": triples,
    }
