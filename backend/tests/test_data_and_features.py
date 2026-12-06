import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from src.data import correlation_analysis, load_data, split_data, validate_dataset
from src.features import CorrelationFilter, make_embedded_selector


def test_dataset_loads_with_expected_shape_and_counts():
    X, y = load_data()
    assert X.shape == (569, 30)
    assert int(y.sum()) == 212 and int((1 - y).sum()) == 357


def test_label_mapping_malignant_is_one():
    ds = load_breast_cancer(as_frame=True)
    X, y = load_data()
    # sklearn: malignant=0 ; ours must be the exact opposite
    assert (y.to_numpy() == 1 - ds.target.to_numpy()).all()
    # malignant tumours are larger: worst radius higher for class 1
    assert X.loc[y == 1, "worst radius"].mean() > X.loc[y == 0, "worst radius"].mean()


def test_validation_checks_pass_and_no_missing_or_duplicates():
    X, y = load_data()
    v = validate_dataset(X, y)
    assert v["all_checks_passed"] and v["missing_values"] == 0 and v["duplicate_rows"] == 0


def test_split_is_stratified_disjoint_and_reproducible():
    X, y = load_data()
    s1, s2 = split_data(X, y), split_data(X, y)
    assert all((s1[k] == s2[k]).all() for k in s1)
    tr, va, te = set(s1["train"]), set(s1["val"]), set(s1["test"])
    assert not (tr & va) and not (tr & te) and not (va & te) and len(tr | va | te) == 569
    for k in ("train", "val", "test"):
        assert abs(y.iloc[s1[k]].mean() - y.mean()) < 0.02


def test_correlation_finds_radius_perimeter_area_redundancy():
    X, _ = load_data()
    c = correlation_analysis(X)
    assert c["n_high_pairs"] > 10
    pairs = {frozenset((p["feature_a"], p["feature_b"])) for p in c["high_pairs"]}
    assert frozenset(("mean radius", "mean perimeter")) in pairs
    assert frozenset(("mean radius", "worst radius")) in pairs


def test_correlation_filter_drops_redundant_and_is_fitted_on_given_data_only():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    df = pd.DataFrame({"a": a, "a_copy": a * 2 + 0.001 * rng.normal(size=200), "b": rng.normal(size=200)})
    f = CorrelationFilter(0.9).fit(df)
    assert f.get_support().sum() == 2 and f.transform(df).shape == (200, 2)


def test_embedded_selector_reduces_features():
    X, y = load_data()
    sel = make_embedded_selector(0.1).fit(X, y)
    assert 0 < sel.get_support().sum() < 30
