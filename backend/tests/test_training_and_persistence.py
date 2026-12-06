"""Runs the whole experiment in --fast mode into a temp dir (does not touch the real models)."""
import json

import joblib
import numpy as np
import pytest

from src import config as C
from src.data import load_data
from src.models import positive_proba
from src.train import run


@pytest.fixture(scope="module")
def fast_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    meta = run(models_dir=d / "models", reports_dir=d / "reports", figures_dir=d / "figs", data_dir=d / "data",
               fast=True, make_figures=False, verbose=False)
    return d, meta


def test_all_artifacts_persisted(fast_run):
    d, _ = fast_run
    for k in C.MODEL_KEYS:
        assert (d / "models" / f"{k}.joblib").exists()
    assert (d / "models" / "metadata.json").exists() and (d / "models" / "shap_global.json").exists()


def test_reloaded_model_reproduces_stored_test_metrics(fast_run):
    d, meta = fast_run
    X, y = load_data()
    te = meta["split_indices"]["test"]
    for k in C.MODEL_KEYS:
        pipe = joblib.load(d / "models" / f"{k}.joblib")
        p = positive_proba(pipe, X.iloc[te])
        pred = (p >= meta["models"][k]["threshold"]).astype(int)
        tp = int(((pred == 1) & (y.iloc[te].to_numpy() == 1)).sum())
        assert tp == meta["models"][k]["test"]["tp"]


def test_deterministic_given_seed(fast_run, tmp_path):
    _, meta = fast_run
    meta2 = run(models_dir=tmp_path / "m", reports_dir=tmp_path / "r", figures_dir=tmp_path / "f", data_dir=tmp_path / "d",
                fast=True, make_figures=False, verbose=False)
    for k in C.MODEL_KEYS:
        assert meta["models"][k]["test"]["roc_auc"] == meta2["models"][k]["test"]["roc_auc"]
        assert meta["models"][k]["threshold"] == meta2["models"][k]["threshold"]


def test_no_test_leakage_in_protocol(fast_run):
    _, meta = fast_run
    sp = meta["split_indices"]
    assert not set(sp["train"]) & set(sp["test"]) and not set(sp["val"]) & set(sp["test"])
    for k in C.MODEL_KEYS:
        assert "train+validation" in meta["models"][k]["selection"]["data"]


def test_selection_reduces_features_and_is_pipeline_internal(fast_run):
    d, meta = fast_run
    pipe = joblib.load(d / "models" / "logistic_regression.joblib")
    assert "select" in pipe.named_steps              # selector is a pipeline step -> fitted on training data only
    assert meta["models"]["logistic_regression"]["n_features_used"] < 30


def test_decision_tree_has_no_scaler(fast_run):
    d, _ = fast_run
    assert "scale" not in joblib.load(d / "models" / "decision_tree.joblib").named_steps


def test_honest_reporting_flag_matches_numbers(fast_run):
    _, meta = fast_run
    for m in meta["models"].values():
        assert m["test_target_met"] == (m["test"]["recall"] >= C.TARGET_RECALL)
