import math

import pytest
from fastapi.testclient import TestClient

from app.main import app
from src import config as C


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and set(r["models_loaded"]) == set(C.MODEL_KEYS)


def test_dataset_stats_are_real(client):
    d = client.get("/api/dataset").json()
    assert (d["n_samples"], d["n_malignant"], d["n_benign"], d["n_features"]) == (569, 212, 357, 30)


@pytest.mark.parametrize("path", ["/api/overview", "/api/comparison", "/api/feature-selection", "/api/correlation",
                                  "/api/roc", "/api/confusion-matrix", "/api/performance", "/api/models",
                                  "/api/shap/global", "/api/shap/cases", "/api/feature-ranges", "/api/samples"])
def test_get_endpoints_ok(client, path):
    assert client.get(path).status_code == 200


@pytest.mark.parametrize("model", C.MODEL_KEYS)
def test_prediction_matches_threshold_logic_and_shap_additivity(client, model):
    s = client.get("/api/samples/410").json()
    r = client.post("/api/predict", json={"model": model, "features": s["features"]}).json()
    assert 0 <= r["malignant_probability"] <= 1
    assert r["flagged"] == (r["malignant_probability"] >= r["threshold"]) == r["urgent_review_recommended"]
    e = r["explanation"]
    total = e["base_value"] + sum(c["shap"] for c in e["contributions"])
    assert math.isclose(total, e["model_output"], abs_tol=1e-6)
    assert "not" in r["interpretation"].lower() or r["flagged"]


def test_malignant_sample_flagged_and_benign_not_by_primary(client):
    flagged = {}
    for cs in client.get("/api/shap/cases").json()["cases"]:
        flagged[cs["id"]] = cs["prediction"]["flagged"]
    assert flagged["A"] is True and flagged["B"] is False


def test_prediction_matches_performance_endpoint_threshold(client):
    perf = client.get("/api/performance?model=svm").json()
    s = client.get("/api/samples/0").json()
    r = client.post("/api/predict", json={"model": "svm", "features": s["features"]}).json()
    assert r["threshold"] == perf["threshold"]


def test_validation_errors(client):
    s = client.get("/api/samples/0").json()["features"]
    assert client.post("/api/predict", json={"features": {"mean radius": 1}}).status_code == 422
    bad = dict(s); bad["mean radius"] = -1
    assert client.post("/api/predict", json={"features": bad}).status_code == 422
    bad = dict(s); bad["mean radius"] = "abc"
    assert client.post("/api/predict", json={"features": bad}).status_code == 422
    assert client.post("/api/predict", json={"model": "xgboost", "features": s}).status_code == 422
    assert client.get("/api/samples/99999").status_code == 404
    assert client.get("/api/performance?model=nope").status_code == 422


def test_out_of_range_warning(client):
    s = client.get("/api/samples/0").json()["features"]
    s["mean radius"] = 500.0
    assert client.post("/api/predict", json={"features": s}).json()["warnings"]
