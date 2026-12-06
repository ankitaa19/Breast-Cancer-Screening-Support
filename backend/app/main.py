"""OncoScreen AI – FastAPI service. Serves pre-trained models and real experiment results.
Start:  uvicorn app.main:app --port 8000"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src import config as C

from .schemas import ModelKey, PredictRequest
from .service import ModelNotReady, Store

state: dict = {"store": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["store"] = Store()
    except ModelNotReady as e:
        state["error"] = str(e)
    yield


app = FastAPI(title="OncoScreen AI API", version="1.0.0", lifespan=lifespan,
              description="Educational research prototype – not a medical device. " + C.DISCLAIMER)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
                   allow_methods=["*"], allow_headers=["*"])
C.FIGURES_DIR.mkdir(exist_ok=True)
app.mount("/api/figures", StaticFiles(directory=C.FIGURES_DIR), name="figures")


@app.exception_handler(ModelNotReady)
async def _nr(_, exc):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def store() -> Store:
    if state["store"] is None:
        raise HTTPException(503, state["error"] or "Models not loaded. Run: python -m src.train")
    return state["store"]


def _key(s: Store, model: str | None) -> str:
    k = model or s.meta["primary_model"]
    if k not in C.MODEL_KEYS:
        raise HTTPException(404, f"unknown model '{k}'. Valid: {C.MODEL_KEYS}")
    return k


@app.get("/api/health", tags=["system"])
def health():
    s = state["store"]
    return {"status": "ok" if s else "models_not_loaded", "models_loaded": list(s.pipes) if s else [],
            "primary_model": s.meta["primary_model"] if s else None, "error": state["error"],
            "disclaimer": C.DISCLAIMER}


@app.get("/api/overview", tags=["dataset"])
def overview():
    s = store(); m = s.meta
    pk = m["primary_model"]; pm = m["models"][pk]
    return {"meta": m["meta"], "dataset": {k: v for k, v in m["dataset"].items() if k != "feature_stats"},
            "primary_model": pk, "primary_reason": m["primary_reason"],
            "primary": {"display_name": pm["display_name"], "threshold": pm["threshold"], "test": pm["test"],
                        "test_at_default_0.5": pm["test_at_default_0.5"], "test_target_met": pm["test_target_met"],
                        "n_features_used": pm["n_features_used"], "strategy_name": pm["strategy_name"]},
            "models": {k: {"display_name": v["display_name"], "threshold": v["threshold"], "test_target_met": v["test_target_met"],
                           "recall": v["test"]["recall"]} for k, v in m["models"].items()}}


@app.get("/api/dataset", tags=["dataset"])
def dataset():
    return store().meta["dataset"]


@app.get("/api/correlation", tags=["dataset"])
def correlation():
    return store().meta["correlation"]


@app.get("/api/feature-selection", tags=["features"])
def feature_selection():
    m = store().meta
    return {**m["feature_selection"], "deployed": {k: {"strategy": v["strategy"], "strategy_name": v["strategy_name"],
            "n_features_used": v["n_features_used"], "selected_features": v["selected_features"]} for k, v in m["models"].items()}}


@app.get("/api/models", tags=["models"])
def models():
    m = store().meta
    return {"primary_model": m["primary_model"], "primary_reason": m["primary_reason"],
            "models": [{"key": k, "display_name": v["display_name"], "threshold": v["threshold"],
                        "is_primary": v["is_primary"], "n_features_used": v["n_features_used"]} for k, v in m["models"].items()]}


@app.get("/api/performance", tags=["models"])
def performance(model: ModelKey | None = None):
    s = store(); k = _key(s, model)
    m = s.meta["models"][k]
    return {k2: v for k2, v in m.items() if k2 not in ("roc_test",)}


@app.get("/api/comparison", tags=["models"])
def comparison():
    s = store(); m = s.meta
    return {"protocol": m["meta"]["protocol"], "target_recall": C.TARGET_RECALL, "primary_model": m["primary_model"],
            "dataset_splits": m["dataset"]["splits"],
            "models": [{k: v[k] for k in ("key", "display_name", "strategy_name", "n_features_used", "threshold", "test",
                                          "test_at_default_0.5", "test_target_met", "validation_check", "is_primary")}
                       | {"oof_selection": v["selection"]["oof_metrics"], "oof_auc": v["selection"]["oof_auc"]}
                       for v in m["models"].values()]}


@app.get("/api/roc", tags=["models"])
def roc(model: ModelKey | None = None):
    s = store()
    if model:
        m = s.meta["models"][_key(s, model)]
        return {"model": model, "roc": m["roc_test"], "operating_point": m["roc_operating_point"]}
    return {k: {"roc": v["roc_test"], "operating_point": v["roc_operating_point"], "display_name": v["display_name"]}
            for k, v in s.meta["models"].items()}


@app.get("/api/confusion-matrix", tags=["models"])
def confusion(model: ModelKey | None = None):
    s = store()
    ks = [_key(s, model)] if model else C.MODEL_KEYS
    return {k: {"display_name": s.meta["models"][k]["display_name"], "threshold": s.meta["models"][k]["threshold"],
                **s.meta["models"][k]["confusion_matrix"], "counts": {x: s.meta["models"][k]["test"][x] for x in ("tn", "fp", "fn", "tp")}}
            for k in ks}


@app.get("/api/samples", tags=["screening"])
def samples(split: str = Query("test", pattern="^(train|val|test|all)$")):
    s = store()
    cases = {c["sample_id"]: c["id"] for c in s.meta["cases"]}
    out = [{"sample_id": i, "split": s.split_of[i], "dataset_label": "malignant" if int(s.y.iloc[i]) else "benign",
            "case": cases.get(i)} for i in range(len(s.X)) if split == "all" or s.split_of[i] == split]
    return {"count": len(out), "samples": out}


@app.get("/api/samples/{sample_id}", tags=["screening"])
def sample(sample_id: int):
    try:
        return store().sample(sample_id)
    except IndexError:
        raise HTTPException(404, f"sample_id must be between 0 and {len(store().X) - 1}")


@app.get("/api/feature-ranges", tags=["screening"])
def feature_ranges():
    s = store()
    from src.explain import plain_meaning, pretty
    return [{"feature": f, "label": pretty(f), "meaning": plain_meaning(f), "min": float(s.lo[f]), "max": float(s.hi[f]),
             "median": float(s.X[f].median())} for f in s.names]


@app.post("/api/predict", tags=["screening"])
def predict(req: PredictRequest):
    s = store()
    return s.predict(_key(s, req.model), req.features)


@app.post("/api/explain", tags=["explainability"])
def explain(req: PredictRequest):
    s = store()
    p = s.predict(_key(s, req.model), req.features)
    return {"model": p["model"], "malignant_probability": p["malignant_probability"], "threshold": p["threshold"],
            "flagged": p["flagged"], **p["explanation"]}


@app.get("/api/shap/global", tags=["explainability"])
def shap_global(model: ModelKey | None = None):
    s = store(); k = _key(s, model)
    return {"model": k, "display_name": s.meta["models"][k]["display_name"], "evaluated_on": "held-out test set",
            **s.shap_global[k],
            "caveat": "SHAP explains how the model reached its score; it is not evidence of biological causation."}


@app.get("/api/shap/cases", tags=["explainability"])
def shap_cases(model: ModelKey | None = None):
    s = store(); k = _key(s, model)
    return {"model": k, "cases": s.cases(k)}


@app.get("/api/figures-list", tags=["system"])
def figures_list():
    return sorted(p.name for p in C.FIGURES_DIR.glob("*.png"))
