import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from src.config import MODEL_KEYS
from src.data import load_data

_NAMES = list(load_data()[0].columns)
ModelKey = Literal["logistic_regression", "svm", "decision_tree"]


class PredictRequest(BaseModel):
    model: ModelKey | None = Field(None, description="Model key; defaults to the primary model.")
    features: dict[str, float] = Field(..., description="All 30 Wisconsin diagnostic features (original units).")

    @field_validator("features")
    @classmethod
    def check_features(cls, v: dict[str, float]):
        missing = [n for n in _NAMES if n not in v]
        extra = [k for k in v if k not in _NAMES]
        if missing:
            raise ValueError(f"missing {len(missing)} feature(s): {', '.join(missing[:5])}{'...' if len(missing) > 5 else ''}")
        if extra:
            raise ValueError(f"unknown feature(s): {', '.join(extra[:5])}")
        bad = [k for k, x in v.items() if not math.isfinite(x)]
        if bad:
            raise ValueError(f"non-finite value(s) for: {', '.join(bad)}")
        neg = [k for k, x in v.items() if x < 0]
        if neg:
            raise ValueError(f"these features cannot be negative: {', '.join(neg[:5])}")
        return v
