"""FastAPI integration for on-demand drift reports."""

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from ml_drift_monitor import __version__
from ml_drift_monitor.drift import compare_datasets

app = FastAPI(
    title="ML Drift Monitor",
    summary="PSI-based input-data drift monitoring",
    version=__version__,
)


class DriftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference: list[dict[str, JsonValue]] = Field(min_length=1, max_length=50_000)
    current: list[dict[str, JsonValue]] = Field(min_length=1, max_length=50_000)
    numeric_features: list[str] = Field(default_factory=list, max_length=1_000)
    categorical_features: list[str] = Field(default_factory=list, max_length=1_000)
    bins: int = Field(default=10, ge=2, le=100)
    warning: float = Field(default=0.1, ge=0)
    alert: float = Field(default=0.25, gt=0)

    @model_validator(mode="after")
    def validate_thresholds(self) -> "DriftRequest":
        if self.warning >= self.alert:
            raise ValueError("warning must be less than alert")
        return self


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/drift/report")
def create_drift_report(request: DriftRequest) -> dict:
    try:
        return compare_datasets(
            reference=pd.DataFrame.from_records(request.reference),
            current=pd.DataFrame.from_records(request.current),
            numeric_features=request.numeric_features,
            categorical_features=request.categorical_features,
            bins=request.bins,
            warning=request.warning,
            alert=request.alert,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
