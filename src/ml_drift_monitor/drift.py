"""Population Stability Index (PSI) calculations for tabular ML data."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd

FeatureType = Literal["numeric", "categorical"]
_EPSILON = 1e-6
_STATUS_PRIORITY = {"stable": 0, "warning": 1, "alert": 2}


def _psi_from_counts(reference_counts: np.ndarray, current_counts: np.ndarray) -> float:
    reference_counts = np.asarray(reference_counts, dtype=float)
    current_counts = np.asarray(current_counts, dtype=float)
    if reference_counts.sum() == 0 or current_counts.sum() == 0:
        raise ValueError("Both samples must contain at least one value")

    reference_share = np.clip(reference_counts / reference_counts.sum(), _EPSILON, None)
    current_share = np.clip(current_counts / current_counts.sum(), _EPSILON, None)
    psi = np.sum((current_share - reference_share) * np.log(current_share / reference_share))
    return float(max(psi, 0.0))


def _as_numeric(series: pd.Series, feature_name: str) -> pd.Series:
    try:
        numeric = pd.to_numeric(series, errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Feature '{feature_name}' contains non-numeric values") from exc

    values = numeric.to_numpy()
    if np.isinf(values[~np.isnan(values)]).any():
        raise ValueError(f"Feature '{feature_name}' contains infinite values")
    return numeric


def numeric_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Calculate PSI for a numeric feature, including missing values as a separate bin."""
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Both samples must contain at least one row")
    if bins < 2:
        raise ValueError("bins must be at least 2")

    reference = _as_numeric(reference, "reference")
    current = _as_numeric(current, "current")
    reference_valid = reference.dropna().to_numpy()
    current_valid = current.dropna().to_numpy()
    if reference_valid.size == 0:
        raise ValueError("Reference sample must contain non-missing numeric values")

    if np.all(reference_valid == reference_valid[0]):
        constant = reference_valid[0]
        reference_counts = np.array([
            np.sum(reference_valid == constant),
            np.sum(reference_valid != constant),
            reference.isna().sum(),
        ])
        current_counts = np.array([
            np.sum(current_valid == constant),
            np.sum(current_valid != constant),
            current.isna().sum(),
        ])
    else:
        quantiles = np.linspace(0, 1, bins + 1)
        edges = np.unique(np.quantile(reference_valid, quantiles))
        edges[0], edges[-1] = -np.inf, np.inf
        reference_counts = np.histogram(reference_valid, bins=edges)[0]
        current_counts = np.histogram(current_valid, bins=edges)[0]
        reference_counts = np.append(reference_counts, reference.isna().sum())
        current_counts = np.append(current_counts, current.isna().sum())

    return _psi_from_counts(reference_counts, current_counts)


def _as_categories(series: pd.Series) -> pd.Series:
    return series.map(lambda value: "<MISSING>" if pd.isna(value) else str(value))


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    """Calculate PSI for a categorical feature over the union of categories."""
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Both samples must contain at least one row")

    reference = _as_categories(reference)
    current = _as_categories(current)
    categories = sorted(set(reference).union(current))
    reference_counts = reference.value_counts().reindex(categories, fill_value=0).to_numpy()
    current_counts = current.value_counts().reindex(categories, fill_value=0).to_numpy()
    return _psi_from_counts(reference_counts, current_counts)


def drift_status(psi: float, warning: float = 0.1, alert: float = 0.25) -> str:
    """Map a PSI value to a configurable drift status."""
    if not np.isfinite(psi) or psi < 0:
        raise ValueError("psi must be a finite non-negative number")
    if not 0 <= warning < alert:
        raise ValueError("Thresholds must satisfy 0 <= warning < alert")
    if psi >= alert:
        return "alert"
    if psi >= warning:
        return "warning"
    return "stable"


def compare_datasets(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    bins: int = 10,
    warning: float = 0.1,
    alert: float = 0.25,
) -> dict:
    """Build a JSON-serializable drift report for selected features."""
    if reference.empty or current.empty:
        raise ValueError("Reference and current datasets must not be empty")
    duplicated = set(numeric_features).intersection(categorical_features)
    if duplicated:
        raise ValueError(f"Features declared as both numeric and categorical: {sorted(duplicated)}")
    if not numeric_features and not categorical_features:
        raise ValueError("Select at least one feature for monitoring")

    features = list(numeric_features) + list(categorical_features)
    missing = [name for name in features if name not in reference or name not in current]
    if missing:
        raise ValueError(f"Features missing from one of the datasets: {missing}")

    report: dict = {}
    for name, feature_type in [
        *[(name, "numeric") for name in numeric_features],
        *[(name, "categorical") for name in categorical_features],
    ]:
        psi = (
            numeric_psi(reference[name], current[name], bins=bins)
            if feature_type == "numeric"
            else categorical_psi(reference[name], current[name])
        )
        report[name] = {
            "type": feature_type,
            "psi": round(psi, 6),
            "status": drift_status(psi, warning=warning, alert=alert),
            "reference_missing_share": round(float(reference[name].isna().mean()), 6),
            "current_missing_share": round(float(current[name].isna().mean()), 6),
        }

    overall = max(
        (item["status"] for item in report.values()),
        key=lambda status: _STATUS_PRIORITY[status],
    )
    return {
        "summary": {
            "reference_rows": len(reference),
            "current_rows": len(current),
            "overall_status": overall,
            "warnings": sum(item["status"] == "warning" for item in report.values()),
            "alerts": sum(item["status"] == "alert" for item in report.values()),
        },
        "features": report,
    }
