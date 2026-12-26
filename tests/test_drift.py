import numpy as np
import pandas as pd
import pytest

from ml_drift_monitor import (
    categorical_psi,
    compare_datasets,
    drift_status,
    numeric_psi,
)


def test_identical_numeric_samples_have_zero_psi() -> None:
    sample = pd.Series(np.arange(100, dtype=float))
    assert numeric_psi(sample, sample.copy()) == pytest.approx(0.0)


def test_numeric_shift_triggers_alert() -> None:
    reference = pd.Series(np.linspace(0, 100, 1_000))
    current = pd.Series(np.linspace(100, 200, 1_000))
    psi = numeric_psi(reference, current)
    assert psi > 0.25
    assert drift_status(psi) == "alert"


def test_categorical_shift_is_detected() -> None:
    reference = pd.Series(["a"] * 900 + ["b"] * 100)
    current = pd.Series(["a"] * 100 + ["b"] * 900)
    assert categorical_psi(reference, current) > 1.0


def test_missing_values_are_included_in_numeric_drift() -> None:
    reference = pd.Series(np.arange(100, dtype=float))
    current = pd.Series([np.nan] * 100)
    psi = numeric_psi(reference, current)
    assert drift_status(psi) == "alert"


def test_constant_numeric_reference_is_supported() -> None:
    reference = pd.Series([5.0] * 100)
    current = pd.Series([5.0] * 50 + [6.0] * 50)
    assert numeric_psi(reference, current) > 0.25


def test_dataset_report_is_json_serializable() -> None:
    reference = pd.DataFrame({"value": np.arange(100), "group": ["a"] * 100})
    current = pd.DataFrame({"value": np.arange(100, 200), "group": ["b"] * 100})
    report = compare_datasets(reference, current, ["value"], ["group"])

    assert report["summary"]["overall_status"] == "alert"
    assert report["summary"]["alerts"] == 2
    assert report["features"]["value"]["type"] == "numeric"
    assert report["features"]["group"]["type"] == "categorical"


def test_unknown_feature_raises_clear_error() -> None:
    frame = pd.DataFrame({"value": [1, 2, 3]})
    with pytest.raises(ValueError, match="Features missing"):
        compare_datasets(frame, frame, ["unknown"], [])
