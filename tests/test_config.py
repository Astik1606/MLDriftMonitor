from pathlib import Path

import pandas as pd
import pytest

from ml_drift_monitor.config import MonitorConfig
from ml_drift_monitor.drift import compare_datasets


def test_load_yaml_config_and_resolve_relative_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "monitoring.yaml"
    config_path.write_text(
        """
reference: data/reference.csv
current: data/current.csv
numeric_features: [amount]
categorical_features: [segment]
bins: 8
thresholds: {warning: 0.15, alert: 0.4}
outputs: {json: reports/drift.json, html: reports/drift.html}
""",
        encoding="utf-8",
    )

    config = MonitorConfig.from_yaml(config_path)
    assert config.reference == tmp_path / "data/reference.csv"
    assert config.current == tmp_path / "data/current.csv"
    assert config.numeric_features == ("amount",)
    assert config.categorical_features == ("segment",)
    assert config.bins == 8
    assert config.warning == 0.15
    assert config.alert == 0.4
    assert config.json_output == tmp_path / "reports/drift.json"


def test_invalid_thresholds_are_rejected() -> None:
    with pytest.raises(ValueError, match="Thresholds"):
        MonitorConfig(
            reference=Path("reference.csv"),
            current=Path("current.csv"),
            warning=0.5,
            alert=0.25,
        )


def test_compare_datasets_uses_custom_thresholds() -> None:
    frame = pd.DataFrame({"group": ["a"] * 90 + ["b"] * 10})
    current = pd.DataFrame({"group": ["a"] * 80 + ["b"] * 20})
    report = compare_datasets(
        frame,
        current,
        numeric_features=[],
        categorical_features=["group"],
        warning=0.0,
        alert=10.0,
    )
    assert report["features"]["group"]["status"] == "warning"
