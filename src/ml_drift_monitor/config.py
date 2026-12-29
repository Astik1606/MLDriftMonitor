"""YAML configuration for reproducible monitoring runs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _string_list(value: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"'{field_name}' must be a list of strings")
    return tuple(value)


def _optional_path(value: Any, base_dir: Path) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Output paths must be non-empty strings")
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def _required_path(data: dict, field_name: str, base_dir: Path) -> Path:
    value = data.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' must be a non-empty path")
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


@dataclass(frozen=True)
class MonitorConfig:
    reference: Path
    current: Path
    numeric_features: tuple[str, ...] = ()
    categorical_features: tuple[str, ...] = ()
    bins: int = 10
    warning: float = 0.1
    alert: float = 0.25
    json_output: Path | None = None
    html_output: Path | None = None

    def __post_init__(self) -> None:
        if isinstance(self.bins, bool) or not isinstance(self.bins, int) or self.bins < 2:
            raise ValueError("'bins' must be an integer greater than or equal to 2")
        if not 0 <= self.warning < self.alert:
            raise ValueError("Thresholds must satisfy 0 <= warning < alert")

    @classmethod
    def from_yaml(cls, path: Path) -> "MonitorConfig":
        path = path.resolve()
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError("Monitoring config must be a YAML mapping")

        thresholds = data.get("thresholds", {})
        outputs = data.get("outputs", {})
        if not isinstance(thresholds, dict) or not isinstance(outputs, dict):
            raise TypeError("'thresholds' and 'outputs' must be YAML mappings")

        base_dir = path.parent
        return cls(
            reference=_required_path(data, "reference", base_dir),
            current=_required_path(data, "current", base_dir),
            numeric_features=_string_list(data.get("numeric_features", []), "numeric_features"),
            categorical_features=_string_list(
                data.get("categorical_features", []), "categorical_features"
            ),
            bins=data.get("bins", 10),
            warning=float(thresholds.get("warning", 0.1)),
            alert=float(thresholds.get("alert", 0.25)),
            json_output=_optional_path(outputs.get("json"), base_dir),
            html_output=_optional_path(outputs.get("html"), base_dir),
        )
