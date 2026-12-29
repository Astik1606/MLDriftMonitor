"""Command-line interface for ML Drift Monitor."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from ml_drift_monitor.config import MonitorConfig
from ml_drift_monitor.drift import compare_datasets
from ml_drift_monitor.reporting import write_html_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare reference and current CSV datasets using PSI."
    )
    parser.add_argument("--config", type=Path, help="YAML monitoring configuration")
    parser.add_argument("--reference", type=Path, help="Reference CSV dataset")
    parser.add_argument("--current", type=Path, help="Current CSV dataset")
    parser.add_argument("--numeric", nargs="+", help="Numeric feature names")
    parser.add_argument("--categorical", nargs="+", help="Categorical feature names")
    parser.add_argument("--bins", type=int, help="Number of numeric quantile bins")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report")
    parser.add_argument("--html-output", type=Path, help="Optional path for the HTML report")
    return parser


def resolve_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> MonitorConfig:
    if args.config:
        config = MonitorConfig.from_yaml(args.config)
    else:
        if not args.reference or not args.current:
            parser.error("--reference and --current are required unless --config is used")
        config = MonitorConfig(reference=args.reference, current=args.current)

    overrides = {
        field: value
        for field, value in {
            "reference": args.reference,
            "current": args.current,
            "numeric_features": tuple(args.numeric) if args.numeric is not None else None,
            "categorical_features": (
                tuple(args.categorical) if args.categorical is not None else None
            ),
            "bins": args.bins,
            "json_output": args.output,
            "html_output": args.html_output,
        }.items()
        if value is not None
    }
    return replace(config, **overrides)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        config = resolve_config(args, parser)
        report = compare_datasets(
            reference=pd.read_csv(config.reference),
            current=pd.read_csv(config.current),
            numeric_features=config.numeric_features,
            categorical_features=config.categorical_features,
            bins=config.bins,
            warning=config.warning,
            alert=config.alert,
        )
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if config.json_output:
        config.json_output.write_text(rendered + "\n", encoding="utf-8")
    if config.html_output:
        write_html_report(report, config.html_output)
    print(rendered)


if __name__ == "__main__":
    main()
