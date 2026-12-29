"""Command-line interface for ML Drift Monitor."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml_drift_monitor.drift import compare_datasets
from ml_drift_monitor.reporting import write_html_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare reference and current CSV datasets using PSI."
    )
    parser.add_argument("--reference", type=Path, required=True, help="Reference CSV dataset")
    parser.add_argument("--current", type=Path, required=True, help="Current CSV dataset")
    parser.add_argument("--numeric", nargs="+", default=[], help="Numeric feature names")
    parser.add_argument("--categorical", nargs="+", default=[], help="Categorical feature names")
    parser.add_argument("--bins", type=int, default=10, help="Number of numeric quantile bins")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report")
    parser.add_argument("--html-output", type=Path, help="Optional path for the HTML report")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = compare_datasets(
        reference=pd.read_csv(args.reference),
        current=pd.read_csv(args.current),
        numeric_features=args.numeric,
        categorical_features=args.categorical,
        bins=args.bins,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.html_output:
        write_html_report(report, args.html_output)
    print(rendered)


if __name__ == "__main__":
    main()
