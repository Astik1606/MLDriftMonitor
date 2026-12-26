"""Generate a small reproducible dataset with intentional drift."""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)
    output_dir = Path(__file__).resolve().parent

    reference = pd.DataFrame({
        "amount": rng.normal(100, 15, 2_000),
        "segment": rng.choice(["retail", "business"], 2_000, p=[0.8, 0.2]),
    })
    current = pd.DataFrame({
        "amount": rng.normal(125, 20, 2_000),
        "segment": rng.choice(["retail", "business"], 2_000, p=[0.45, 0.55]),
    })
    current.loc[current.index[:100], "amount"] = np.nan

    reference.to_csv(output_dir / "reference.csv", index=False)
    current.to_csv(output_dir / "current.csv", index=False)
    print(f"Example datasets written to {output_dir}")


if __name__ == "__main__":
    main()
