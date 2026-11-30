import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
SPLIT_PATH = PROJECT_ROOT / "results" / "split_indices.npz"
OUTPUT_PATH = PROJECT_ROOT / "results" / "data_quality_summary.json"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    class_counts = df["Class"].value_counts().sort_index()
    summary = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": {
            str(index): int(count)
            for index, count in class_counts.items()
        },
        "fraud_fraction": float(class_counts.get(1, 0) / len(df)),
        "expected_columns_present": all(
            column in df.columns
            for column in ["Time", "Amount", "Class"]
            + [f"V{number}" for number in range(1, 29)]
        ),
    }

    if SPLIT_PATH.exists():
        with np.load(SPLIT_PATH) as split:
            summary["split_rows"] = {
                name: int(len(split[f"{name}_idx"]))
                for name in ("train", "validation", "test")
            }
            summary["random_seed"] = 42

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
