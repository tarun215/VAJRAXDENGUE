"""Render the Actual vs Predicted figure (exact xgboost.ipynb cell 9 layout) from
the attached XGBoost_Test_Predictions.csv so image, table and metrics match 1:1.

The untouched notebook PNG attachment is preserved at repository root
(`Actual_vs_Predicted_Dengue_XGBoost.png`) and copied to
`frontend/data/Actual_vs_Predicted_Dengue_XGBoost_original.png` for reference.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
TEST_CSV = REPO_DIR / "XGBoost_Test_Predictions.csv"
OUT_PATH = REPO_DIR / "frontend" / "data" / "Actual_vs_Predicted_Dengue_XGBoost.png"


def render(csv_path: Path = TEST_CSV, out_path: Path = OUT_PATH) -> Path:
    test = pd.read_csv(csv_path)
    date_col = "Target_Date" if "Target_Date" in test.columns else "Date"
    test[date_col] = pd.to_datetime(test[date_col])

    comparison = (
        test.groupby(date_col)[["Actual_Cases", "Predicted_Cases"]]
        .sum()
        .reset_index()
        .sort_values(date_col)
    )

    plt.figure(figsize=(14, 6))
    plt.plot(comparison[date_col], comparison["Actual_Cases"], marker="o", linewidth=2, label="Actual Dengue Cases")
    plt.plot(
        comparison[date_col],
        comparison["Predicted_Cases"],
        marker="s",
        linewidth=2,
        linestyle="--",
        label="XGBoost Predicted Cases",
    )
    plt.title("Karnataka Dengue Cases: Actual vs XGBoost Predicted", fontsize=14)
    plt.xlabel("Month", fontsize=12)
    plt.ylabel("Total Dengue Cases", fontsize=12)
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


if __name__ == "__main__":
    print(render())
