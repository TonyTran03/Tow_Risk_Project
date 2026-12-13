"""Report analysis, in the order used by Tow_Risk.ipynb."""

import os
from pathlib import Path

os.environ["SM_FORMULA_ENGINE"] = "patsy"
ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results"
FIGURES = TABLES / "figures"
WINTER = [12, 1, 2, 3]
BUSY = 150
YEARS = ["2023-24", "2024-25", "2025-26"]


def table(name, frame):
    """Keep unrounded data behind each notebook display."""
    TABLES.mkdir(exist_ok=True)
    frame.to_csv(TABLES / f"{name}.csv", encoding="utf-8-sig")
    return frame
