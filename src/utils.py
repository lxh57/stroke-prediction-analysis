from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed" / "stroke_cleaned.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
RESULTS_PATH = OUTPUTS_DIR / "results.txt"


def ensure_output_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_data() -> pd.DataFrame:
    return pd.read_csv(DATA_RAW)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned[cleaned["gender"] != "Other"].reset_index(drop=True)
    bmi_median = cleaned["bmi"].median()
    cleaned["bmi"] = cleaned["bmi"].fillna(bmi_median)
    return cleaned


def get_numeric_array(df: pd.DataFrame) -> np.ndarray:
    numeric = df[["age", "avg_glucose_level", "bmi"]].to_numpy(dtype=float)
    col_medians = np.nanmedian(numeric, axis=0)
    inds = np.where(np.isnan(numeric))
    if inds[0].size:
        numeric[inds] = np.take(col_medians, inds[1])
    return numeric


def train_test_split_numpy(
    x: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(x.shape[0])
    rng.shuffle(indices)
    split = int(x.shape[0] * (1 - test_ratio))
    train_idx, test_idx = indices[:split], indices[split:]
    return x[train_idx], x[test_idx], y[train_idx], y[test_idx]
