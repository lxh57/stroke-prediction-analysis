from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import get_numeric_array


def q1_load_numeric_array(df: pd.DataFrame) -> dict:
    arr = get_numeric_array(df)
    return {"array": arr, "shape": arr.shape, "dtype": arr.dtype}


def q2_summary_stats(arr: np.ndarray) -> dict:
    return {
        "mean": np.mean(arr, axis=0),
        "median": np.median(arr, axis=0),
        "std": np.std(arr, axis=0),
    }


def q3_minmax_scale(arr: np.ndarray) -> np.ndarray:
    mins = arr.min(axis=0)
    maxs = arr.max(axis=0)
    return (arr - mins) / (maxs - mins)


def q4_boolean_filter(df: pd.DataFrame) -> pd.DataFrame:
    avg_glucose_mean = df["avg_glucose_level"].mean()
    mask = (df["age"] > 50) & (df["avg_glucose_level"] > avg_glucose_mean)
    return df.loc[mask, ["age", "avg_glucose_level", "bmi", "stroke"]]


def q5_correlation_matrix(arr: np.ndarray) -> np.ndarray:
    return np.corrcoef(arr, rowvar=False)


def q6_pairwise_euclidean(arr: np.ndarray) -> np.ndarray:
    sq = np.sum(arr ** 2, axis=1, keepdims=True)
    distances_sq = sq + sq.T - 2 * arr @ arr.T
    distances = np.sqrt(np.maximum(distances_sq, 0))
    return distances


def q7_compare_scalers(arr: np.ndarray) -> dict:
    mins = arr.min(axis=0)
    maxs = arr.max(axis=0)
    minmax = (arr - mins) / (maxs - mins)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    zscore = (arr - mean) / std
    return {
        "minmax_mean": minmax.mean(axis=0),
        "minmax_std": minmax.std(axis=0),
        "zscore_mean": zscore.mean(axis=0),
        "zscore_std": zscore.std(axis=0),
    }


def q8_cosine_similarity(arr: np.ndarray, idx_a: int = 0, idx_b: int = 1) -> float:
    a = arr[idx_a]
    b = arr[idx_b]
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom)


def q9_pca_projection(arr: np.ndarray) -> dict:
    centered = arr - arr.mean(axis=0)
    cov = np.cov(centered, rowvar=False)
    eig_vals, eig_vecs = np.linalg.eigh(cov)
    order = np.argsort(eig_vals)[::-1]
    top_vecs = eig_vecs[:, order[:2]]
    projected = centered @ top_vecs
    return {"eigenvalues": eig_vals[order], "components": top_vecs, "projected": projected}


def q10_batch_means(arr: np.ndarray, batch_size: int = 256) -> np.ndarray:
    batches = np.array_split(arr, int(np.ceil(arr.shape[0] / batch_size)))
    means = np.vstack([batch.mean(axis=0) for batch in batches])
    return means
