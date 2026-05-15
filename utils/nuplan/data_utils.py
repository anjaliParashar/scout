#!/usr/bin/env python3
"""
utils/data_utils.py
-------------------
Data loading, embedding parsing, and feature-matrix construction.
Shared by all three scripts.
"""

import ast
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBEDDING_COLS = [
    "embedding_agent_ego",
    "embedding_agent_avg",
    "embedding_road_avg",
]

DEFAULT_PARQUET = (
    "/home/anjali/real_sim/datasets/nuplan_combined_features_and_metrics.parquet"
)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 7) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_parquet(path: str) -> pd.DataFrame:
    """Load a parquet file; tries pyarrow then fastparquet."""
    try:
        return pd.read_parquet(path, engine="pyarrow")
    except Exception as e:
        print(f"[WARN] pyarrow failed ({e}); trying fastparquet …")
        return pd.read_parquet(path, engine="fastparquet")


# ---------------------------------------------------------------------------
# Embedding parsing
# ---------------------------------------------------------------------------

def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value))


def parse_embedding_cell(x) -> np.ndarray:
    """Convert a DataFrame cell (array / list / str) to a 1-D float array."""
    if isinstance(x, np.ndarray):
        arr = x
    elif isinstance(x, (list, tuple)):
        arr = np.asarray(x)
    elif isinstance(x, str):
        x = x.strip()
        try:
            arr = np.asarray(ast.literal_eval(x))
        except Exception:
            try:
                arr = np.asarray(json.loads(x))
            except Exception as exc:
                raise ValueError(
                    f"Could not parse embedding string: {x[:100]}"
                ) from exc
    else:
        raise ValueError(f"Unsupported embedding cell type: {type(x)}")
    return np.asarray(arr, dtype=float).reshape(-1)


def embedding_column_to_matrix(df: pd.DataFrame, col: str) -> np.ndarray:
    """Convert one vector-valued DataFrame column to an (n, d) float matrix."""
    if col not in df.columns:
        raise ValueError(f"Column not found: {col}")
    non_null = df[col].dropna()
    if len(non_null) == 0:
        raise ValueError(f"Column '{col}' has no non-null values.")
    dim = len(parse_embedding_cell(non_null.iloc[0]))
    X = np.zeros((len(df), dim), dtype=float)
    for i, val in enumerate(df[col].values):
        if _is_missing(val):
            X[i] = np.nan
            continue
        vec = parse_embedding_cell(val)
        if len(vec) != dim:
            raise ValueError(
                f"Inconsistent dim in '{col}' row {i}: "
                f"expected {dim}, got {len(vec)}"
            )
        X[i] = vec
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    nan_r, nan_c = np.where(np.isnan(X))
    X[nan_r, nan_c] = col_means[nan_c]
    return X


def build_concatenated_embedding(
    df: pd.DataFrame,
    cols: list = EMBEDDING_COLS,
) -> np.ndarray:
    """Concatenate embedding columns into a single (n, d_total) matrix."""
    parts = []
    for col in cols:
        M = embedding_column_to_matrix(df, col)
        print(f"[INFO]   {col}: {M.shape}")
        parts.append(M)
    X = np.concatenate(parts, axis=1)
    print(f"[INFO] X_embed shape: {X.shape}")
    return X


# ---------------------------------------------------------------------------
# Full data-prep pipeline (used by all three scripts)
# ---------------------------------------------------------------------------

def load_and_prepare(
    parquet_path: str,
    target_col: str,
    cv_col: str,
    scenario_type_col: str = "scenario_type",
    remove_unknown: bool = True,
) -> pd.DataFrame:
    """
    Load parquet, optionally drop 'unknown' scenario types, then drop rows
    with non-finite target or CV column values.
    Returns a clean DataFrame ready for embedding extraction.
    """
    df = load_parquet(parquet_path)
    print(f"[INFO] Loaded {df.shape[0]:,} rows × {df.shape[1]} cols")

    if remove_unknown and scenario_type_col in df.columns:
        before = len(df)
        df = df[df[scenario_type_col] != "unknown"].reset_index(drop=True)
        print(f"[INFO] Removed 'unknown' scenario_type: {before:,} → {len(df):,}")

    required = EMBEDDING_COLS + [target_col, cv_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df[cv_col]     = pd.to_numeric(df[cv_col],     errors="coerce")
    finite_mask = (
        np.isfinite(df[target_col].to_numpy(float))
        & np.isfinite(df[cv_col].to_numpy(float))
    )
    before = len(df)
    df = df.loc[finite_mask].dropna(
        subset=[target_col, cv_col]
    ).reset_index(drop=True)
    print(f"[INFO] Dropped non-finite rows: {before:,} → {len(df):,}")
    if len(df) == 0:
        raise ValueError("No rows remain after filtering. Check TTC columns.")
    return df
