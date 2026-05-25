#!/usr/bin/env python3
"""
scripts/nuplan/0_visualize_sim_real.py
---------------------------------------
Side-by-side t-SNE scatter of the nuplan dataset coloured by:
  Left  panel : open_loop_ttc  (proxy / sim metric)
  Right panel : closed_loop_ttc (real system metric)

Data loading pipeline from 0_visualize.py:
  load_parquet → build_concatenated_embedding → StandardScaler

t-SNE convention from 1_mi_test.py:
  choose_vis_indices(n, [], tsne_max, random_state)
  get_or_compute_tsne(X_all[vis_idx], cache_path, perplexity, random_state)

Plotting from 1_mi_test.py / plot_utils.py:
  plot_continuous(tsne_df, col, path, title, cmap, ...)
  Both panels built as a single figure so axes are identical.

Example
-------
python scripts/nuplan/0_visualize_sim_real.py \
    --tsne-cache /home/anjali/real_sim/scripts/nuplan_AL/outputs/tsne_Z.pkl \
    --output-dir outputs/nuplan/vis
"""

import argparse
import ast
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from utils.nuplan.tsne_utils import get_or_compute_tsne, choose_vis_indices
from utils.nuplan.al_utils   import add_common_args


# ---------------------------------------------------------------------------
# Data loading — from 0_visualize.py
# ---------------------------------------------------------------------------

EMBEDDING_COLS = [
    "embedding_agent_ego",
    "embedding_agent_avg",
    "embedding_road_avg",
]


def load_parquet(path: str) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, engine="pyarrow")
    except Exception:
        return pd.read_parquet(path, engine="fastparquet")


def parse_embedding_cell(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        arr = x
    elif isinstance(x, (list, tuple)):
        arr = np.asarray(x)
    elif isinstance(x, str):
        x = x.strip()
        try:
            arr = np.asarray(ast.literal_eval(x))
        except Exception:
            arr = np.asarray(json.loads(x))
    else:
        raise ValueError(f"Unsupported embedding cell type: {type(x)}")
    return np.asarray(arr, dtype=float).reshape(-1)


def embedding_column_to_matrix(df: pd.DataFrame, col: str) -> np.ndarray:
    non_null = df[col].dropna()
    if len(non_null) == 0:
        raise ValueError(f"Column has no non-null values: {col}")
    dim = len(parse_embedding_cell(non_null.iloc[0]))
    X   = np.zeros((len(df), dim), dtype=float)
    for i, value in enumerate(df[col].values):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            X[i, :] = np.nan
            continue
        vec = parse_embedding_cell(value)
        if len(vec) != dim:
            raise ValueError(
                f"Inconsistent embedding dim in '{col}' row {i}: "
                f"expected {dim}, got {len(vec)}."
            )
        X[i, :] = vec
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    nan_r, nan_c = np.where(np.isnan(X))
    X[nan_r, nan_c] = col_means[nan_c]
    return X


def build_concatenated_embedding(
    df: pd.DataFrame,
    embedding_cols=EMBEDDING_COLS,
) -> np.ndarray:
    """Concatenate embedding columns into (n, d) matrix."""
    parts = []
    for col in embedding_cols:
        if col not in df.columns:
            print(f"[WARN] Embedding column not found: {col} — skipping")
            continue
        parts.append(embedding_column_to_matrix(df, col))
    if not parts:
        raise ValueError("No embedding columns found.")
    return np.concatenate(parts, axis=1)


def remove_unknown_scenario_types(df: pd.DataFrame,
                                   col: str = "scenario_type") -> pd.DataFrame:
    if col not in df.columns:
        return df
    mask  = df[col].astype(str).str.lower() != "unknown"
    n_bef = len(df)
    df    = df[mask].reset_index(drop=True)
    print(f"[INFO] Removed 'unknown' scenario_type: {n_bef:,} → {len(df):,}")
    return df


# ---------------------------------------------------------------------------
# Plotting — consistent with 1_mi_test.py / plot_utils.py
# ---------------------------------------------------------------------------

def _scatter_continuous(ax, Z, vals, cmap, vmin, vmax):
    """
    Scatter Z coloured by vals — same style as plot_utils._scatter_continuous.
    """
    valid = np.isfinite(vals)
    sc = ax.scatter(
        Z[valid, 0], Z[valid, 1],
        c=vals[valid], cmap=cmap,
        s=14, alpha=0.30, vmin=vmin, vmax=vmax,
        rasterized=True,
    )
    if (~valid).any():
        ax.scatter(
            Z[~valid, 0], Z[~valid, 1],
            s=8, alpha=0.15, color="lightgray", rasterized=True,
        )
    return sc


def _finish_ax(ax, title):
    """Match plot_utils._finish style."""
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("t-SNE 1", fontsize=9)
    ax.set_ylabel("t-SNE 2", fontsize=9)
    ax.tick_params(labelsize=7)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load ─────────────────────────────────────────────────────────────
    print(f"[INFO] Loading {args.parquet} …")
    df = load_parquet(args.parquet)
    print(f"[INFO] Loaded df shape={df.shape}")

    # Filter unknown scenario types (matches 1_mi_test.py)
    if args.remove_unknown:
        df = remove_unknown_scenario_types(df, args.scenario_type_col)

    # Drop non-finite rows on target/cv columns (matches 1_mi_test.py)
    for col in [args.closed_loop_col, args.open_loop_col]:
        if col in df.columns:
            before = len(df)
            df = df[np.isfinite(df[col].to_numpy(np.float64))].reset_index(drop=True)
            print(f"[INFO] Dropped non-finite rows on {col}: {before:,} → {len(df):,}")

    y_real = df[args.closed_loop_col].to_numpy(np.float64)
    y_sim  = df[args.open_loop_col].to_numpy(np.float64)
    n      = len(df)
    print(f"[INFO] {n:,} scenarios")
    print(f"  real TTC: [{y_real.min():.3f}, {y_real.max():.3f}]  "
          f"mean={y_real.mean():.3f}")
    print(f"  sim  TTC: [{y_sim.min():.3f}, {y_sim.max():.3f}]  "
          f"mean={y_sim.mean():.3f}")

    # ── Embedding (same pipeline as 0_visualize.py) ───────────────────────
    print("[INFO] Building concatenated embedding …")
    X_embed = build_concatenated_embedding(df, EMBEDDING_COLS)
    X_all   = StandardScaler().fit_transform(
        np.nan_to_num(X_embed, nan=0.0, posinf=0.0, neginf=0.0)
    )
    print(f"[INFO] X_all shape: {X_all.shape}")

    # ── t-SNE — identical to 1_mi_test.py ────────────────────────────────
    tsne_max = args.tsne_max_points if args.tsne_max_points > 0 else n
    vis_idx  = choose_vis_indices(
        n, np.array([], int), tsne_max, args.random_state
    )
    print(f"[INFO] vis_idx: {len(vis_idx):,} points")

    Z = get_or_compute_tsne(
        X_all[vis_idx],
        cache_path      = Path(args.tsne_cache),
        perplexity      = args.perplexity,
        random_state    = args.random_state,
        force_recompute = args.force_tsne,
    )
    print(f"[INFO] t-SNE shape: {Z.shape}")

    y_real_vis = y_real[vis_idx]
    y_sim_vis  = y_sim[vis_idx]

    # ── Shared colour scale (union of both distributions) ─────────────────
    all_vals = np.concatenate([y_real_vis, y_sim_vis])
    all_vals = all_vals[np.isfinite(all_vals)]
    vmin = float(np.quantile(all_vals, 0.01))
    vmax = float(np.quantile(all_vals, 0.99))
    cmap = "RdYlGn"    # red = low TTC (failure), green = high TTC (safe)

    # ── Figure 1: side-by-side sim vs real ───────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    sc_sim = _scatter_continuous(axes[0], Z, y_sim_vis,  cmap, vmin, vmax)
    _finish_ax(
        axes[0],
        f"Sim (proxy): {args.open_loop_col}\n"
        f"({len(vis_idx):,} scenarios)",
    )

    sc_real = _scatter_continuous(axes[1], Z, y_real_vis, cmap, vmin, vmax)
    _finish_ax(
        axes[1],
        f"Real system: {args.closed_loop_col}\n"
        f"({len(vis_idx):,} scenarios)",
    )
    axes[1].set_ylabel("")

    # Shared colourbar — identical to plot_utils.plot_continuous style
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    sm   = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.tolist(), fraction=0.025, pad=0.02)
    cbar.set_label(
        "TTC (s) — shared scale  [red = low TTC / failure,  green = safe]",
        fontsize=10,
    )
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "t-SNE: sim (open-loop) vs real (closed-loop) TTC\n"
        "same scenario space, same colour scale — differences reveal sim/real gap",
        fontsize=12, y=1.01,
    )
    # plt.tight_layout()
    for ext in ("pdf", "png"):
        p = out / f"tsne_sim_vs_real.{ext}"
        fig.savefig(p, dpi=250, bbox_inches="tight")
        print(f"[INFO] Saved: {p}")
    plt.close(fig)

    # ── Figure 2: sim/real gap  Δ = real − sim ───────────────────────────
    gap       = y_real_vis - y_sim_vis
    valid_gap = np.isfinite(gap)
    vg = float(np.max(np.abs(
        np.quantile(gap[valid_gap], [0.01, 0.99])
    )))

    fig2, ax2 = plt.subplots(figsize=(10, 8))
    sc_gap = _scatter_continuous(
        ax2, Z[valid_gap], gap[valid_gap],
        cmap="coolwarm", vmin=-vg, vmax=vg,
    )
    cbar2 = fig2.colorbar(sc_gap, ax=ax2, fraction=0.03, pad=0.02)
    cbar2.set_label(
        "Δ TTC = closed_loop − open_loop\n"
        "blue = sim overestimates danger  |  red = sim underestimates danger",
        fontsize=8,
    )
    cbar2.ax.tick_params(labelsize=7)
    _finish_ax(
        ax2,
        "Sim/real gap  Δ TTC = closed_loop − open_loop\n"
        "(zero = sim perfectly predicts real)",
    )
    # plt.tight_layout()
    for ext in ("pdf", "png"):
        p = out / f"tsne_sim_real_gap.{ext}"
        fig2.savefig(p, dpi=250, bbox_inches="tight")
        print(f"[INFO] Saved: {p}")
    plt.close(fig2)

    # ── Summary ───────────────────────────────────────────────────────────
    fail_thresh = args.failure_threshold
    corr = float(np.corrcoef(
        y_sim_vis[valid_gap], y_real_vis[valid_gap]
    )[0, 1])
    print(f"\n[SUMMARY]")
    print(f"  Sim  TTC:  mean={y_sim_vis.mean():.4f}  std={y_sim_vis.std():.4f}  "
          f"failure_frac(<={fail_thresh})={np.mean(y_sim_vis <= fail_thresh):.3f}")
    print(f"  Real TTC:  mean={y_real_vis.mean():.4f}  std={y_real_vis.std():.4f}  "
          f"failure_frac(<={fail_thresh})={np.mean(y_real_vis <= fail_thresh):.3f}")
    print(f"  Pearson corr(sim, real): {corr:.4f}")
    print(f"\n[DONE]  outputs → {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description=(
            "Side-by-side t-SNE: sim vs real TTC scatter. "
            "Data loading from 0_visualize.py, t-SNE/plotting from 1_mi_test.py."
        )
    )
    add_common_args(p)   # provides --parquet, --tsne-cache, --tsne-max-points,
                         # --perplexity, --force-tsne, --random-state,
                         # --output-dir, --scenario-type-col

    p.add_argument(
        "--closed-loop-col", type=str, default="closed_loop_ttc",
        help="Column for real (closed-loop) TTC",
    )
    p.add_argument(
        "--open-loop-col",   type=str, default="open_loop_ttc",
        help="Column for sim (open-loop) TTC",
    )
    p.add_argument(
        "--failure-threshold", type=float, default=0.43,
        help="TTC threshold for failure fraction summary",
    )
    p.add_argument(
        "--remove-unknown", action="store_true",
        help="Remove rows where scenario_type == 'unknown'",
    )
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
