#!/usr/bin/env python3
"""
scripts/nuplan/plot_model_comparison.py
-----------------------------------------
Two-panel evaluation figure:

Panel A — MSE vs model* as a function of training set size
    For each method (SCOUT, BNN-RS, BNN-IS, BAMS) compute the mean squared
    error between that method's BNN predictions and model*'s predictions,
    evaluated on ALL N scenarios.  Plotted as a bar chart or curve.

Panel B — t-SNE with dominant failure modes + SCOUT selected points
    1. Identify 3 dominant failure modes: cluster the bottom-5% TTC
       scenarios in t-SNE space via k-means with k=3.  Choose the 3
       clusters that (a) cover the widest spatial extent and (b) are
       collectively non-overlapping.  Draw each as a shaded convex hull.
    2. Overlay the SCOUT-selected scenarios as scatter points, coloured
       by their y_target value.
    3. Background shows all N scenarios coloured by model* prediction.

Directory structure expected
-----------------------------
  --model-star-dir  : contains model_star_preds.npy, model_star_std.npy
  --results-dir/<method>/preds_mean.npy   : BNN predictions on all N
  --results-dir/<method>/train_indices.npy: indices used for training

Example
-------
python scripts/nuplan/plot_model_comparison.py \
    --tsne-cache       outputs/tsne_Z.pkl \
    --model-star-dir   outputs/nuplan/model_star \
    --results-dir      outputs/nuplan/baselines \
    --methods          scout bnn_rs bnn_is bnn_cv bams_encoded \
    --scout-dir        outputs/nuplan/baselines/scout \
    --output-dir       outputs/nuplan/paper_plots \
    --failure-quantile 0.05
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Patch
from scipy.spatial import ConvexHull
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from utils.nuplan.data_utils  import load_and_prepare, build_concatenated_embedding, DEFAULT_PARQUET
from utils.nuplan.tsne_utils  import get_or_compute_tsne, choose_vis_indices
from utils.nuplan.al_utils    import add_common_args
from utils.nuplan.bnn_utils   import (
    HeteroBNNEmbedding, train_bnn, batched_posterior_draws,
)


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

_METHOD_STYLE = {
    "scout":        dict(color="#e41a1c", label="SCOUT (ours)", marker="*",  ms=7),
    "bnn_rs":       dict(color="#999999", label="BNN-RS",        marker="o",  ms=5),
    "bnn_is":       dict(color="#ff7f00", label="BNN-IS",        marker="s",  ms=5),
    "bams_encoded": dict(color="#377eb8", label="BAMS",          marker="^",  ms=5),
    "random":       dict(color="#aaaaaa", label="Random",        marker="o",  ms=5),
}
_FAILURE_COLORS = ["#e41a1c", "#377eb8", "#4daf4a"]   # one per failure mode

def _style(name):
    return _METHOD_STYLE.get(name,
           dict(color="black", label=name, marker="D", ms=5))

def _save(fig, path, dpi=200):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Train BNN and predict on all N (used when preds_mean.npy is absent)
# ---------------------------------------------------------------------------

def _train_and_predict(
    X_all:     "np.ndarray",
    y_target:  "np.ndarray",
    train_idx: "np.ndarray",
    device:    str,
    epochs:    int  = 1200,
    dropout:   float = 0.10,
    n_draws:   int  = 50,
    batch_size: int = 4096,
) -> "np.ndarray":
    """Train a BNN on train_idx subset and return (N,) mean predictions."""
    import torch
    print(f"    Training BNN on {len(train_idx)} scenarios  (epochs={epochs})…",
          flush=True)
    model = HeteroBNNEmbedding(
        input_dim=X_all.shape[1], p_drop=dropout
    ).to(device)
    train_bnn(model, X_all[train_idx].astype("float32"),
              y_target[train_idx].astype("float32"),
              epochs=epochs, device=device)
    print(f"    Predicting on {len(X_all):,} scenarios…", flush=True)
    draws = batched_posterior_draws(model, X_all.astype("float32"),
                                    n_draws=n_draws, device=device,
                                    batch_size=batch_size)
    return draws.mean(axis=0)   # (N,)


# ---------------------------------------------------------------------------
# Panel A — MSE vs model*
# ---------------------------------------------------------------------------

def compute_mse_vs_model_star(
    model_star_preds: np.ndarray,      # (N,)
    method_preds:     np.ndarray,      # (N,)
    train_idx:        np.ndarray,      # indices used for training (for info)
) -> float:
    """MSE between method predictions and model* predictions on all N points."""
    if model_star_preds.shape != method_preds.shape:
        raise ValueError(
            f"Shape mismatch: model_star_preds={model_star_preds.shape} vs "
            f"method_preds={method_preds.shape}.  "
            f"model* was likely trained on a different (unfiltered) dataset.  "
            f"Retrain model* with --remove-unknown so both use the same {method_preds.shape[0]} rows."
        )
    return float(np.mean((method_preds - model_star_preds) ** 2))


def plot_mse_panel(
    mse_dict:   dict,   # {method_name: mse_value}
    n_train_dict: dict, # {method_name: n_train_scenarios}
    ax,
):
    """
    Bar chart: MSE vs model* per method.
    Lower is better — the method whose subset predictions match model*
    most closely has the best coverage of the full data distribution.
    """
    methods = list(mse_dict.keys())
    mses    = [mse_dict[m] for m in methods]
    colors  = [_style(m)["color"] for m in methods]
    labels  = [f"{_style(m)['label']}\n(n={n_train_dict.get(m,'?')})"
               for m in methods]

    x = np.arange(len(methods))
    bars = ax.bar(x, mses, color=colors, width=0.6, edgecolor="white", lw=0.8)

    # Annotate bars with MSE value
    for bar, mse in zip(bars, mses):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(mses) * 0.01,
                f"{mse:.4f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("MSE vs model* predictions", fontsize=10)
    ax.set_title("Prediction quality vs oracle (model*)\n"
                 "(lower = subset predictions match full-data model better)",
                 fontsize=10)
    ax.set_ylim(0, max(mses) * 1.18)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------------------
# Panel B — dominant failure modes + SCOUT points on t-SNE
# ---------------------------------------------------------------------------

def _convex_hull_area(pts: np.ndarray) -> float:
    """Area of the convex hull of pts (2-D)."""
    if len(pts) < 3:
        return 0.0
    try:
        return ConvexHull(pts).volume   # in 2-D, .volume = area
    except Exception:
        return 0.0


def find_dominant_failure_modes(
    Z:             np.ndarray,   # (|vis|, 2) t-SNE coords of vis_idx points
    y_target:      np.ndarray,   # (N,) full y_target
    vis_idx:       np.ndarray,   # (|vis|,) global indices of t-SNE points
    n_modes:       int   = 3,
    fail_quantile: float = 0.05,
    seed:          int   = 0,
) -> list:
    """
    Find `n_modes` dominant failure mode clusters in t-SNE space.

    Procedure:
      1. Identify failure scenarios: y_target[vis_idx] <= quantile threshold.
      2. Run k-means with k = n_modes on the failure points in t-SNE space.
      3. Return clusters sorted by spatial extent (convex hull area) descending
         so the most spatially dominant modes come first.

    Returns list of dicts: {center, pts, hull_pts, label, n}
    """
    y_vis    = y_target[vis_idx]
    thresh   = np.quantile(y_vis, fail_quantile)
    fail_loc = np.where(y_vis <= thresh)[0]     # local indices into vis_idx

    if len(fail_loc) < n_modes * 3:
        print(f"[WARN] Too few failure points ({len(fail_loc)}) "
              f"for {n_modes} modes. Reducing n_modes.")
        n_modes = max(1, len(fail_loc) // 3)

    Z_fail = Z[fail_loc]   # (F, 2)
    km     = KMeans(n_clusters=n_modes, random_state=seed, n_init="auto")
    labels = km.fit_predict(Z_fail)

    modes = []
    for k in range(n_modes):
        pts = Z_fail[labels == k]
        modes.append(dict(
            center = km.cluster_centers_[k],
            pts    = pts,
            area   = _convex_hull_area(pts),
            label  = f"Failure mode {k+1}",
            n      = len(pts),
            global_idx = vis_idx[fail_loc[labels == k]],
        ))

    # Sort by area descending — most spatially dominant first
    modes.sort(key=lambda m: m["area"], reverse=True)
    for i, m in enumerate(modes):
        m["label"] = f"Failure mode {i+1}  (n={m['n']})"
    return modes


def _draw_convex_hull(ax, pts, color, alpha=0.15, lw=1.5):
    """Draw a filled convex hull around pts."""
    if len(pts) < 3:
        ax.scatter(pts[:, 0], pts[:, 1], c=color, s=15, alpha=0.5, zorder=3)
        return
    try:
        hull = ConvexHull(pts)
        verts = pts[hull.vertices]
        verts = np.vstack([verts, verts[0]])   # close
        ax.fill(verts[:, 0], verts[:, 1],
                color=color, alpha=alpha, zorder=2)
        ax.plot(verts[:, 0], verts[:, 1],
                color=color, lw=lw, alpha=0.7, zorder=3)
    except Exception:
        ax.scatter(pts[:, 0], pts[:, 1], c=color, s=15, alpha=0.5, zorder=3)


def plot_tsne_panel(
    ax,
    Z:                np.ndarray,    # (|vis|, 2) t-SNE
    y_target:         np.ndarray,    # (N,) full
    vis_idx:          np.ndarray,    # (|vis|,) global
    model_star_preds: np.ndarray,    # (N,)
    scout_train_idx:  np.ndarray,    # global indices of SCOUT selected points
    failure_modes:    list,          # output of find_dominant_failure_modes
    fail_quantile:    float = 0.05,
):
    """
    t-SNE panel:
      Background: all vis_idx points, coloured by model* prediction (grey scale)
      Shaded hulls: 3 dominant failure mode clusters (coloured)
      Scatter overlay: SCOUT-selected points, coloured by y_target
    """
    # Background: model* predictions
    y_vis_star = model_star_preds[vis_idx]
    sc_bg = ax.scatter(
        Z[:, 0], Z[:, 1],
        c=y_vis_star, cmap="YlOrRd_r",    # low TTC = dark red
        s=1.5, alpha=0.3, zorder=1,
        vmin=np.quantile(y_vis_star, 0.02),
        vmax=np.quantile(y_vis_star, 0.98),
    )
    plt.colorbar(sc_bg, ax=ax, label="model* predicted TTC", fraction=0.03, pad=0.02)

    # Failure mode convex hulls
    for i, mode in enumerate(failure_modes):
        color = _FAILURE_COLORS[i % len(_FAILURE_COLORS)]
        _draw_convex_hull(ax, mode["pts"], color=color, alpha=0.18, lw=2.0)

    # SCOUT selected points
    # Map scout_train_idx to t-SNE local indices (only those in vis_idx)
    vis_set = {g: l for l, g in enumerate(vis_idx)}
    scout_local = np.array(
        [vis_set[g] for g in scout_train_idx if g in vis_set], dtype=int
    )
    if len(scout_local) > 0:
        y_scout = y_target[vis_idx[scout_local]]
        sc_scout = ax.scatter(
            Z[scout_local, 0], Z[scout_local, 1],
            c=y_scout, cmap="YlOrRd_r",
            s=35, marker="*", edgecolors="black", lw=0.4,
            zorder=6,
            vmin=np.quantile(y_target[vis_idx], 0.02),
            vmax=np.quantile(y_target[vis_idx], 0.98),
        )

    # Legend
    legend_handles = [
        Patch(facecolor=_FAILURE_COLORS[i], alpha=0.5,
              label=mode["label"])
        for i, mode in enumerate(failure_modes)
    ] + [
        plt.scatter([], [], marker="*", c="gold", edgecolors="black",
                    lw=0.4, s=60, label=f"SCOUT selected (n={len(scout_local)})")
    ]
    ax.legend(handles=legend_handles, fontsize=7, loc="upper right",
              framealpha=0.85)
    ax.set_title(
        "t-SNE: SCOUT selections vs dominant failure modes\n"
        "(background = model* predicted TTC; hulls = failure clusters)",
        fontsize=10,
    )
    ax.set_xlabel("t-SNE 1", fontsize=9)
    ax.set_ylabel("t-SNE 2", fontsize=9)
    ax.tick_params(labelsize=7)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────
    print("[INFO] Loading parquet…")
    df = load_and_prepare(
        DEFAULT_PARQUET, args.target_col, args.cv_col,
        args.scenario_type_col, remove_unknown=True,
    )
    y_target = df[args.target_col].to_numpy(np.float64)
    n        = len(df)
    print(f"[INFO] {n:,} scenarios")

    # ── t-SNE ─────────────────────────────────────────────────────────────
    X_raw = build_concatenated_embedding(df)
    X_all = StandardScaler().fit_transform(
        np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    )
    tsne_max = args.tsne_max_points if args.tsne_max_points > 0 else n
    vis_idx  = choose_vis_indices(n, np.array([], int), tsne_max, args.random_state)
    Z        = get_or_compute_tsne(
        X_all[vis_idx],
        cache_path      = Path(args.tsne_cache),
        perplexity      = args.perplexity,
        random_state    = args.random_state,
        force_recompute = False,
    )
    print(f"[INFO] t-SNE: {len(vis_idx):,} points")

    # ── model* predictions ────────────────────────────────────────────────
    ms_dir = Path(args.model_star_dir)
    model_star_preds = np.load(ms_dir / "model_star_preds.npy")
    print(f"[INFO] model* preds loaded: {model_star_preds.shape}")

    # ── Load per-method predictions and train indices ─────────────────────
    results_dir  = Path(args.results_dir)
    mse_dict     = {}
    n_train_dict = {}

    import torch
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    for method in args.methods:
        method_dir = results_dir / method
        preds_path = method_dir / "preds_mean.npy"
        idx_path   = method_dir / "train_indices.npy"

        if not idx_path.exists():
            print(f"[WARN] {method}: train_indices.npy not found, skipping")
            continue

        train_idx = np.load(idx_path)
        # Keep only in-bounds indices
        valid = train_idx[train_idx < n]
        if len(valid) < len(train_idx):
            print(f"  [WARN] {method}: dropped {len(train_idx)-len(valid)} "
                  f"out-of-bounds indices")

        print(f"[INFO] {method}  n_train={len(valid)}", flush=True)

        if preds_path.exists():
            preds = np.load(preds_path)
            if preds.shape[0] != n:
                print(f"  [WARN] {method}: preds shape {preds.shape} != "
                      f"dataset size {n} — retraining BNN…")
                preds = _train_and_predict(
                    X_all.astype(np.float32), y_target.astype(np.float32),
                    valid, device,
                    epochs=args.bnn_epochs, dropout=args.dropout,
                    n_draws=args.n_draws, batch_size=args.batch_size,
                )
                np.save(preds_path, preds)
        else:
            print(f"  [INFO] {method}: preds_mean.npy not found — "
                  f"training BNN on {len(valid)} scenarios…")
            preds = _train_and_predict(
                X_all.astype(np.float32), y_target.astype(np.float32),
                valid, device,
                epochs=args.bnn_epochs, dropout=args.dropout,
                n_draws=args.n_draws, batch_size=args.batch_size,
            )
            np.save(preds_path, preds)
            print(f"  [INFO] {method}: saved preds_mean.npy for future runs")

        mse = compute_mse_vs_model_star(model_star_preds, preds, valid)
        breakpoint()
        mse_dict[method]     = mse
        n_train_dict[method] = len(valid)
        print(f"  {method:15s}  n_train={len(valid):5d}  MSE={mse:.6f}")

    if not mse_dict:
        print("[ERROR] No method data loaded.")
        return

    # ── SCOUT train indices for Panel B ───────────────────────────────────
    scout_dir   = Path(args.scout_dir)
    scout_idx   = np.load(scout_dir / "train_indices.npy")
    scout_idx   = scout_idx[scout_idx < n]

    # ── Dominant failure modes ────────────────────────────────────────────
    print("[INFO] Finding dominant failure modes…")
    failure_modes = find_dominant_failure_modes(
        Z             = Z,
        y_target      = y_target,
        vis_idx       = vis_idx,
        n_modes       = args.n_failure_modes,
        fail_quantile = args.failure_quantile,
        seed          = args.random_state,
    )
    for m in failure_modes:
        print(f"  {m['label']}  area={m['area']:.2f}  n={m['n']}")

    # ── Combined figure ───────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    plot_mse_panel(mse_dict, n_train_dict, axes[0])
    plot_tsne_panel(
        ax                = axes[1],
        Z                 = Z,
        y_target          = y_target,
        vis_idx           = vis_idx,
        model_star_preds  = model_star_preds,
        scout_train_idx   = scout_idx,
        failure_modes     = failure_modes,
        fail_quantile     = args.failure_quantile,
    )

    fig.suptitle("SCOUT evaluation: prediction quality and failure coverage",
                 fontsize=12, y=1.01)
    # plt.tight_layout()
    _save(fig, out_dir / "model_comparison.pdf")
    _save(fig, out_dir / "model_comparison.png")

    # Individual panels
    fig_a, ax_a = plt.subplots(figsize=(7, 4.5))
    plot_mse_panel(mse_dict, n_train_dict, ax_a)
    # plt.tight_layout()
    _save(fig_a, out_dir / "panel_mse.pdf")

    fig_b, ax_b = plt.subplots(figsize=(8, 7))
    plot_tsne_panel(
        ax=ax_b, Z=Z, y_target=y_target, vis_idx=vis_idx,
        model_star_preds=model_star_preds,
        scout_train_idx=scout_idx,
        failure_modes=failure_modes,
        fail_quantile=args.failure_quantile,
    )
    # plt.tight_layout()
    _save(fig_b, out_dir / "panel_tsne_failures.pdf")

    print(f"\n[DONE]  outputs → {out_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--model-star-dir",    type=str, required=True,
                   help="Directory containing model_star_preds.npy")
    p.add_argument("--results-dir",       type=str, required=True,
                   help="Root dir containing one sub-dir per method")
    p.add_argument("--scout-dir",         type=str, required=True,
                   help="Directory containing SCOUT train_indices.npy for Panel B")
    p.add_argument("--methods",           type=str, nargs="+",
                   default=["scout", "bnn_rs", "bnn_is", "bams_encoded"],
                   help="Methods to include in Panel A MSE comparison")
    p.add_argument("--bnn-epochs",      type=int,   default=1200,
                   help="BNN training epochs when preds_mean.npy is absent")
    p.add_argument("--n-draws",          type=int,   default=50,
                   help="MC-dropout draws for BNN prediction")
    p.add_argument("--n-failure-modes",   type=int,   default=3,
                   help="Number of dominant failure mode clusters for Panel B")
    p.add_argument("--failure-quantile",  type=float, default=0.05,
                   help="Bottom quantile of TTC defining failure scenarios")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
