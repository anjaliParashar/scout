#!/usr/bin/env python3
"""
scripts/nuplan/plot_model_comparison.py
-----------------------------------------
2×2 grid of t-SNE panels — one per method (SCOUT, BNN-CV, Random, IS).

Each panel shows:
  Background : vis_idx scenarios coloured by ground-truth closed_loop_TTC
  Hulls      : tight failure mode clusters (conservative convex hull on core pts)
               with dominant scenario_type labels reported per cluster
  Scatter    : ALL selected points for that method, shown as prominent stars

t-SNE uses exactly the same convention as 1_mi_test.py:
  choose_vis_indices(n, anchor_idx=[], max_points, random_state)
  get_or_compute_tsne(X_all[vis_idx], cache_path, perplexity, random_state)

So vis_idx covers at most --tsne-max-points rows, randomly sampled but
consistently seeded — identical across every script in the project.

Failure mode reporting
----------------------
For each hull cluster, the top-3 most frequent scenario_type values among
the failure points inside that cluster are printed and annotated on the plot.

Example
-------
python scripts/nuplan/plot_tsne_model_error.py \
    --tsne-cache     /home/anjali/real_sim/scripts/nuplan_AL/outputs/tsne_Z.pkl \
    --results-dir    outputs/nuplan/baselines \
    --methods        scout bnn_cv random is bams_encoded\
    --method-labels  "Our" "BNN-CV" "Random" "IS" "BAMS"\
    --output-dir     outputs/nuplan/paper_plots \
    --failure-quantile 0.03 \
    --n-failure-modes  6 \
    --core-quantile    0.70 \
    --n-init           50

python scripts/nuplan/plot_tsne_model_error.py     --tsne-cache     /home/anjali/real_sim/scripts/nuplan_AL/outputs/tsne_Z.pkl     --results-dir    outputs/nuplan/baselines     --methods  scout bnn_cv random is  bams_encoded   --method-labels  "SCOUT (ours)" "BNN-CV" "Random" "IS" "BAMS"    --output-dir     outputs/nuplan/paper_plots     --failure-quantile 0.03     --n-failure-modes  5    --core-quantile    0.30     --n-init           1000
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from utils.nuplan.data_utils import (
    load_and_prepare, build_concatenated_embedding, DEFAULT_PARQUET
)
from utils.nuplan.tsne_utils  import get_or_compute_tsne, choose_vis_indices
from utils.nuplan.al_utils    import add_common_args


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

_METHOD_COLOR = {
    "scout":   "#e41a1c",
    "bnn_cv":  "#4daf4a",
    "random":  "#999999",
    "is":      "#ff7f00",
}

_FAILURE_COLORS = [
    "#e41a1c", "#377eb8", "#4daf4a",
    "#984ea3", "#ff7f00", "#a65628",
    "#f781bf", "#999999",
]


def _method_color(name):
    return _METHOD_COLOR.get(name, "#333333")


def _save(fig, path, dpi=200):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Conservative hull helpers
# ---------------------------------------------------------------------------

def _hull_core(pts: np.ndarray, core_quantile: float) -> np.ndarray:
    """Keep only the inner core_quantile fraction of pts by distance from centroid."""
    if len(pts) < 4:
        return pts
    centre = pts.mean(axis=0)
    dists  = np.linalg.norm(pts - centre, axis=1)
    thresh = np.quantile(dists, core_quantile)
    core   = pts[dists <= thresh]
    return core if len(core) >= 3 else pts


def _draw_hull(ax, pts, color, alpha_fill=0.22, lw=2.0):
    if len(pts) < 3:
        ax.scatter(pts[:, 0], pts[:, 1], c=color, s=20, alpha=0.2, zorder=3)
        return
    try:
        hull  = ConvexHull(pts)
        verts = pts[hull.vertices]
        verts = np.vstack([verts, verts[0]])
        ax.fill(verts[:, 0], verts[:, 1],
                color='grey', alpha=alpha_fill, zorder=2)
        ax.plot(verts[:, 0], verts[:, 1],
                color='black', lw=lw, alpha=0.85, zorder=3)
    except Exception:
        ax.scatter(pts[:, 0], pts[:, 1], c=color, s=20, alpha=0.5, zorder=3)


# ---------------------------------------------------------------------------
# Failure mode detection with scenario_type reporting
# ---------------------------------------------------------------------------

def find_failure_modes(
    Z:             np.ndarray,    # (|vis|, 2)
    y_target:      np.ndarray,    # (N,)
    vis_idx:       np.ndarray,    # (|vis|,)
    df:            pd.DataFrame,  # full dataframe, indexed 0..N-1
    n_modes:       int   = 6,
    fail_quantile: float = 0.03,
    core_quantile: float = 0.70,
    scenario_type_col: str = "scenario_type",
    seed:          int   = 0,
) -> list:
    """
    Find `n_modes` tight failure clusters in t-SNE space using ground-truth y_target.

    Returns list of dicts:
        pts       : (F_k, 2) all failure pts in this cluster
        hull_pts  : conservative subset for hull drawing
        color     : hex string
        label     : e.g. "Mode 1 (n=312)"
        top_types : list of (scenario_type, count) — top 3 most frequent
        centroid  : (2,) t-SNE centroid
    """
    y_vis    = y_target[vis_idx]
    thresh   = np.quantile(y_vis, fail_quantile)
    fail_loc = np.where(y_vis <= thresh)[0]   # local indices into vis_idx/Z

    print(f"[INFO] Failure threshold γ={thresh:.4f}  "
          f"({len(fail_loc)} pts = bottom {fail_quantile*100:.0f}%)")

    if len(fail_loc) < n_modes * 3:
        n_modes = max(1, len(fail_loc) // 3)
        print(f"[WARN] Reduced n_modes to {n_modes}")

    Z_fail = Z[fail_loc]
    km     = KMeans(n_clusters=n_modes, random_state=seed, n_init="auto",
                    max_iter=500)
    labels = km.fit_predict(Z_fail)

    modes = []
    for k in range(n_modes):
        mask      = labels == k
        pts       = Z_fail[mask]
        hull_pts  = _hull_core(pts, core_quantile)

        # Scenario types for these failure points
        global_fail_idx = vis_idx[fail_loc[mask]]
        top_types = []
        if scenario_type_col in df.columns:
            types = df.iloc[global_fail_idx][scenario_type_col].value_counts()
            top_types = list(zip(types.index[:3].tolist(),
                                 types.values[:3].tolist()))

        area = 0.0
        if len(hull_pts) >= 3:
            try:
                area = ConvexHull(hull_pts).volume
            except Exception:
                pass

        modes.append(dict(
            pts        = pts,
            hull_pts   = hull_pts,
            area       = area,
            n          = int(mask.sum()),
            centroid   = pts.mean(axis=0),
            top_types  = top_types,
        ))

    # Sort by area descending (most spatially dominant first)
    modes.sort(key=lambda m: m["area"], reverse=True)
    for i, m in enumerate(modes):
        m["color"] = _FAILURE_COLORS[i % len(_FAILURE_COLORS)]
        m["label"] = f"Mode {i+1} (n={m['n']})"

    # Print scenario type report
    print("\n[INFO] Dominant scenario types per failure mode:")
    for m in modes:
        types_str = ", ".join(f"{t}({c})" for t, c in m["top_types"])
        print(f"  {m['label']:20s}  {types_str}")

    return modes


# ---------------------------------------------------------------------------
# Single panel plot
# ---------------------------------------------------------------------------

def plot_panel(
    ax,
    Z:             np.ndarray,
    y_target:      np.ndarray,
    vis_idx:       np.ndarray,
    train_idx:     np.ndarray,   # global indices selected by this method
    failure_modes: list,
    method_name:   str,
    method_label:  str,
    fail_quantile: float,
):
    """Draw one t-SNE panel for a single method."""
    vis_map = {g: l for l, g in enumerate(vis_idx)}

    # ── Background: ground-truth TTC ──────────────────────────────────────
    y_vis = y_target[vis_idx]
    
    vmin  = np.quantile(y_vis, 0.01)
    vmax  = np.quantile(y_vis, 0.99)
    Z_fail = np.array([z for z,y in zip(Z,y_target) if y<=0.1])
    # ax.scatter(
    #     Z_fail[:, 0], Z_fail[:, 1],
    #     c=y_vis, cmap="RdYlGn",      # low TTC (failure) = red
    #     s=8, alpha=0.05, zorder=1,
    #     vmin=vmin, vmax=vmax, rasterized=True,
    # )
    # ax.scatter(
    #     Z_fail[:, 0], Z_fail[:, 1],    # low TTC (failure) = red
    #     s=8, alpha=0.05, zorder=1,
    #     vmin=vmin, vmax=vmax, rasterized=True,
    # )

    # ── Failure mode hulls ─────────────────────────────────────────────────
    for mode in failure_modes:
        _draw_hull(ax, mode["hull_pts"], color=mode["color"],
                   alpha_fill=0.22, lw=1.8)
        # Annotate centroid with top scenario type (abbreviated)
        if mode["top_types"]:
            top = mode["top_types"][0][0]
            # shorten long type names
            short = top.replace("stationary_in_traffic", "stationary")
            short = short.replace("near_", "nr_")
            short = short[:22]
            ax.text(
                mode["centroid"][0], mode["centroid"][1],
                short, fontsize=4.5, ha="center", va="center",
                color="black", zorder=5,
                bbox=dict(fc="white", ec="none", alpha=0.55, pad=0.5),
            )

    # ── Selected points: all, shown as prominent stars ────────────────────
    valid_train = train_idx[train_idx < len(y_target)]
    sel_local   = np.array([vis_map[g] for g in valid_train if g in vis_map],
                            dtype=int)
    col = _method_color(method_name)

    if len(sel_local) > 0:
        ax.scatter(
            Z[sel_local, 0], Z[sel_local, 1],
            c=col, marker="*",
            s=200, edgecolors="black", lw=0.5,
            zorder=8, alpha=1.0,
        )

    # ── Labels ────────────────────────────────────────────────────────────
    ax.set_title(f"{method_label}", fontsize=20, pad=4)
    # ax.set_xlabel("t-SNE 1", fontsize=20)
    # ax.set_ylabel("t-SNE 2", fontsize=20)
    ax.tick_params(labelsize=15)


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

    # ── Build X_all ────────────────────────────────────────────────────────
    print("[INFO] Building embedding…")
    X_raw = build_concatenated_embedding(df)
    X_all = StandardScaler().fit_transform(
        np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    )

    # ── t-SNE — exactly as in 1_mi_test.py ────────────────────────────────
    # choose_vis_indices with empty anchor → pure random subsample, seeded
    tsne_max = args.tsne_max_points if args.tsne_max_points > 0 else n
    vis_idx  = choose_vis_indices(n, np.array([], int),
                                  tsne_max, args.random_state)

    Z = get_or_compute_tsne(
        X_all[vis_idx],
        cache_path      = Path(args.tsne_cache),
        perplexity      = args.perplexity,
        random_state    = args.random_state,
        force_recompute = args.force_tsne,
    )
    print(f"[INFO] t-SNE: {Z.shape} for {len(vis_idx):,} vis points")

    # ── Failure modes ──────────────────────────────────────────────────────
    print("[INFO] Finding failure modes…")
    failure_modes = find_failure_modes(
        Z                 = Z,
        y_target          = y_target,
        vis_idx           = vis_idx,
        df                = df,
        n_modes           = args.n_failure_modes,
        fail_quantile     = args.failure_quantile,
        core_quantile     = args.core_quantile,
        scenario_type_col = args.scenario_type_col,
        seed              = args.random_state,
    )

    # ── Load method train indices ──────────────────────────────────────────
    results_dir = Path(args.results_dir)
    methods     = args.methods
    labels      = (args.method_labels if args.method_labels
                   else methods)

    method_data = {}
    for method in methods:
        idx_path = results_dir / method / "train_indices.npy"
        if not idx_path.exists():
            print(f"[WARN] {method}: train_indices.npy not found, skipping")
            continue
        idx = np.load(idx_path)
        idx = idx[idx < n]
        method_data[method] = idx
        print(f"[INFO] {method}: {len(idx)} indices")

    if not method_data:
        print("[ERROR] No method data found.")
        return

    # ── Build 2×2 (or 1×n) grid ───────────────────────────────────────────
    breakpoint()
    n_methods = len(method_data)
    ncols = min(2, n_methods)
    nrows = (n_methods + ncols - 1) // ncols
    fig, axes = plt.subplots(1,5,
                              figsize=(20,4))
    axes_flat = np.array(axes).ravel() if n_methods > 1 else [axes]

    label_map = dict(zip(methods, labels))

    for i, (method, train_idx) in enumerate(method_data.items()):
        ax = axes_flat[i]
        plot_panel(
            ax            = ax,
            Z             = Z,
            y_target      = y_target,
            vis_idx       = vis_idx,
            train_idx     = train_idx,
            failure_modes = failure_modes,
            method_name   = method,
            method_label  = label_map.get(method, method),
            fail_quantile = args.failure_quantile,
        )

    # Hide unused axes
    for ax in axes_flat[n_methods:]:
        ax.set_visible(False)

    # ── Shared legend ──────────────────────────────────────────────────────
    legend_handles = []
    for mode in failure_modes:
        legend_handles.append(
            Patch(facecolor=mode["color"], alpha=0.5, label=mode["label"])
        )
    for method, train_idx in method_data.items():
        ml = label_map.get(method, method)
        legend_handles.append(
            Line2D([0], [0], marker="*", color="w",
                   markerfacecolor=_method_color(method),
                   markeredgecolor="black", markeredgewidth=0.5,
                   markersize=12, label=f"{ml} selected")
        )

    # fig.legend(handles=legend_handles,
            #    loc="lower center", ncol=min(6, len(legend_handles)),
            #    fontsize=8, framealpha=0.9,
            #    bbox_to_anchor=(0.5, -0.02))

    # Shared colourbar
    sm = plt.cm.ScalarMappable(
        cmap="RdYlGn",
        norm=mcolors.Normalize(
            vmin=np.quantile(y_target[vis_idx], 0.01),
            vmax=np.quantile(y_target[vis_idx], 0.99),
        )
    )
    sm.set_array([])
    # cbar_ax = fig.add_axes([1.01, 0.15, 0.015, 0.7])
    # cb = fig.colorbar(sm, cax=cbar_ax)
    # cb.set_label("Closed Loop TTC (ground truth)", fontsize=15)
    # cb.ax.tick_params(labelsize=15)

    suptitle = (
        f"t-SNE: method selections vs failure modes  "
        f"(bottom-{int(args.failure_quantile*100)}% TTC, "
        f"{args.n_failure_modes} clusters)"
    )
    # fig.suptitle(suptitle, fontsize=11, y=1.01)
    # plt.tight_layout()
    _save(fig, out_dir / "tsne_methods_failures.pdf")
    _save(fig, out_dir / "tsne_methods_failures.png")
    print(f"\n[DONE]  outputs → {out_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="2×2 t-SNE grid: method selections vs failure mode hulls."
    )
    add_common_args(p)   # provides --parquet, --random-state, --tsne-cache,
                         # --tsne-max-points, --perplexity, --force-tsne,
                         # --output-dir, --target-col, --cv-col,
                         # --scenario-type-col

    p.add_argument("--results-dir",      type=str, required=True,
                   help="Root dir with one sub-dir per method")
    p.add_argument("--methods",          type=str, nargs="+",
                   default=["scout", "bnn_cv", "random", "is"])
    p.add_argument("--method-labels",    type=str, nargs="+", default=[],
                   help="Display labels matching --methods order")
    p.add_argument("--n-failure-modes",  type=int,   default=6,
                   help="Number of failure clusters (more = tighter hulls)")
    p.add_argument("--failure-quantile", type=float, default=0.03,
                   help="Bottom quantile of TTC defining failure scenarios")
    p.add_argument("--core-quantile",    type=float, default=0.70,
                   help="Inner fraction of cluster kept for hull (lower=tighter)")

    # Backward-compat stubs (no longer used)
    p.add_argument("--scout-dir",        type=str, default="")
    p.add_argument("--n-init",           type=int, default=50)
    p.add_argument("--model-star-dir",   type=str, default="")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
