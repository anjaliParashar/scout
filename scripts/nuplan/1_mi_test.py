#!/usr/bin/env python3
"""
scripts/1_mi_test.py
--------------------
Test the support-state MI logic by varying which region of the dataset
seeds the initial support D_0.

New capability: --initial-region controls how the initial N-point support is
chosen, so you can verify that MI correctly scores high for novel regions and
low inside the already-covered support.

Modes
-----
  random        Uniform random sample (baseline, mirrors original script).
  low_target    The n_sample scenarios with LOWEST closed_loop_TTC
                (i.e. the failure region).
  high_target   The n_sample scenarios with HIGHEST closed_loop_TTC.
  cluster_k     All scenarios in KMeans cluster --cluster-k-index.
  scenario_type All scenarios matching --scenario-type-value.

t-SNE is always loaded from / saved to the shared cache (--tsne-cache) so
that 2_bnn_test and 3_combine plots land on identical axes.

Example
-------
# Baseline
python scripts/1_mi_test.py --initial-region random --n-sample 200

# Seed support from failure region; expect high MI elsewhere
python scripts/1_mi_test.py --initial-region low_target --n-sample 200

# Seed from a single KMeans cluster
python scripts/1_mi_test.py --initial-region cluster_k --cluster-k-index 3
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.data_utils  import set_seed, load_and_prepare, build_concatenated_embedding
from utils.tsne_utils  import get_or_compute_tsne, choose_vis_indices
from utils.mi_utils    import fit_support_and_compute_mi
from utils.al_utils    import add_common_args, compute_hooks
from utils.plot_utils  import plot_continuous, plot_categorical


# ---------------------------------------------------------------------------
# Region-selection helpers
# ---------------------------------------------------------------------------

def _select_initial(df, y_target, X_all, args, rng) -> np.ndarray:
    """
    Return `args.n_sample` global indices for D_0 based on --initial-region.
    """
    n        = len(df)
    n_sample = min(args.n_sample, n)
    mode     = args.initial_region

    if mode == "random":
        return rng.choice(n, n_sample, replace=False)

    elif mode == "low_target":
        return np.argsort(y_target)[:n_sample]

    elif mode == "high_target":
        return np.argsort(y_target)[-n_sample:]

    elif mode == "cluster_k":
        k_total = max(args.n_clusters, args.cluster_k_index + 1)
        km      = KMeans(n_clusters=k_total, random_state=args.random_state,
                         n_init="auto")
        labels  = km.fit_predict(X_all)
        idx     = np.where(labels == args.cluster_k_index)[0]
        if len(idx) == 0:
            print(f"[WARN] Cluster {args.cluster_k_index} empty; falling back to random.")
            return rng.choice(n, n_sample, replace=False)
        return idx if len(idx) <= n_sample else rng.choice(idx, n_sample, replace=False)

    elif mode == "scenario_type":
        col = args.scenario_type_col
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not in DataFrame.")
        idx = np.where((df[col] == args.scenario_type_value).to_numpy())[0]
        if len(idx) == 0:
            print(f"[WARN] No rows matching '{args.scenario_type_value}'; "
                  "falling back to random.")
            return rng.choice(n, n_sample, replace=False)
        return idx if len(idx) <= n_sample else rng.choice(idx, n_sample, replace=False)

    else:
        raise ValueError(f"Unknown --initial-region: {mode!r}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    set_seed(args.random_state)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load & embed ─────────────────────────────────────────────────────────
    print(f"\n[INFO] Loading {args.parquet}")
    df = load_and_prepare(
        args.parquet, args.target_col, args.cv_col,
        args.scenario_type_col, remove_unknown=True,
    )
    y_target = df[args.target_col].to_numpy(np.float64)
    n        = len(df)

    X_raw = build_concatenated_embedding(df)
    X_all = StandardScaler().fit_transform(
        np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    )

    # ── Shared t-SNE (covers vis_idx rows) ───────────────────────────────────
    tsne_max = args.tsne_max_points if args.tsne_max_points > 0 else n
    # Use a stable vis_idx (random but seeded) so the cache is reusable
    rng_vis  = np.random.default_rng(args.random_state)
    vis_idx  = choose_vis_indices(n, np.array([], int), tsne_max, args.random_state)

    Z = get_or_compute_tsne(
        X_all[vis_idx],
        cache_path=Path(args.tsne_cache),
        perplexity=args.perplexity,
        random_state=args.random_state,
        force_recompute=args.force_tsne,
    )
    print(f"[INFO] t-SNE shape: {Z.shape}  (covers {len(vis_idx):,} vis points)")

    # ── Initial support ───────────────────────────────────────────────────────
    rng           = np.random.default_rng(args.random_state + 1)
    initial_global = _select_initial(df, y_target, X_all, args, rng)

    # Map to local (vis) indices for flagging
    g2l           = {g: l for l, g in enumerate(vis_idx)}
    init_in_vis   = np.array([g2l[g] for g in initial_global if g in g2l], int)
    initial_mask  = np.zeros(len(vis_idx), bool)
    initial_mask[init_in_vis] = True

    print(
        f"[INFO] Initial region: '{args.initial_region}'  "
        f"size={len(initial_global)},  "
        f"TTC range [{y_target[initial_global].min():.4g}, "
        f"{y_target[initial_global].max():.4g}]"
    )

    # ── Compute MI for all vis points ─────────────────────────────────────────
    X_support = X_all[initial_global]
    X_vis     = X_all[vis_idx]

    print(f"[INFO] Computing MI for {len(vis_idx):,} points …")
    mi_vals, p_r1_vals, dmin_vals, cluster_info, pZ, km = fit_support_and_compute_mi(
        X_support    = X_support,
        X_query      = X_vis,
        n_clusters   = args.n_clusters,
        radius_quantile = args.radius_quantile,
        pi_new       = args.pi_new,
        eps_exist    = args.eps_exist,
        tau_scale    = args.tau_scale,
        novelty_radius = args.novelty_radius,
        gamma        = args.gamma,
        random_state = args.random_state,
    )
    print(
        f"[INFO] MI  min={mi_vals.min():.4g}  "
        f"median={np.median(mi_vals):.4g}  max={mi_vals.max():.4g}"
    )

    # ── Hooks ─────────────────────────────────────────────────────────────────
    hook_global = compute_hooks(
        Z=Z, y_target=y_target, vis_idx=vis_idx,
        n_hooks=args.n_hooks, low_quantile=args.hook_quantile,
    )
    hook_local  = np.array([g2l[g] for g in hook_global if g in g2l], int)
    Z_hooks     = Z[hook_local] if len(hook_local) > 0 else np.empty((0, 2))

    # Save hooks so other scripts can reuse them
    np.save(out / "hook_global_idx.npy", hook_global)

    # ── Build tsne_df ─────────────────────────────────────────────────────────
    all_labels = km.predict(X_vis)
    tsne_df    = df.iloc[vis_idx].copy().reset_index(drop=True)
    tsne_df["tsne_1"]           = Z[:, 0]
    tsne_df["tsne_2"]           = Z[:, 1]
    tsne_df["mi"]               = mi_vals
    tsne_df["p_r1"]             = p_r1_vals
    tsne_df["dmin_to_support"]  = dmin_vals
    tsne_df["cluster"]          = all_labels
    tsne_df["is_initial_sample"] = initial_mask

    tsne_df.to_csv(out / "tsne_mi.csv", index=False)
    np.save(out / "vis_idx.npy", vis_idx)
    np.save(out / "initial_global_idx.npy", initial_global)
    np.save(out / "mi_vals.npy", mi_vals)

    # ── Plots ─────────────────────────────────────────────────────────────────
    kw = dict(highlight_initial=True, Z_hooks=Z_hooks)

    plot_continuous(
        tsne_df, "mi", out / "tsne_mi.png",
        rf"MI $I(Z;R_x|D_t,x)$ — initial region: {args.initial_region}",
        colorbar_label="MI", cmap="hot", **kw,
    )
    plot_continuous(
        tsne_df, "p_r1", out / "tsne_p_r1.png",
        r"$P(R_x=1)$", colorbar_label="P(R_x=1)", **kw,
    )
    plot_continuous(
        tsne_df, "dmin_to_support", out / "tsne_dmin.png",
        "Distance to nearest cluster support", colorbar_label="d_min", **kw,
    )
    plot_continuous(
        tsne_df, args.target_col, out / "tsne_target.png",
        f"Ground-truth {args.target_col}",
        colorbar_label=args.target_col, cmap="RdYlGn", **kw,
    )
    plot_categorical(
        tsne_df, "cluster", out / "tsne_cluster.png",
        "KMeans clusters on support", **kw,
    )
    if args.scenario_type_col in tsne_df.columns:
        plot_categorical(
            tsne_df, args.scenario_type_col,
            out / "tsne_scenario_type.png",
            f"Scenario type — initial region: {args.initial_region}", **kw,
        )

    print(f"\n[DONE]  Outputs → {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="Test MI with controllable initial support region."
    )
    add_common_args(p)

    # MI parameters
    p.add_argument("--n-clusters",       type=int,   default=20)
    p.add_argument("--pi-new",           type=float, default=0.18)
    p.add_argument("--eps-exist",        type=float, default=0.04)
    p.add_argument("--tau-scale",        type=float, default=1.3)
    p.add_argument("--novelty-radius",   type=float, default=0.75)
    p.add_argument("--gamma",            type=float, default=0.25)
    p.add_argument("--radius-quantile",  type=float, default=0.90)

    # Region control
    p.add_argument(
        "--initial-region", type=str, default="random",
        choices=["random", "low_target", "high_target", "cluster_k", "scenario_type"],
        help=(
            "Seeding strategy for the initial support D_0:\n"
            "  random        – uniform random (baseline)\n"
            "  low_target    – n_sample scenarios with lowest closed_loop_TTC\n"
            "  high_target   – n_sample scenarios with highest closed_loop_TTC\n"
            "  cluster_k     – scenarios in KMeans cluster --cluster-k-index\n"
            "  scenario_type – scenarios matching --scenario-type-value"
        ),
    )
    p.add_argument("--cluster-k-index",     type=int, default=0)
    p.add_argument("--scenario-type-value", type=str, default="")

    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
