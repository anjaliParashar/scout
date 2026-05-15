#!/usr/bin/env python3
"""
scripts/2_bnn_test.py
---------------------
Train a BNN surrogate on the initial random sample, compute local CV
estimates, and visualise everything on the SHARED t-SNE coordinate system
that was produced (and cached) by 1_mi_test.py.

Key changes from the original
------------------------------
*  t-SNE is loaded from the shared cache (--tsne-cache) rather than being
   recomputed, so plots land on the exact same axes as script 1 and script 3.
*  Hook points (low-TTC anchors) are loaded from the file written by
   script 1 (hook_global_idx.npy), or recomputed if absent.
*  A training-error diagnostic plot is saved alongside the t-SNE plots.

Example
-------
python scripts/2_bnn_test.py \\
    --target-col closed_loop_ttc \\
    --cv-col     open_loop_ttc   \\
    --epochs     2800            \\
    --output-dir outputs/bnn_test
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.data_utils import set_seed, load_and_prepare, build_concatenated_embedding
from utils.tsne_utils  import get_or_compute_tsne, choose_vis_indices
from utils.bnn_utils   import HeteroBNNEmbedding, train_bnn, mc_predict
from utils.cv_utils    import compute_local_cv_parallel
from utils.al_utils    import add_common_args, compute_hooks
from utils.plot_utils  import plot_continuous, plot_categorical


def main(args):
    set_seed(args.random_state)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"[INFO] device = {device}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────────
    print(f"\n[INFO] Loading {args.parquet}")
    df       = load_and_prepare(
        args.parquet, args.target_col, args.cv_col,
        args.scenario_type_col, remove_unknown=True,
    )
    y_target = df[args.target_col].to_numpy(np.float64)
    y_cv     = df[args.cv_col].to_numpy(np.float64)
    n        = len(df)

    X_raw = build_concatenated_embedding(df)
    X_all = StandardScaler().fit_transform(
        np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    )

    # ── Initial random sample ─────────────────────────────────────────────────
    rng         = np.random.default_rng(args.random_state)
    initial_idx = rng.choice(n, min(args.n_sample, n), replace=False)
    init_mask   = np.zeros(n, bool)
    init_mask[initial_idx] = True

    # ── Train BNN ─────────────────────────────────────────────────────────────
    X_tr = X_all[initial_idx]
    y_tr = y_target[initial_idx]
    print(f"\n[INFO] Training BNN on N={len(initial_idx)} initial samples …")
    model = HeteroBNNEmbedding(input_dim=X_all.shape[1], p_drop=args.dropout).to(device)
    train_bnn(model, X_tr, y_tr,
              epochs=args.epochs, lr=args.lr,
              weight_decay=args.weight_decay, device=device)

    # Training-error diagnostic
    model.eval()
    with torch.no_grad():
        mu_tr, _ = model(torch.tensor(X_tr, dtype=torch.float32, device=device))
    err = np.abs(mu_tr.cpu().numpy().squeeze() - y_tr)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(err); ax.set_title("BNN training absolute error (initial sample)")
    ax.set_xlabel("sample index"); ax.set_ylabel("|pred − true|")
    fig.savefig(out / "train_error.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── Vis indices (same stable set as script 1) ─────────────────────────────
    tsne_max = args.tsne_max_points if args.tsne_max_points > 0 else n
    vis_idx  = choose_vis_indices(n, np.array([], int), tsne_max, args.random_state)
    X_vis    = X_all[vis_idx]

    # ── Shared t-SNE ──────────────────────────────────────────────────────────
    Z = get_or_compute_tsne(
        X_vis,
        cache_path   = Path(args.tsne_cache),
        perplexity   = args.perplexity,
        random_state = args.random_state,
        force_recompute = args.force_tsne,
    )
    print(f"[INFO] t-SNE shape: {Z.shape}")

    # ── MC prediction on vis set ──────────────────────────────────────────────
    print(f"\n[INFO] MC prediction on {len(vis_idx):,} points …")
    pred_mean, pred_var, _, _, _, _ = mc_predict(
        model, X_vis, n_samples=args.mc_samples,
        device=device, batch_size=args.batch_size,
    )
    pred_std  = np.sqrt(np.maximum(pred_var, 1e-12))
    abs_error = np.abs(pred_mean - y_target[vis_idx])
    print(f"[INFO] MAE = {abs_error.mean():.4g}  "
          f"RMSE = {np.sqrt((abs_error**2).mean()):.4g}")

    # ── Local CV estimates ────────────────────────────────────────────────────
    print("\n[INFO] Computing local CV estimates …")
    cv_mean, cv_var, beta, cv_corr = compute_local_cv_parallel(
        model            = model,
        X_query          = X_vis,
        query_global_idx = vis_idx,
        X_target         = X_all,
        y_cv             = y_cv,
        n_pair_local     = args.n_pair_local,
        k_unpaired       = args.k_unpaired,
        radius           = args.cv_radius,
        fallback_k       = args.cv_fallback_k,
        n_jobs           = args.cv_n_jobs,
        device           = device,
        batch_size       = args.batch_size,
    )
    print(f"[INFO] CV mean range: [{cv_mean.min():.4g}, {cv_mean.max():.4g}]")

    # ── Hooks ─────────────────────────────────────────────────────────────────
    g2l        = {g: l for l, g in enumerate(vis_idx)}
    hook_cache = Path(args.hook_cache) if args.hook_cache else \
                 Path(args.output_dir).parent / "tsne_mi" / "hook_global_idx.npy"

    if hook_cache.exists():
        hook_global = np.load(hook_cache)
        print(f"[INFO] Loaded {len(hook_global)} hooks from {hook_cache}")
    else:
        hook_global = compute_hooks(
            Z=Z, y_target=y_target, vis_idx=vis_idx,
            n_hooks=args.n_hooks, low_quantile=args.hook_quantile,
        )
        np.save(out / "hook_global_idx.npy", hook_global)

    hook_local = np.array([g2l[g] for g in hook_global if g in g2l], int)
    Z_hooks    = Z[hook_local] if len(hook_local) > 0 else np.empty((0, 2))

    # ── Build tsne_df ─────────────────────────────────────────────────────────
    tsne_df = df.iloc[vis_idx].copy().reset_index(drop=True)
    tsne_df["tsne_1"]           = Z[:, 0]
    tsne_df["tsne_2"]           = Z[:, 1]
    tsne_df["is_initial_sample"] = init_mask[vis_idx]
    tsne_df["pred_mean"]        = pred_mean
    tsne_df["pred_std"]         = pred_std
    tsne_df["abs_error"]        = abs_error
    tsne_df["cv_mean"]          = cv_mean
    tsne_df["cv_var"]           = cv_var
    tsne_df["cv_beta"]          = beta
    tsne_df["cv_corr"]          = cv_corr

    tsne_df.to_csv(out / "tsne_bnn_cv.csv", index=False)
    np.save(out / "vis_idx.npy", vis_idx)

    # ── Save checkpoint ────────────────────────────────────────────────────────
    torch.save(
        dict(model_state_dict=model.state_dict(),
             input_dim=X_all.shape[1],
             target_col=args.target_col,
             cv_col=args.cv_col,
             args=vars(args)),
        out / "bnn_checkpoint.pt",
    )

    # ── Plots ─────────────────────────────────────────────────────────────────
    kw = dict(highlight_initial=True, Z_hooks=Z_hooks)

    plot_continuous(
        tsne_df, "cv_mean", out / "tsne_cv_mean.png",
        "CV-estimated mean of closed_loop_TTC  (low = failure region)",
        colorbar_label="CV mean", cmap="RdYlGn_r", **kw,
    )
    plot_continuous(
        tsne_df, "pred_mean", out / "tsne_bnn_pred_mean.png",
        "BNN predictive mean of closed_loop_TTC",
        colorbar_label="BNN mean", cmap="RdYlGn_r", **kw,
    )
    plot_continuous(
        tsne_df, "pred_std", out / "tsne_bnn_pred_std.png",
        "BNN predictive std (epistemic + aleatoric)",
        colorbar_label="BNN std", **kw,
    )
    plot_continuous(
        tsne_df, "abs_error", out / "tsne_abs_error.png",
        "BNN absolute prediction error",
        colorbar_label="|pred − true|", **kw,
    )
    plot_continuous(
        tsne_df, "cv_beta", out / "tsne_cv_beta.png",
        "CV β coefficient",
        colorbar_label="β", **kw,
    )
    plot_continuous(
        tsne_df, "cv_corr", out / "tsne_cv_corr.png",
        "CV correlation  corr(f_BNN , g_sim)",
        colorbar_label="corr", **kw,
    )
    if args.scenario_type_col in tsne_df.columns:
        plot_categorical(
            tsne_df, args.scenario_type_col,
            out / "tsne_scenario_type.png",
            "Scenario type", **kw,
        )

    print(f"\n[DONE]  Outputs → {out}")


def build_parser():
    p = argparse.ArgumentParser(
        description="BNN + CV test on shared t-SNE space."
    )
    add_common_args(p)
    p.add_argument("--epochs",        type=int,   default=2800)
    p.add_argument("--mc-samples",    type=int,   default=140)
    p.add_argument("--cv-fallback-k", type=int,   default=80)
    p.add_argument("--cv-n-jobs",     type=int,   default=-1)
    p.add_argument(
        "--hook-cache", type=str, default="",
        help="Path to hook_global_idx.npy from script 1. "
             "Leave blank to auto-detect or recompute.",
    )
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
