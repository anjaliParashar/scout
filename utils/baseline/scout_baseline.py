#!/usr/bin/env python3
"""
utils/baseline/scout_baseline.py
----------------------------------
SCOUT baseline — the full MI + BNN-CV active-learning pipeline from
scripts/nuplan/3_combine.py, packaged as a callable function so it can be
run from 4_baselines.py alongside the other baselines.

All logic is identical to 3_combine.py.  The only changes are:
  • Imports use utils.nuplan.X paths (reorganised project layout).
  • The AL loop is wrapped in run_scout() so 4_baselines.py can call it
    without subprocessing.
  • Output paths follow the same convention as other baselines:
      <output_dir>/train_indices.npy
      <output_dir>/hook_global_idx.npy
      <output_dir>/acquisition_log.csv
      <output_dir>/selected_points.csv
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path

from utils.nuplan.mi_utils  import fit_support_and_compute_mi
from utils.nuplan.bnn_utils import HeteroBNNEmbedding, train_bnn
from utils.nuplan.cv_utils  import compute_local_cv_parallel
from utils.nuplan.al_utils  import lambda_schedule, select_batch, compute_hooks
from utils.nuplan.plot_utils import plot_acquisition, plot_cumulative_selection


def run_scout(
    # ── data (already loaded + preprocessed by 4_baselines.py) ───────────
    df:               pd.DataFrame,
    X_all:            np.ndarray,       # (N, d) standardised embedding
    y_target:         np.ndarray,       # (N,) closed_loop_TTC
    y_cv:             np.ndarray,       # (N,) open_loop_TTC
    # ── shared t-SNE (already computed by 4_baselines.py) ─────────────────
    Z_tsne:           np.ndarray,       # (|vis_idx|, 2)
    vis_idx:          np.ndarray,       # global indices corresponding to Z_tsne
    # ── shared initial sample (same seed as other baselines) ───────────────
    initial_idx:      np.ndarray,       # (n_init,) global indices
    # ── output ────────────────────────────────────────────────────────────
    output_dir:       Path,
    # ── hyperparameters ───────────────────────────────────────────────────
    n_acq_iters:      int   = 20,
    batch_acq_size:   int   = 10,
    candidate_pool_size: int = 10_000,
    mi_shortlist_size:  int = 500,
    epochs_per_iter:  int   = 1200,
    dropout:          float = 0.10,
    lr:               float = 1e-3,
    weight_decay:     float = 1e-6,
    batch_size_bnn:   int   = 4096,
    n_pair_local:     int   = 10,
    k_unpaired:       int   = 20,
    cv_radius:        float = 1.5,
    cv_fallback_k:    int   = 80,
    cv_n_jobs:        int   = -1,
    low_corr_pool:    int   = 50,
    corr_mode:        str   = "abs",
    n_clusters:       int   = 20,
    radius_quantile:  float = 0.90,
    pi_new:           float = 0.10,
    eps_exist:        float = 1e-8,
    tau_scale:        float = 1.0,
    novelty_radius:   float = 1.5,
    gamma:            float = 1.0,
    n_hooks:          int   = 20,
    hook_quantile:    float = 0.05,
    random_state:     int   = 42,
    device:           str   = "cpu",
    make_tsne_plots:  bool  = True,
) -> np.ndarray:
    """
    Run the SCOUT (MI + BNN-CV) active-learning loop.

    Parameters mirror the CLI args of 3_combine.py.  Data and t-SNE are
    passed in pre-computed so they are shared with the other baselines.

    Returns
    -------
    train_idx : (T,) final array of selected global indices in acquisition order
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if make_tsne_plots:
        (output_dir / "tsne_this_iter").mkdir(exist_ok=True)
        (output_dir / "tsne_cumulative").mkdir(exist_ok=True)

    n   = len(X_all)
    rng = np.random.default_rng(random_state)
    g2l = {g: l for l, g in enumerate(vis_idx)}   # global → local t-SNE index

    # ── Hook anchors ──────────────────────────────────────────────────────
    hook_global = compute_hooks(
        Z=Z_tsne, y_target=y_target, vis_idx=vis_idx,
        n_hooks=n_hooks, low_quantile=hook_quantile,
    )
    hook_local = np.array([g2l[g] for g in hook_global if g in g2l], int)
    Z_hooks    = Z_tsne[hook_local] if len(hook_local) > 0 else np.empty((0, 2))
    np.save(output_dir / "hook_global_idx.npy", hook_global)
    print(f"[SCOUT] {len(hook_global)} hooks saved.")

    # ── Initial sample ────────────────────────────────────────────────────
    train_idx     = initial_idx.copy()
    selected_mask = np.zeros(n, bool)
    selected_mask[train_idx] = True
    acq_logs = []

    # ── AL loop ───────────────────────────────────────────────────────────
    for it in range(n_acq_iters):
        lam = lambda_schedule(it)
        print(f"\n{'='*70}")
        print(f"[SCOUT ITER {it:02d}]  λ={lam:.2f}  train_size={len(train_idx):,}")
        print(f"{'='*70}")

        X_train = X_all[train_idx]
        y_train = y_target[train_idx]

        # Train BNN
        model = HeteroBNNEmbedding(
            input_dim=X_all.shape[1], p_drop=dropout
        ).to(device)
        train_bnn(
            model, X_train, y_train,
            epochs=epochs_per_iter,
            lr=lr, weight_decay=weight_decay,
            device=device,
        )

        # Candidate pool
        unselected = np.where(~selected_mask)[0]
        if len(unselected) == 0:
            print("[STOP] Pool exhausted.")
            break
        candidate_idx = (
            rng.choice(unselected, candidate_pool_size, replace=False)
            if len(unselected) > candidate_pool_size
            else unselected
        )

        # MI on candidate pool
        mi_cand, _, _, _, _, _ = fit_support_and_compute_mi(
            X_support       = X_train,
            X_query         = X_all[candidate_idx],
            n_clusters      = n_clusters,
            radius_quantile = radius_quantile,
            pi_new          = pi_new,
            eps_exist       = eps_exist,
            tau_scale       = tau_scale,
            novelty_radius  = novelty_radius,
            gamma           = gamma,
            random_state    = random_state + it,
        )
        mi_cand = np.nan_to_num(mi_cand, nan=0.0, posinf=0.0, neginf=0.0)

        # MI on vis points (t-SNE background)
        mi_vis, _, _, _, _, _ = fit_support_and_compute_mi(
            X_support       = X_train,
            X_query         = X_all[vis_idx],
            n_clusters      = n_clusters,
            radius_quantile = radius_quantile,
            pi_new          = pi_new,
            eps_exist       = eps_exist,
            tau_scale       = tau_scale,
            novelty_radius  = novelty_radius,
            gamma           = gamma,
            random_state    = random_state + it,
        )
        mi_vis = np.nan_to_num(mi_vis, nan=0.0, posinf=0.0, neginf=0.0)

        # MI shortlist
        sl_size  = min(mi_shortlist_size, len(candidate_idx))
        sl_local = np.argsort(mi_cand)[-sl_size:]
        sl_idx   = candidate_idx[sl_local]
        
        mi_sl    = mi_cand[sl_local]
        print(f"  shortlist={len(sl_idx):,}  "
              f"MI max={mi_sl.max():.4g}  median={np.median(mi_sl):.4g}")

        # CV on shortlist
        cv_mean, cv_var, beta_hat, cv_corr = compute_local_cv_parallel(
            model            = model,
            X_query          = X_all[sl_idx],
            query_global_idx = sl_idx,
            X_target         = X_all,
            y_cv             = y_cv,
            n_pair_local     = n_pair_local,
            k_unpaired       = k_unpaired,
            radius           = cv_radius,
            fallback_k       = cv_fallback_k,
            n_jobs           = cv_n_jobs,
            device           = device,
            batch_size       = batch_size_bnn,
        )
        print(f"  CV min/med/max = "
              f"{cv_mean.min():.4g} / {np.median(cv_mean):.4g} / {cv_mean.max():.4g}")

        # Select batch
        sel_global, acquisition, chosen_local = select_batch(
            iteration            = it,
            shortlist_global_idx = sl_idx,
            mi_vals              = mi_sl,
            cv_mean              = cv_mean,
            cv_corr              = cv_corr,
            batch_size           = batch_acq_size,
            low_corr_pool        = low_corr_pool,
            corr_mode            = corr_mode,
        )
        sel_global = np.array(
            [g for g in sel_global if not selected_mask[g]], int
        )

        # Per-iteration t-SNE plot
        if make_tsne_plots:
            prev_in_vis = np.array([g2l[g] for g in train_idx  if g in g2l], int)
            sel_in_vis  = np.array([g2l[g] for g in sel_global if g in g2l], int)
            vis_prev = np.zeros(len(vis_idx), bool)
            vis_sel  = np.zeros(len(vis_idx), bool)
            vis_prev[prev_in_vis] = True
            vis_sel[sel_in_vis]   = True
            iter_df = pd.DataFrame({
                "tsne_1":                Z_tsne[:, 0],
                "tsne_2":                Z_tsne[:, 1],
                "mi":                    mi_vis,
                "is_previous_train":     vis_prev,
                "is_selected_this_iter": vis_sel,
            })
            plot_acquisition(
                iter_df, "mi",
                output_dir / "tsne_this_iter" / f"iter_{it:02d}_mi.png",
                f"SCOUT Iter {it:02d} — MI field",
                colorbar_label="MI", cmap="hot", Z_hooks=Z_hooks,
            )

        # Log
        chosen_set = set(sel_global.tolist())
        for j, gj in enumerate(sl_idx):
            acq_logs.append(dict(
                iteration=it, lam=lam, global_idx=int(gj),
                is_selected=int(gj in chosen_set),
                mi=float(mi_sl[j]),
                cv_mean=float(cv_mean[j]),
                cv_var=float(cv_var[j]),
                cv_beta=float(beta_hat[j]),
                cv_corr=float(cv_corr[j]),
                acquisition=float(acquisition[j]),
                target=float(y_target[gj]),
                cv_col_val=float(y_cv[gj]),
            ))

        if len(sel_global) == 0:
            print("[WARN] No new points selected. Stopping early.")
            break

        selected_mask[sel_global] = True
        train_idx = np.concatenate([train_idx, sel_global])

        sel_mask = np.isin(sl_idx, sel_global)
        print(f"  selected {len(sel_global)}  "
              f"MI/CV/corr = "
              f"{mi_sl[sel_mask].mean():.4g} / "
              f"{cv_mean[sel_mask].mean():.4g} / "
              f"{cv_corr[sel_mask].mean():.4g}")
        print(f"  TTC: {y_target[sel_global].tolist()}")

        # Cumulative t-SNE plot
        if make_tsne_plots:
            plot_cumulative_selection(
                Z                 = Z_tsne,
                vis_idx           = vis_idx,
                train_idx_so_far  = train_idx,
                initial_train_idx = initial_idx,
                y_target          = y_target,
                hook_global_idx   = hook_global,
                output_path       = (output_dir / "tsne_cumulative"
                                     / f"iter_{it:02d}_cumulative.png"),
                iteration         = it,
                target_col_label  = "closed_loop_ttc",
            )

    # ── Save ──────────────────────────────────────────────────────────────
    np.save(output_dir / "train_indices.npy", train_idx)

    acq_df = pd.DataFrame(acq_logs)
    acq_df.to_csv(output_dir / "acquisition_log.csv", index=False)

    sel_df = df.iloc[train_idx].copy()
    sel_df["selected_order"] = np.arange(len(train_idx))
    sel_df.to_csv(output_dir / "selected_points.csv", index=False)

    print(f"\n[SCOUT DONE]  final_train_size={len(train_idx):,}  "
          f"outputs → {output_dir}")
    return train_idx
