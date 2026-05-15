#!/usr/bin/env python3
"""
scripts/3_combine.py
--------------------
Full closed-loop active-learning pipeline.

What's fixed / new vs. the original
-------------------------------------
① Acquisition bug fixed:
     original picked HIGH cv_mean.
     Fixed: `select_batch()` negates cv_mean so LOW values (low TTC = failure)
     score high and get selected.

② Hook anchors:
     At start-up, a set of  --n-hooks  "hooks" are identified — these are
     low-TTC scenarios spread across t-SNE space (the ground-truth failure
     regions we want to reach).  They are rendered as red stars on every plot.

③ Per-iteration acquisition plot (`tsne_this_iter/`):
     Shows MI field across all vis points, with markers for:
       - previous training points  (grey ×)
       - points selected this iteration  (orange outline)
       - hook anchors  (red ★)

④ Cumulative selection plot (`tsne_cumulative/`):
     Background coloured by ground-truth TTC, with:
       - initial sample  (blue outlines)
       - all acquired points so far  (orange diamonds)
       - hook anchors  (red ★)
     Lets you see at a glance whether acquisition is converging toward
     the failure hooks.

Example
-------
python scripts/3_combine.py \\
    --n-acq-iters 20 \\
    --batch-acq-size 10 \\
    --remove-unknown \\
    --output-dir outputs/al_run
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.data_utils import set_seed, load_and_prepare, build_concatenated_embedding
from utils.tsne_utils  import get_or_compute_tsne, choose_vis_indices
from utils.mi_utils    import fit_support_and_compute_mi
from utils.bnn_utils   import HeteroBNNEmbedding, train_bnn
from utils.cv_utils    import compute_local_cv_parallel
from utils.al_utils    import (
    add_common_args, lambda_schedule, select_batch, compute_hooks, minmax01,
)
from utils.plot_utils  import plot_acquisition, plot_cumulative_selection


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    set_seed(args.random_state)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"[INFO] device = {device}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tsne_this_iter").mkdir(exist_ok=True)
    (out / "tsne_cumulative").mkdir(exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────────
    print(f"\n[INFO] Loading {args.parquet}")
    df       = load_and_prepare(
        args.parquet, args.target_col, args.cv_col,
        args.scenario_type_col, remove_unknown=args.remove_unknown,
    )
    y_target = df[args.target_col].to_numpy(np.float64)
    y_cv     = df[args.cv_col].to_numpy(np.float64)
    n        = len(df)

    X_raw = build_concatenated_embedding(df)
    X_all = StandardScaler().fit_transform(
        np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    )

    # ── Vis indices & shared t-SNE ────────────────────────────────────────────
    tsne_max = args.tsne_max_points if args.tsne_max_points > 0 else n
    vis_idx  = choose_vis_indices(n, np.array([], int), tsne_max, args.random_state)
    X_vis    = X_all[vis_idx]

    Z = get_or_compute_tsne(
        X_vis,
        cache_path   = Path(args.tsne_cache),
        perplexity   = args.acq_tsne_perplexity,
        random_state = args.random_state,
        force_recompute = args.force_tsne,
    )
    print(f"[INFO] t-SNE shape: {Z.shape}")
    g2l = {g: l for l, g in enumerate(vis_idx)}   # global → local in Z

    # ── Hook anchors (computed once, reused every iteration) ─────────────────
    hook_global = compute_hooks(
        Z=Z, y_target=y_target, vis_idx=vis_idx,
        n_hooks=args.n_hooks, low_quantile=args.hook_quantile,
    )
    hook_local = np.array([g2l[g] for g in hook_global if g in g2l], int)
    Z_hooks    = Z[hook_local] if len(hook_local) > 0 else np.empty((0, 2))
    np.save(out / "hook_global_idx.npy", hook_global)
    print(f"[INFO] {len(hook_global)} hooks saved → {out / 'hook_global_idx.npy'}")

    # ── Initial random sample ─────────────────────────────────────────────────
    rng           = np.random.default_rng(args.random_state)
    initial_idx   = rng.choice(n, min(args.n_sample, n), replace=False)
    train_idx     = initial_idx.copy()
    selected_mask = np.zeros(n, bool)
    selected_mask[train_idx] = True

    acq_logs = []

    # ═════════════════════════════════════════════════════════════════════════
    # AL loop
    # ═════════════════════════════════════════════════════════════════════════
    for it in range(args.n_acq_iters):
        lam = lambda_schedule(it)
        print(f"\n{'='*76}")
        print(f"[ITER {it:02d}]  λ={lam:.2f}  train_size={len(train_idx):,}")
        print(f"{'='*76}")

        X_train = X_all[train_idx]
        y_train = y_target[train_idx]

        # ── Train BNN ────────────────────────────────────────────────────────
        model = HeteroBNNEmbedding(
            input_dim=X_all.shape[1], p_drop=args.dropout
        ).to(device)
        train_bnn(
            model, X_train, y_train,
            epochs=args.epochs_per_iter,
            lr=args.lr, weight_decay=args.weight_decay,
            device=device,
        )

        # ── Candidate pool ───────────────────────────────────────────────────
        unselected = np.where(~selected_mask)[0]
        if len(unselected) == 0:
            print("[STOP] No unselected candidates left.")
            break
        candidate_idx = (
            rng.choice(unselected, args.candidate_pool_size, replace=False)
            if len(unselected) > args.candidate_pool_size
            else unselected
        )

        # ── MI on candidate pool ─────────────────────────────────────────────
        mi_cand, _, _, _, _, _ = fit_support_and_compute_mi(
            X_support    = X_train,
            X_query      = X_all[candidate_idx],
            n_clusters   = args.n_clusters,
            radius_quantile = args.radius_quantile,
            pi_new       = args.pi_new,
            eps_exist    = args.eps_exist,
            tau_scale    = args.tau_scale,
            novelty_radius = args.novelty_radius,
            gamma        = args.gamma,
            random_state = args.random_state + it,
        )
        mi_cand = np.nan_to_num(mi_cand, nan=0.0, posinf=0.0, neginf=0.0)

        # ── MI on ALL vis points (for the t-SNE plot background) ─────────────
        mi_vis, _, _, _, _, _ = fit_support_and_compute_mi(
            X_support    = X_train,
            X_query      = X_vis,
            n_clusters   = args.n_clusters,
            radius_quantile = args.radius_quantile,
            pi_new       = args.pi_new,
            eps_exist    = args.eps_exist,
            tau_scale    = args.tau_scale,
            novelty_radius = args.novelty_radius,
            gamma        = args.gamma,
            random_state = args.random_state + it,
        )
        mi_vis = np.nan_to_num(mi_vis, nan=0.0, posinf=0.0, neginf=0.0)

        # ── MI shortlist ─────────────────────────────────────────────────────
        sl_size  = min(args.mi_shortlist_size, len(candidate_idx))
        sl_local = np.argsort(mi_cand)[-sl_size:]
        sl_idx   = candidate_idx[sl_local]
        mi_sl    = mi_cand[sl_local]
        print(
            f"[ITER {it:02d}] shortlist={len(sl_idx):,}  "
            f"MI max={mi_sl.max():.4g}  median={np.median(mi_sl):.4g}"
        )

        # ── CV estimates on shortlist ─────────────────────────────────────────
        cv_mean, cv_var, beta_hat, cv_corr = compute_local_cv_parallel(
            model            = model,
            X_query          = X_all[sl_idx],
            query_global_idx = sl_idx,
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
        print(
            f"[ITER {it:02d}] CV  min/med/max = "
            f"{cv_mean.min():.4g} / {np.median(cv_mean):.4g} / {cv_mean.max():.4g}"
        )

        # ── Select batch (targets LOW cv_mean = low TTC = failure) ───────────
        sel_global, acquisition, chosen_local = select_batch(
            iteration            = it,
            shortlist_global_idx = sl_idx,
            mi_vals              = mi_sl,
            cv_mean              = cv_mean,
            cv_corr              = cv_corr,
            batch_size           = args.batch_acq_size,
            low_corr_pool        = args.low_corr_pool,
            corr_mode            = args.corr_mode,
        )
        # Dedup: exclude already-selected points
        sel_global = np.array(
            [g for g in sel_global if not selected_mask[g]], int
        )

        # ── Per-iteration t-SNE plot ──────────────────────────────────────────
        #   Background: MI field over all vis points
        #   Markers: prev training (×), selected this iter (orange ○), hooks (★)
        prev_train_in_vis  = np.array([g2l[g] for g in train_idx   if g in g2l], int)
        sel_in_vis         = np.array([g2l[g] for g in sel_global  if g in g2l], int)

        vis_prev_mask = np.zeros(len(vis_idx), bool)
        vis_prev_mask[prev_train_in_vis] = True
        vis_sel_mask  = np.zeros(len(vis_idx), bool)
        vis_sel_mask[sel_in_vis] = True

        iter_df = pd.DataFrame({
            "tsne_1":               Z[:, 0],
            "tsne_2":               Z[:, 1],
            "mi":                   mi_vis,
            "is_previous_train":    vis_prev_mask,
            "is_selected_this_iter": vis_sel_mask,
        })

        plot_acquisition(
            iter_df, "mi",
            out / "tsne_this_iter" / f"iter_{it:02d}_mi.png",
            f"Iter {it:02d}  —  MI field  "
            f"(orange=selected, ★=hooks, ×=prev. training)",
            colorbar_label="MI",
            cmap="hot",
            Z_hooks=Z_hooks,
        )

        # ── Log & update ──────────────────────────────────────────────────────
        chosen_set = set(sel_global.tolist())
        for j, gj in enumerate(sl_idx):
            acq_logs.append(dict(
                iteration   = it,
                lam         = lam,
                global_idx  = int(gj),
                is_selected = int(gj in chosen_set),
                mi          = float(mi_sl[j]),
                cv_mean     = float(cv_mean[j]),
                cv_var      = float(cv_var[j]),
                cv_beta     = float(beta_hat[j]),
                cv_corr     = float(cv_corr[j]),
                acquisition = float(acquisition[j]),
                target      = float(y_target[gj]),
                cv_col_val  = float(y_cv[gj]),
            ))

        if len(sel_global) == 0:
            print("[WARN] No new points selected. Stopping early.")
            break

        selected_mask[sel_global] = True
        train_idx = np.concatenate([train_idx, sel_global])

        sel_local_mask = np.isin(sl_idx, sel_global)
        print(
            f"[ITER {it:02d}] selected {len(sel_global)}  "
            f"MI/CV/corr mean = "
            f"{mi_sl[sel_local_mask].mean():.4g} / "
            f"{cv_mean[sel_local_mask].mean():.4g} / "
            f"{cv_corr[sel_local_mask].mean():.4g}"
        )
        print(f"[ITER {it:02d}] selected TTC values: "
              f"{y_target[sel_global].tolist()}")

        # ── Cumulative selection plot ──────────────────────────────────────────
        #   Shows whether acquired points are converging toward the hooks
        plot_cumulative_selection(
            Z                = Z,
            vis_idx          = vis_idx,
            train_idx_so_far = train_idx,
            initial_train_idx = initial_idx,
            y_target         = y_target,
            hook_global_idx  = hook_global,
            output_path      = out / "tsne_cumulative" / f"iter_{it:02d}_cumulative.png",
            iteration        = it,
            target_col_label = args.target_col,
        )

    # ── Save outputs ──────────────────────────────────────────────────────────
    np.save(out / "train_indices.npy", train_idx)

    acq_df = pd.DataFrame(acq_logs)
    acq_df.to_csv(out / "acquisition_log.csv", index=False)

    sel_df = df.iloc[train_idx].copy()
    sel_df["selected_order"] = np.arange(len(train_idx))
    sel_df.to_csv(out / "selected_points.csv", index=False)

    print(f"\n[DONE]")
    print(f"  Final train size : {len(train_idx):,}")
    print(f"  Outputs          : {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="Closed-loop AL with fixed acquisition (targets low TTC)."
    )
    add_common_args(p)

    # AL loop
    p.add_argument("--n-acq-iters",       type=int,   default=20)
    p.add_argument("--batch-acq-size",    type=int,   default=10)
    p.add_argument("--candidate-pool-size", type=int, default=10_000)
    p.add_argument("--mi-shortlist-size", type=int,   default=500)
    p.add_argument("--epochs-per-iter",   type=int,   default=1200)
    p.add_argument("--remove-unknown",    action="store_true")

    # CV
    p.add_argument("--cv-fallback-k", type=int,   default=80)
    p.add_argument("--cv-n-jobs",     type=int,   default=-1)
    p.add_argument("--low-corr-pool", type=int,   default=50)
    p.add_argument("--corr-mode",     type=str,   default="abs",
                   choices=["abs", "raw"])

    # MI
    p.add_argument("--n-clusters",      type=int,   default=20)
    p.add_argument("--radius-quantile", type=float, default=0.90)
    p.add_argument("--pi-new",          type=float, default=0.10)
    p.add_argument("--eps-exist",       type=float, default=1e-8)
    p.add_argument("--tau-scale",       type=float, default=1.0)
    p.add_argument("--novelty-radius",  type=float, default=1.5)
    p.add_argument("--gamma",           type=float, default=1.0)

    # t-SNE
    p.add_argument("--acq-tsne-perplexity", type=float, default=40)

    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
