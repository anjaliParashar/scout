#!/usr/bin/env python3
"""
scripts/nuplan/4_baselines.py
------------------------------
Nuplan baselines for comparison with 3_combine.py (MI + BNN-CV).

Baselines
---------
  random       — Uniform random sampling
  is           — Importance sampling weighted by open_loop_TTC
  bnn_cv       — μ_CV with BNN surrogate, no MI filtering
                 Uses compute_local_cv_parallel (same as 3_combine.py CV step,
                 but applied to the full pool rather than the MI shortlist).
  bams_encoded — BAMS with both fidelity levels on the 12-dim encoded space.
                 Requires running train_encoder.py first to produce:
                   --encoder-path  outputs/nuplan/encoder/encoder_weights.pt
                   --encoded-path  outputs/nuplan/encoder/Z_encoded.npy

Example
-------
# Step 1 (once): train the encoder
python scripts/nuplan/train_encoder.py \\
    --parquet /path/to/nuplan.parquet \\
    --output-dir outputs/nuplan/encoder

# Step 2: run baselines
python scripts/nuplan/4_baselines.py --baseline random       ...
python scripts/nuplan/4_baselines.py --baseline is           ...
python scripts/nuplan/4_baselines.py --baseline bnn_cv       ...
python scripts/nuplan/4_baselines.py --baseline bams_encoded \\
    --encoder-path outputs/nuplan/encoder/encoder_weights.pt \\
    --encoded-path outputs/nuplan/encoder/Z_encoded.npy

python scripts/nuplan/4_baselines.py $COMMON --baseline bams_encoded --encoder-path outputs/nuplan/encoder/encoder_weights.pt --output-dir   outputs/nuplan/baselines/bams_encoded --n-acq-iters 20 --batch-acq-size 6  --candidate-pool-size 5000 --bams-threshold 0.2 --bams-lf-cost 0.1 --bams-n-clusters 5 --bams-gp-max-train 200      
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from utils.nuplan.data_utils import set_seed, load_and_prepare, build_concatenated_embedding, DEFAULT_PARQUET
from utils.nuplan.tsne_utils  import get_or_compute_tsne, choose_vis_indices
from utils.nuplan.al_utils    import add_common_args, compute_hooks
from utils.nuplan.plot_utils  import plot_cumulative_selection
from utils.nuplan.bnn_utils   import HeteroBNNEmbedding, train_bnn

from utils.baseline.random_baseline              import random_acquisition
from utils.baseline.importance_sampling_baseline import importance_sampling_acquisition
from utils.baseline.bnn_cv_baseline              import (
    train_bnn_surrogate, bnn_cv_acquisition_nuplan,
)
from utils.baseline.bams_baseline  import bams_acquisition
from utils.baseline.scout_baseline  import run_scout

from utils.baseline.bnn_c_baseline  import (
    train_failure_classifier, bnn_c_acquisition,
)
# ---------------------------------------------------------------------------
# Encoder loader
# ---------------------------------------------------------------------------

def _load_encoder(encoder_path: str, device: str):
    """Load a trained ScenarioEncoder from disk."""
    from utils.nuplan.encoder_model import ScenarioEncoder
    ckpt  = torch.load(encoder_path, map_location=device)
    model = ScenarioEncoder(
        input_dim  = ckpt["input_dim"],
        latent_dim = ckpt["latent_dim"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["latent_dim"]


@torch.no_grad()
def _encode(encoder, X_np: np.ndarray, device: str, batch: int = 4096) -> np.ndarray:
    parts = []
    for s in range(0, len(X_np), batch):
        x_t = torch.tensor(X_np[s:s + batch], dtype=torch.float32, device=device)
        parts.append(encoder.encode(x_t).cpu().numpy())
    return np.concatenate(parts, axis=0)


# ---------------------------------------------------------------------------
# BAMS with encoded space + two fidelities
# ---------------------------------------------------------------------------

def _bams_encoded_acquisition(
    pool_global_idx: np.ndarray,
    Z_encoded:       np.ndarray,   # (N, 12) encoded space for ALL points
    y_target:        np.ndarray,   # (N,) high-fidelity metric (closed_loop_TTC)
    y_cv:            np.ndarray,   # (N,) low-fidelity metric  (open_loop_TTC)
    gp_mf,                         # Single augmented GP trained on [z, fidelity_code]
    batch_size:      float,        # budget in HF cost units
    threshold:       float,
    lf_cost:         float = 0.15,
    n_clusters:      int   = 6,
    random_state:    int   = 0,
) -> tuple:
    """
    Run BAMS in the 12-dim encoded space using the new augmented-GP API.

    The new bams_baseline.py uses a SINGLE multi-fidelity GP trained on
    augmented inputs [z, fidelity_code] where:
        fidelity_code = 1.0 for high-fidelity (closed_loop_TTC)
        fidelity_code = 0.0 for low-fidelity  (open_loop_TTC)

    Both HF and LF actions are scored by their reduction in HIGH-FIDELITY
    target uncertainty — this is the key correction in the new version.

    The caller is responsible for training gp_mf on the combined augmented
    dataset before calling this function (see the bams_encoded branch below).

    Returns
    -------
    hf_local_idx : indices into pool_global_idx selected for high-fidelity eval
    lf_local_idx : indices into pool_global_idx selected for low-fidelity eval
    """
    Z_pool = Z_encoded[pool_global_idx].astype(np.float64)
    lf_idx = np.arange(len(pool_global_idx))   # all pool points have LF available

    selected_local, selected_fid, _ = bams_acquisition(
        pool_Z                    = Z_pool,
        gp_mf                     = gp_mf,
        total_budget              = float(batch_size),
        high_threshold            = threshold,
        high_cost                 = 1.0,
        low_cost                  = lf_cost,
        n_clusters                = min(n_clusters, max(2, len(pool_global_idx) // 5)),
        random_state              = random_state,
        low_fidelity_available_idx = lf_idx,
    )
    # New API returns string fidelity array ("high" / "low")
    hf_local = selected_local[selected_fid == "high"]
    lf_local = selected_local[selected_fid == "low"]
    return hf_local, lf_local


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    set_seed(args.random_state)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    out    = Path(f"{args.output_dir}/nuplan/baselines/{args.baseline}")
    out.mkdir(parents=True, exist_ok=True)


    # ── Load data ──────────────────────────────────────────────────────────
    df = load_and_prepare(
        DEFAULT_PARQUET, args.target_col, args.cv_col,
        args.scenario_type_col, remove_unknown=args.remove_unknown,
    )
    y_target = df[args.target_col].to_numpy(np.float64)
    y_cv     = df[args.cv_col].to_numpy(np.float64)
    n        = len(df)

    X_embed = build_concatenated_embedding(df)
    X_all   = StandardScaler().fit_transform(
        np.nan_to_num(X_embed, nan=0.0, posinf=0.0, neginf=0.0)
    )

    # ── Shared t-SNE (for visualisation) ───────────────────────────────────
    tsne_max = args.tsne_max_points if args.tsne_max_points > 0 else n
    vis_idx  = choose_vis_indices(n, np.array([], int), tsne_max, args.random_state)
    Z_tsne   = get_or_compute_tsne(
        X_all[vis_idx],
        cache_path      = Path(args.tsne_cache),
        perplexity      = args.perplexity,
        random_state    = args.random_state,
        force_recompute = False,
    )

    hook_cache = out.parent / "hook_global_idx.npy"
    if hook_cache.exists():
        hook_global = np.load(hook_cache)
    else:
        hook_global = compute_hooks(
            Z=Z_tsne, y_target=y_target, vis_idx=vis_idx,
            n_hooks=args.n_hooks, low_quantile=args.hook_quantile,
        )
        np.save(out / "hook_global_idx.npy", hook_global)

    # ── Encoded space for BAMS ─────────────────────────────────────────────
    # Re-encode X_all on the fly from the encoder weights so that Z_encoded
    # is always aligned with the filtered dataframe.  Loading a pre-saved
    # Z_encoded.npy fails when load_and_prepare drops non-finite rows,
    # producing a different row count than the unfiltered encoder run.
    Z_encoded = None
    if args.baseline == "bams_encoded":
        if not args.encoder_path:
            raise ValueError(
                "--encoder-path is required for bams_encoded baseline.\n"
                "Run train_encoder.py first."
            )
        encoder, latent_dim = _load_encoder(args.encoder_path, device)
        Z_encoded = _encode(encoder, X_all, device)
        print(f"[INFO] Encoded {n:,} scenarios → {Z_encoded.shape}  "
              f"(latent_dim={latent_dim})")

    # ── Initial sample ──────────────────────────────────────────────────────
    rng           = np.random.default_rng(args.random_state)
    initial_idx   = rng.choice(n, min(args.n_sample, n), replace=False)
    train_idx     = initial_idx.copy()
    selected_mask = np.zeros(n, bool)
    selected_mask[train_idx] = True

    # For BAMS_encoded: track which points were observed at each fidelity
    hf_observed = set(initial_idx.tolist())   # initial = HF observations
    lf_observed = set()

    # ── Active learning loop ────────────────────────────────────────────────
    for it in range(args.n_acq_iters):
        X_train  = X_all[train_idx]
        y_train  = y_target[train_idx]
        print(f"\n[{args.baseline.upper()} ITER {it:02d}]  "
              f"train_size={len(train_idx):,}")

        unselected = np.where(~selected_mask)[0]
        if len(unselected) == 0:
            break
        pool_idx = (
            rng.choice(unselected, args.candidate_pool_size, replace=False)
            if len(unselected) > args.candidate_pool_size
            else unselected
        )

        # ── Acquisition ───────────────────────────────────────────────────

        if args.baseline == "random":
            batch_local = random_acquisition(X_all[pool_idx], args.batch_acq_size, rng)
            batch_global_hf = pool_idx[batch_local]
            batch_global_lf = np.array([], dtype=int)

        elif args.baseline == "is":
            # Low TTC = failure → high sim score = high-failure proxy
            # Negate open_loop_TTC so that low TTC → high IS weight
            sim_scores = -y_cv[pool_idx]
            batch_local = importance_sampling_acquisition(
                X_all[pool_idx],
                sim_score_fn=lambda X: sim_scores,
                batch_size=args.batch_acq_size,
                beta=args.is_beta,
                rng=rng,
            )
            batch_global_hf = pool_idx[batch_local]
            batch_global_lf = np.array([], dtype=int)

        elif args.baseline == "bnn_cv":
            # Train BNN, then select bottom-k by CV mean (no MI step)
            model = train_bnn_surrogate(
                X_train, y_train,
                epochs=args.bnn_epochs,
                device=device,
            )
            batch_local = bnn_cv_acquisition_nuplan(
                model            = model,
                pool_global_idx  = pool_idx,
                X_all            = X_all,
                y_cv             = y_cv,
                batch_size       = args.batch_acq_size,
                device           = device,
                n_pair_local     = args.n_pair_local,
                k_unpaired       = args.k_unpaired,
                cv_radius        = args.cv_radius,
                cv_fallback_k    = args.cv_fallback_k,
                n_jobs           = args.cv_n_jobs,
                batch_size_draw  = args.batch_size,
            )
            batch_global_hf = pool_idx[batch_local]
            batch_global_lf = np.array([], dtype=int)

        elif args.baseline == "bnn_c":
            # ── BNN-C: train failure classifier on 20k proxy points ──────────
            # Train the open-loop failure classifier ONCE (or on first iter).
            if it == 0:
                print(f"  [BNN-C] Training failure classifier on "
                      f"{min(args.bnn_c_proxy_n, n):,} open-loop samples…", flush=True)
                proxy_idx = rng.choice(n, min(args.bnn_c_proxy_n, n), replace=False)
                bnn_c_classifier = train_failure_classifier(
                    X_proxy           = X_all[proxy_idx].astype(np.float32),
                    y_proxy           = y_cv[proxy_idx].astype(np.float32),
                    failure_threshold = args.bnn_c_failure_threshold,
                    epochs            = args.bnn_c_cls_epochs,
                    lr                = args.lr,
                    weight_decay      = args.weight_decay,
                    p_drop            = args.dropout,
                    device            = device,
                    random_state      = args.random_state,
                )
                print("  [BNN-C] Classifier trained.", flush=True)

            # Train closed-loop BNN on current train set
            from utils.nuplan.bnn_utils import HeteroBNNEmbedding, train_bnn
            cl_bnn = HeteroBNNEmbedding(
                input_dim=X_all.shape[1], p_drop=args.dropout
            ).to(device)
            train_bnn(
                cl_bnn, X_train.astype(np.float32), y_train.astype(np.float32),
                epochs=args.bnn_epochs, lr=args.lr,
                weight_decay=args.weight_decay, device=device,
            )

            batch_local = bnn_c_acquisition(
                pool_global_idx   = pool_idx,
                X_all             = X_all,
                y_cv              = y_cv,
                classifier        = bnn_c_classifier,
                cl_bnn            = cl_bnn,
                batch_size        = args.batch_acq_size,
                device            = device,
                success_threshold = args.bnn_c_success_threshold,
                n_mc_classifier   = args.bnn_c_n_mc,
                n_mc_bnn          = args.bnn_c_n_mc,
                random_state      = args.random_state + it,
            )
            batch_global_hf = pool_idx[batch_local]
            batch_global_lf = np.array([], dtype=int)
        elif args.baseline == "bams_encoded":
            # Build augmented GP on encoded space using HF + LF observations.
            #
            # New API (bams_baseline_augmented): one joint GP over [z, fidelity].
            #   fidelity_code = 1.0 → high-fidelity (closed_loop_TTC)
            #   fidelity_code = 0.0 → low-fidelity  (open_loop_TTC)
            #
            # Training data is the union of all HF and LF observations,
            # each row augmented with its fidelity code.
            from utils.nuplan.gp_utils_nuplan import train_gp_nuplan

            hf_idx_arr = np.array(sorted(hf_observed), int)
            lf_idx_arr = np.array(sorted(lf_observed), int)

            # Build augmented training inputs [z, m] and labels
            Z_hf_aug = np.concatenate(
                [Z_encoded[hf_idx_arr], np.ones((len(hf_idx_arr), 1))], axis=1
            )
            y_hf = y_target[hf_idx_arr]

            if len(lf_idx_arr) > 0:
                Z_lf_aug = np.concatenate(
                    [Z_encoded[lf_idx_arr], np.zeros((len(lf_idx_arr), 1))], axis=1
                )
                y_lf = y_cv[lf_idx_arr]
                Z_train_aug = np.concatenate([Z_hf_aug, Z_lf_aug], axis=0)
                y_train_aug = np.concatenate([y_hf, y_lf], axis=0)
            else:
                Z_train_aug = Z_hf_aug
                y_train_aug = y_hf

            # Subsample for GP tractability
            if len(Z_train_aug) > args.bams_gp_max_train:
                sub = rng.choice(len(Z_train_aug), args.bams_gp_max_train,
                                 replace=False)
                Z_train_aug = Z_train_aug[sub]
                y_train_aug = y_train_aug[sub]

            print(f"  [BAMS] Training augmented GP on {len(Z_train_aug)} pts "
                  f"(d={Z_train_aug.shape[1]})…", flush=True)

            try:
                gp_mf = train_gp_nuplan(
                    Z_train_aug.astype(np.float64),
                    y_train_aug.astype(np.float64),
                )
            except Exception as e:
                print(f"[WARN] Augmented GP training failed ({e}); "
                      f"falling back to random.")
                batch_global_hf = pool_idx[
                    random_acquisition(X_all[pool_idx], args.batch_acq_size, rng)
                ]
                batch_global_lf = np.array([], dtype=int)
            else:
                # n_hf_min    = max(1, args.batch_acq_size // 2)
                bams_budget = args.batch_acq_size 
                hf_local, lf_local = _bams_encoded_acquisition(
                    pool_global_idx = pool_idx,
                    Z_encoded       = Z_encoded,
                    y_target        = y_target,
                    y_cv            = y_cv,
                    gp_mf           = gp_mf,
                    batch_size      = bams_budget,
                    threshold       = args.bams_threshold,
                    lf_cost         = args.bams_lf_cost,
                    n_clusters      = args.bams_n_clusters,
                    random_state    = args.random_state + it,
                )
                batch_global_hf = pool_idx[hf_local]
                batch_global_lf = pool_idx[lf_local]

        elif args.baseline == "scout":
            # Full SCOUT pipeline (MI + BNN-CV), matching 3_combine.py exactly
            # scout_out = Path(args.output_dir)
            run_scout(
                df               = df,
                X_all            = X_all,
                y_target         = y_target,
                y_cv             = y_cv,
                Z_tsne           = Z_tsne,
                vis_idx          = vis_idx,
                initial_idx      = initial_idx,
                output_dir       = out,
                n_acq_iters      = args.n_acq_iters,
                batch_acq_size   = args.batch_acq_size,
                candidate_pool_size = args.candidate_pool_size,
                mi_shortlist_size = args.scout_mi_shortlist,
                epochs_per_iter  = args.bnn_epochs,
                dropout          = args.dropout,
                lr               = args.lr,
                weight_decay     = args.weight_decay,
                batch_size_bnn   = args.batch_size,
                n_pair_local     = args.n_pair_local,
                k_unpaired       = args.k_unpaired,
                cv_radius        = args.cv_radius,
                cv_fallback_k    = args.cv_fallback_k,
                cv_n_jobs        = args.cv_n_jobs,
                low_corr_pool    = args.scout_low_corr_pool,
                corr_mode        = args.scout_corr_mode,
                n_clusters       = args.n_clusters,
                radius_quantile  = args.radius_quantile,
                pi_new           = args.pi_new,
                eps_exist        = args.eps_exist,
                tau_scale        = args.tau_scale,
                novelty_radius   = args.novelty_radius,
                gamma            = args.gamma,
                n_hooks          = args.n_hooks,
                hook_quantile    = args.hook_quantile,
                random_state     = args.random_state,
                device           = device,
                make_tsne_plots  = args.make_tsne_plots,
            )
            # run_scout handles all iterations internally and saves outputs.
            # Break out of the outer loop — nothing more to do.
            break

        else:
            raise ValueError(f"Unknown baseline: {args.baseline!r}")

        # ── Dedup ─────────────────────────────────────────────────────────
        batch_global_hf = np.array(
            [g for g in batch_global_hf if not selected_mask[g]], int)
        batch_global_lf = np.array(
            [g for g in batch_global_lf if not selected_mask[g]], int)

        # HF points enter training set; LF points are recorded but only
        # used to update the GP prior in BAMS_encoded (they're not labelled
        # with the expensive real metric).
        if len(batch_global_hf) == 0 and len(batch_global_lf) == 0:
            print(f"[WARN] Iteration {it}: no new points. Continuing.")
            # Save even on empty iteration so file always exists
            if args.baseline != "scout":
                np.save(out / "train_indices.npy", train_idx)
            continue

        selected_mask[batch_global_hf] = True
        selected_mask[batch_global_lf] = True
        # train_idx tracks ALL evaluated points (HF + LF) for plotting.
        # hf_train_idx tracks only HF points used to train the model.
        all_new = np.concatenate([batch_global_hf, batch_global_lf])
        train_idx = np.concatenate([train_idx, batch_global_hf])

        # train_idx = np.concatenate([train_idx, all_new])
        hf_observed.update(batch_global_hf.tolist())
        lf_observed.update(batch_global_lf.tolist())

        print(f"  HF selected={len(batch_global_hf)}  "
              f"LF selected={len(batch_global_lf)}  "
              f"TTC(HF)={y_target[batch_global_hf].tolist() if len(batch_global_hf) else []}")

        # ── Save incrementally after every iteration ──────────────────────
        if args.baseline != "scout":
            np.save(out / "train_indices.npy", train_idx)

        # ── Optional cumulative plot ───────────────────────────────────────
        if args.make_tsne_plots:
            plot_cumulative_selection(
                Z                 = Z_tsne,
                vis_idx           = vis_idx,
                train_idx_so_far  = train_idx,
                initial_train_idx = initial_idx,
                y_target          = y_target,
                hook_global_idx   = hook_global,
                output_path       = out / f"cumulative_iter_{it:02d}.png",
                iteration         = it,
                target_col_label  = args.target_col,
            )

    # ── Save ───────────────────────────────────────────────────────────────
    # scout manages its own save inside run_scout — don't overwrite it here
    if args.baseline != "scout":
        np.save(out / "train_indices.npy", train_idx)
        if lf_observed:
            np.save(out / "lf_observed_indices.npy",
                    np.array(sorted(lf_observed), int))
        if hf_observed:
            np.save(out / "hf_observed_indices.npy",
                    np.array(sorted(hf_observed), int))

    final_size = len(np.load(out / "train_indices.npy")) if args.baseline == "scout" else len(train_idx)
    print(f"\n[DONE]  baseline={args.baseline}  "
          f"final_train_size={final_size:,}  outputs → {out}")
    print(f"[DONE]  train_indices.npy → {out / 'train_indices.npy'}")
    print(f"[DONE]  file exists: {(out / 'train_indices.npy').exists()}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="Nuplan baselines for comparison with 3_combine.py."
    )
    add_common_args(p)

    p.add_argument("--baseline", type=str, required=True,
                   choices=["random", "is", "bnn_cv", "bams_encoded", "scout", "bnn_c"],
                   help=(
                       "random       — uniform random\n"
                       "is           — importance sampling via sim TTC\n"
                       "bnn_cv       — BNN CV-mean, no MI (fast parallel version)\n"
                       "bams_encoded — BAMS in 12-dim encoded space (two fidelities)"
                   ))

    # AL loop
    p.add_argument("--n-acq-iters",         type=int,   default=10)
    p.add_argument("--batch-acq-size",       type=int,   default=5)
    p.add_argument("--candidate-pool-size",  type=int,   default=5000)
    p.add_argument("--remove-unknown",       action="store_true")

    # IS
    p.add_argument("--is-beta",              type=float, default=8.0)

    # BNN-CV
    p.add_argument("--bnn-epochs",           type=int,   default=1200,
                   help="Matches 3_combine.py default epochs_per_iter")
    p.add_argument("--cv-fallback-k",        type=int,   default=80)
    p.add_argument("--cv-n-jobs",            type=int,   default=-1)

    # BAMS encoded
    p.add_argument("--encoder-path",         type=str,   default="",
                   help="Path to encoder_weights.pt from train_encoder.py")
    p.add_argument("--bams-threshold",       type=float, default=0.43,
                   help="γ: TTC below this = failure (paper uses 0.43)")
    p.add_argument("--bams-lf-cost",         type=float, default=0.15,
                   help="Cost of low-fidelity (open_loop_TTC) evaluation")
    p.add_argument("--bams-n-clusters",      type=int,   default=6,
                   help="S clusters for BAMS (paper uses 6)")
    p.add_argument("--bams-gp-max-train",    type=int,   default=200,
                   help="Max HF observations used to train the BAMS GP "
                        "(keeps GP inference tractable)")

    # Plots
    p.add_argument("--make-tsne-plots",      action="store_true")

    # SCOUT-specific (mirrors 3_combine.py args)
    p.add_argument("--scout-mi-shortlist",  type=int,   default=500)
    p.add_argument("--scout-low-corr-pool", type=int,   default=50)
    p.add_argument("--scout-corr-mode",     type=str,   default="abs",
                   choices=["abs", "raw"])

    # MI hyperparameters (used by scout and bams_encoded)
    p.add_argument("--n-clusters",      type=int,   default=20)
    p.add_argument("--radius-quantile", type=float, default=0.90)
    p.add_argument("--pi-new",          type=float, default=0.10)
    p.add_argument("--eps-exist",       type=float, default=1e-8)
    p.add_argument("--tau-scale",       type=float, default=1.0)
    p.add_argument("--novelty-radius",  type=float, default=1.5)
    p.add_argument("--gamma",           type=float, default=1.0)

    # BNN-C hyperparameters
    p.add_argument("--bnn-c-proxy-n",          type=int,   default=20_000,
                   help="Number of open-loop proxy samples for classifier training")
    p.add_argument("--bnn-c-failure-threshold", type=float, default=0.3,
                   help="open_loop_TTC <= this → failure label for classifier")
    p.add_argument("--bnn-c-success-threshold", type=float, default=0.5,
                   help="p_fail < this → predicted success (kept for clustering)")
    p.add_argument("--bnn-c-cls-epochs",        type=int,   default=1000,
                   help="Epochs for open-loop failure classifier training")
    p.add_argument("--bnn-c-n-mc",              type=int,   default=20,
                   help="MC-dropout samples for classifier + CL-BNN prediction")


    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
