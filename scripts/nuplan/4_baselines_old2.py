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
COMMON="--random-state 42 \
        --n-sample 10 \
        --n-acq-iters 20 \
        --batch-acq-size 5 \
        --remove-unknown"
 python scripts/nuplan/4_baselines.py --baseline bams_encoded     --encoder-path outputs/nuplan/encoder/encoder_weights.pt     $COMMON 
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
python scripts/nuplan/4_baselines.py --baseline scout  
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
    y_target:        np.ndarray,   # (N,) high-fidelity metric, optional here
    y_cv:            np.ndarray,   # (N,) low-fidelity metric, optional here
    gp_mf,                         # joint GP trained on augmented [z, fidelity]
    batch_size:      int,
    threshold:       float,
    lf_cost:         float = 0.15,
    n_clusters:      int   = 6,
    random_state:    int   = 0,
) -> tuple:
    """
    Run BAMS in the 12-dim encoded space with two fidelity levels.

    Fidelity convention used by bams_baseline:
      high fidelity: m = 1.0, closed_loop_TTC, cost 1.0
      low fidelity:  m = 0.0, open_loop_TTC,   cost lf_cost

    IMPORTANT:
    gp_mf must be trained on augmented inputs [z, m], not on z alone.

    Example training data for gp_mf:
        Z_hf_aug = np.concatenate(
            [Z_hf, np.ones((len(Z_hf), 1))],
            axis=1,
        )

        Z_lf_aug = np.concatenate(
            [Z_lf, np.zeros((len(Z_lf), 1))],
            axis=1,
        )

        X_aug = np.concatenate([Z_hf_aug, Z_lf_aug], axis=0)
        y_aug = np.concatenate([y_hf, y_lf], axis=0)

        gp_mf = train_gp(X_aug, y_aug)

    Returns
    -------
    hf_local_idx:
        Indices into pool_global_idx selected for high-fidelity evaluation.

    lf_local_idx:
        Indices into pool_global_idx selected for low-fidelity evaluation.

    selected_cost:
        Cost array corresponding to the full selected action list.

    selected_local:
        All selected local indices into pool_global_idx.

    selected_fid:
        Fidelity labels, entries are "high" or "low".
    """
    

    Z_pool = Z_encoded[pool_global_idx]

    # All pool points are available for low-fidelity evaluation.
    lf_available_idx = np.arange(len(pool_global_idx), dtype=int)

    # BAMS budget is in high-fidelity cost units.
    # If batch_size means "equivalent HF budget", this is correct.
    total_budget = float(batch_size)

    selected_local, selected_fid, selected_cost = bams_acquisition(
        pool_Z=Z_pool,
        gp_mf=gp_mf,
        total_budget=total_budget,
        high_threshold=threshold,
        high_cost=1.0,
        low_cost=lf_cost,
        n_clusters=min(n_clusters, max(2, len(pool_global_idx) // 5)),
        high_fidelity_value=1.0,
        low_fidelity_value=0.0,
        low_fidelity_available_idx=lf_available_idx,
        exclude_high_idx=None,
        exclude_low_idx=None,
        pool_weights=None,
        random_state=random_state,
    )

    selected_fid = np.asarray(selected_fid)

    hf_local_idx = selected_local[selected_fid == "high"]
    lf_local_idx = selected_local[selected_fid == "low"]

    return hf_local_idx, lf_local_idx, selected_cost, selected_local, selected_fid
# def _bams_encoded_acquisition(
#     pool_global_idx: np.ndarray,
#     Z_encoded:       np.ndarray,   # (N, 12) encoded space for ALL points
#     y_target:        np.ndarray,   # (N,) high-fidelity metric (closed_loop_TTC)
#     y_cv:            np.ndarray,   # (N,) low-fidelity metric  (open_loop_TTC)
#     gp_hf,                         # GP trained on high-fidelity observations
#     gp_lf,                         # GP trained on low-fidelity observations (may be same)
#     batch_size:      int,
#     threshold:       float,
#     lf_cost:         float = 0.15,
#     n_clusters:      int   = 6,
#     random_state:    int   = 0,
# ) -> tuple:
#     """
#     Run BAMS in the 12-dim encoded space with two fidelity levels:
#       Level 0 (HF): closed_loop_TTC  — cost 1.0
#       Level 1 (LF): open_loop_TTC    — cost lf_cost

#     The GP models the real-valued performance metric in encoded space.
#     All pool points are available at both fidelities.

#     Returns
#     -------
#     hf_local_idx : indices into pool_global_idx selected for high-fidelity eval
#     lf_local_idx : indices into pool_global_idx selected for low-fidelity eval
#     """
#     Z_pool = Z_encoded[pool_global_idx]
#     lf_idx = np.arange(len(pool_global_idx))   # all pool points have LF available


#     selected_local, selected_fid = bams_acquisition(
#         pool_Z            = Z_pool,
#         gp_hf                = gp_hf,
#         gp_lf                = gp_lf,
#         batch_size        = batch_size,
#         threshold         = threshold,
#         n_clusters        = min(n_clusters, max(2, len(pool_global_idx) // 5)),
#         low_fidelity_idx  = lf_idx,
#         low_fidelity_cost = lf_cost,
#         random_state      = random_state,
#     )
#     hf_local = selected_local[selected_fid == 0]
#     lf_local = selected_local[selected_fid == 1]
#     return hf_local, lf_local


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    set_seed(args.random_state)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    # out    = Path(args.output_dir)
    out = Path(f"{args.output_dir}/nuplan/baselines/{args.baseline}")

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
        elif args.baseline == "bams_encoded":
            # Build one augmented multi-fidelity GP on encoded space.
            #
            # Fidelity convention:
            #   HF / target / closed-loop: m = 1.0
            #   LF / proxy  / open-loop:   m = 0.0
            #
            # The augmented GP is trained on [Z, m], so BAMS can score both HF and LF
            # actions by their reduction in high-fidelity target uncertainty.

            from utils.nuplan.gp_utils_nuplan import train_gp_nuplan

            hf_idx_arr = np.array(sorted(hf_observed), dtype=int)

            # You need an LF-observed set. If your runner already tracks lf_observed,
            # use that. Otherwise, if y_cv is available for all points, using all
            # currently available LF/proxy data is reasonable.
            if "lf_observed" in locals():
                lf_idx_arr = np.array(sorted(lf_observed), dtype=int)
            else:
                # Fallback: assume LF/proxy y_cv is already available for all non-NaN points.
                lf_idx_arr = np.where(np.isfinite(y_cv))[0].astype(int)

            # -----------------------------
            # HF training data: [Z, 1]
            # -----------------------------
            Z_train_hf = Z_encoded[hf_idx_arr]
            y_train_hf = y_target[hf_idx_arr]

            valid_hf = np.isfinite(y_train_hf)
            Z_train_hf = Z_train_hf[valid_hf]
            y_train_hf = y_train_hf[valid_hf]

            # -----------------------------
            # LF training data: [Z, 0]
            # -----------------------------
            Z_train_lf = Z_encoded[lf_idx_arr]
            y_train_lf = y_cv[lf_idx_arr]

            valid_lf = np.isfinite(y_train_lf)
            Z_train_lf = Z_train_lf[valid_lf]
            y_train_lf = y_train_lf[valid_lf]

            # Subsample HF for GP tractability.
            if len(Z_train_hf) > args.bams_gp_max_train:
                sub_hf = rng.choice(len(Z_train_hf), args.bams_gp_max_train, replace=False)
                Z_train_hf = Z_train_hf[sub_hf]
                y_train_hf = y_train_hf[sub_hf]

            # Subsample LF separately. If you do not have a separate LF cap, reuse the same cap.
            # You can add args.bams_lf_gp_max_train later if needed.
            if len(Z_train_lf) > args.bams_gp_max_train:
                sub_lf = rng.choice(len(Z_train_lf), args.bams_gp_max_train, replace=False)
                Z_train_lf = Z_train_lf[sub_lf]
                y_train_lf = y_train_lf[sub_lf]

            if len(Z_train_hf) < 2 or len(Z_train_lf) < 2:
                print(
                    f"[WARN] Not enough BAMS training data: "
                    f"HF={len(Z_train_hf)}, LF={len(Z_train_lf)}; falling back to random."
                )
                batch_global_hf = pool_idx[
                    random_acquisition(X_all[pool_idx], args.batch_acq_size, rng)
                ]
                batch_global_lf = np.array([], dtype=int)

            else:
                Z_hf_aug = np.concatenate(
                    [
                        Z_train_hf,
                        np.ones((len(Z_train_hf), 1), dtype=Z_train_hf.dtype),
                    ],
                    axis=1,
                )

                Z_lf_aug = np.concatenate(
                    [
                        Z_train_lf,
                        np.zeros((len(Z_train_lf), 1), dtype=Z_train_lf.dtype),
                    ],
                    axis=1,
                )

                Z_train_mf = np.concatenate([Z_hf_aug, Z_lf_aug], axis=0)
                y_train_mf = np.concatenate([y_train_hf, y_train_lf], axis=0)

                try:
                    gp_mf = train_gp_nuplan(Z_train_mf, y_train_mf)

                except Exception as e:
                    print(f"[WARN] Multi-fidelity GP training failed ({e}); falling back to random.")
                    batch_global_hf = pool_idx[
                        random_acquisition(X_all[pool_idx], args.batch_acq_size, rng)
                    ]
                    batch_global_lf = np.array([], dtype=int)

                else:
                    hf_local, lf_local, selected_cost, selected_local, selected_fid = _bams_encoded_acquisition(
                        pool_global_idx=pool_idx,
                        Z_encoded=Z_encoded,
                        y_target=y_target,
                        y_cv=y_cv,
                        gp_mf=gp_mf,
                        batch_size=args.batch_acq_size,
                        threshold=args.bams_threshold,
                        lf_cost=args.bams_lf_cost,
                        n_clusters=args.bams_n_clusters,
                        random_state=args.random_state + it,
                    )

                    batch_global_hf = pool_idx[hf_local]
                    batch_global_lf = pool_idx[lf_local]

                    print(
                        f"[BAMS] selected {len(batch_global_hf)} HF and "
                        f"{len(batch_global_lf)} LF actions; "
                        f"total_cost={np.sum(selected_cost):.3f}"
                    )

                    if len(selected_local) > 0:
                        print("[BAMS] selected actions:")
                        for local_i, fid_i, cost_i in zip(selected_local, selected_fid, selected_cost):
                            global_i = pool_idx[int(local_i)]
                            z_i = Z_encoded[global_i]
                            print(
                                f"  global={global_i}, local={int(local_i)}, "
                                f"fid={fid_i}, cost={cost_i:.3f}, "
                                f"y_target={y_target[global_i] if np.isfinite(y_target[global_i]) else np.nan}, "
                                f"y_cv={y_cv[global_i] if np.isfinite(y_cv[global_i]) else np.nan}"
                            )
        # elif args.baseline == "bams_encoded":
        #     # Build GP on encoded space using current HF observations
        #     from utils.nuplan.gp_utils_nuplan import train_gp_nuplan

        #     hf_idx_arr = np.array(sorted(hf_observed), int)
        #     Z_train_hf = Z_encoded[hf_idx_arr]
        #     y_train_hf = y_target[hf_idx_arr]

        #     # Use a subset for GP tractability
        #     if len(hf_idx_arr) > args.bams_gp_max_train:
        #         sub = rng.choice(len(hf_idx_arr), args.bams_gp_max_train, replace=False)
        #         Z_train_hf = Z_train_hf[sub]
        #         y_train_hf = y_train_hf[sub]

        #     try:
        #         gp_hf = train_gp_nuplan(Z_train_hf, y_train_hf)
        #     except Exception as e:
        #         print(f"[WARN] GP training failed ({e}); falling back to random.")
        #         batch_global_hf = pool_idx[
        #             random_acquisition(X_all[pool_idx], args.batch_acq_size, rng)
        #         ]
        #         batch_global_lf = np.array([], dtype=int)
        #     else:
        #         hf_local, lf_local = _bams_encoded_acquisition(
        #             pool_global_idx = pool_idx,
        #             Z_encoded       = Z_encoded,
        #             y_target        = y_target,
        #             y_cv            = y_cv,
        #             gp_hf           = gp_hf,
        #             gp_lf           = gp_hf,   # same GP; LF adds noise implicitly
        #             batch_size      = args.batch_acq_size,
        #             threshold       = args.bams_threshold,
        #             lf_cost         = args.bams_lf_cost,
        #             n_clusters      = args.bams_n_clusters,
        #             random_state    = args.random_state + it,
        #         )
        #         batch_global_hf = pool_idx[hf_local]
        #         batch_global_lf = pool_idx[lf_local]

        elif args.baseline == "scout":
            # Full SCOUT pipeline (MI + BNN-CV), matching 3_combine.py exactly
            # scout_out = Path(args.output_dir)
            scout_out = Path(f"{args.output_dir}/nuplan/baselines/{args.baseline}")
            run_scout(
                df               = df,
                X_all            = X_all,
                y_target         = y_target,
                y_cv             = y_cv,
                Z_tsne           = Z_tsne,
                vis_idx          = vis_idx,
                initial_idx      = initial_idx,
                output_dir       = scout_out,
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
            continue

        selected_mask[batch_global_hf] = True
        selected_mask[batch_global_lf] = True
        # train_idx tracks ALL evaluated points (HF + LF) for plotting.
        # hf_train_idx tracks only HF points used to train the model.
        all_new = np.concatenate([batch_global_hf, batch_global_lf])
        train_idx = np.concatenate([train_idx, all_new])
        hf_observed.update(batch_global_hf.tolist())
        lf_observed.update(batch_global_lf.tolist())

        print(f"  HF selected={len(batch_global_hf)}  "
              f"LF selected={len(batch_global_lf)}  "
              f"TTC(HF)={y_target[batch_global_hf].tolist() if len(batch_global_hf) else []}")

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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="Nuplan baselines for comparison with 3_combine.py."
    )
    add_common_args(p)

    p.add_argument("--baseline", type=str, required=True,
                   choices=["random", "is", "bnn_cv", "bams_encoded", "scout"],
                   help=(
                       "random       — uniform random\n"
                       "is           — importance sampling via sim TTC\n"
                       "bnn_cv       — BNN CV-mean, no MI (fast parallel version)\n"
                       "bams_encoded — BAMS in 12-dim encoded space (two fidelities)"
                   ))

    # AL loop
    p.add_argument("--n-acq-iters",         type=int,   default=10)
    p.add_argument("--batch-acq-size",       type=int,   default=10)
    p.add_argument("--candidate-pool-size",  type=int,   default=5000)
    p.add_argument("--remove-unknown",       action="store_true")

    # IS
    p.add_argument("--is-beta",              type=float, default=8.0)

    # BNN-CV
    p.add_argument("--bnn-epochs",           type=int,   default=2000,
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
    p.add_argument("--n-clusters",      type=int,   default=15)
    p.add_argument("--radius-quantile", type=float, default=0.90)
    p.add_argument("--pi-new",          type=float, default=0.10)
    p.add_argument("--eps-exist",       type=float, default=1e-8)
    p.add_argument("--tau-scale",       type=float, default=1.0)
    p.add_argument("--novelty-radius",  type=float, default=4.0)
    p.add_argument("--gamma",           type=float, default=1.0)

    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
