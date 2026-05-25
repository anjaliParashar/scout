#!/usr/bin/env python3
"""
scripts/nuplan/5_bnn_baselines.py
-----------------------------------
Train BNN baselines for nuplan.

Baseline A — BNN-RS  (Random Sampling)
    Trains a BNN on EXACTLY the same scenarios collected by the random
    sampling baseline.  Pass --train-indices to the random baseline's
    train_indices.npy — no re-selection, no seeding.

Baseline B — BNN-IS  (Importance Sampling)
    Draws the shared initial seed (same random_state + n_sample as all
    other methods), then adds IS-weighted scenarios up to the full budget.

Usage
-----
# BNN-RS: use random baseline's exact data
python scripts/nuplan/5_bnn_baselines.py $COMMON \
    --baseline      rs \
    --train-indices outputs/nuplan/baselines/random/train_indices.npy \
    --output-dir    outputs/nuplan/baselines/bnn_rs

# BNN-IS: seed-matched IS acquisition
python scripts/nuplan/5_bnn_baselines.py $COMMON \\
    --baseline   is \\
    --is-beta    8.0 \\
    --output-dir outputs/nuplan/baselines/bnn_is

where COMMON = --parquet ... --random-state 42 --n-sample 10
               --n-acq-iters 20 --batch-acq-size 5 --remove-unknown
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from utils.nuplan.data_utils import set_seed, load_and_prepare, build_concatenated_embedding
from utils.nuplan.bnn_utils  import HeteroBNNEmbedding, train_bnn, batched_posterior_draws
from utils.nuplan.al_utils   import add_common_args


def main(args):
    set_seed(args.random_state)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    out    = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load dataset ──────────────────────────────────────────────────────
    print(f"[{args.baseline.upper()}] Loading {args.parquet}…")
    df = load_and_prepare(
        args.parquet, args.target_col, args.cv_col,
        args.scenario_type_col, remove_unknown=args.remove_unknown,
    )
    y_target = df[args.target_col].to_numpy(np.float32)
    y_cv     = df[args.cv_col].to_numpy(np.float32)
    n        = len(df)
    print(f"[{args.baseline.upper()}] {n:,} scenarios after filtering")

    X_all = StandardScaler().fit_transform(
        np.nan_to_num(build_concatenated_embedding(df),
                      nan=0.0, posinf=0.0, neginf=0.0)
    ).astype(np.float32)

    # ── Select training indices ───────────────────────────────────────────
    if args.baseline == "rs":
        # Use exactly the random baseline's collected indices — no re-selection
        if not args.train_indices:
            raise ValueError(
                "--train-indices is required for --baseline rs.\n"
                "Pass the random baseline's train_indices.npy, e.g.:\n"
                "  --train-indices outputs/nuplan/baselines/random/train_indices.npy"
            )
        train_idx = np.load(args.train_indices)
        print(f"[RS] Loaded {len(train_idx)} indices from {args.train_indices}")

    elif args.baseline == "is":
        rng   = np.random.default_rng(args.random_state)
        # Shared initial seed — identical draw to 4_baselines.py
        n_init = min(args.n_sample, n)
        init_idx = rng.choice(n, n_init, replace=False)
        print(f"[IS] Shared seed: {n_init} scenarios")

        # IS-weighted additional scenarios
        n_add  = min(args.n_acq_iters * args.batch_acq_size, n - n_init)
        pool   = np.array([i for i in range(n) if i not in set(init_idx.tolist())])
        scores = -y_cv[pool].astype(np.float64)
        scores = (scores - scores.mean()) / (scores.std() + 1e-8)
        logits = args.is_beta * scores - (args.is_beta * scores).max()
        q      = np.exp(logits); q /= q.sum()
        extra  = pool[rng.choice(len(pool), n_add, replace=False, p=q)]
        train_idx = np.concatenate([init_idx, extra])
        print(f"[IS] Total: {len(train_idx)} ({n_init} seed + {n_add} IS)")

        # IS diagnostic
        thresh = np.quantile(y_target, 0.05)
        print(f"[IS] Failure frac in IS sample: "
              f"{np.mean(y_target[extra] <= thresh):.3f}  "
              f"(population: {np.mean(y_target <= thresh):.3f})")
    else:
        raise ValueError(f"Unknown baseline: {args.baseline!r}")

    # Save indices
    np.save(out / "train_indices.npy", train_idx)
    print(f"[{args.baseline.upper()}] train_indices saved: {len(train_idx)}")

    # ── Train BNN ─────────────────────────────────────────────────────────
    print(f"[{args.baseline.upper()}] Training BNN  "
          f"n={len(train_idx)}  epochs={args.epochs}…")
    model = HeteroBNNEmbedding(
        input_dim=X_all.shape[1], p_drop=args.dropout
    ).to(device)
    train_bnn(model, X_all[train_idx], y_target[train_idx],
              epochs=args.epochs, lr=args.lr,
              weight_decay=args.weight_decay, device=device)

    # ── Predict on all N ──────────────────────────────────────────────────
    print(f"[{args.baseline.upper()}] Predicting on {n:,} scenarios "
          f"({args.n_draws} draws)…")
    draws = batched_posterior_draws(
        model, X_all, n_draws=args.n_draws,
        device=device, batch_size=args.batch_size,
    )
    np.save(out / "preds_mean.npy", draws.mean(axis=0))
    np.save(out / "preds_std.npy",  draws.std(axis=0))
    torch.save(dict(model_state_dict=model.state_dict(),
                    input_dim=X_all.shape[1],
                    n_train=len(train_idx)),
               out / f"bnn_{args.baseline}.pt")

    print(f"[DONE]  n_train={len(train_idx)}  outputs → {out}")


def build_parser():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--baseline",
                   type=str, required=True, choices=["rs", "is"])
    # These mirror 4_baselines.py so the same $COMMON block works for all scripts
    p.add_argument("--n-acq-iters",    type=int, default=20)
    p.add_argument("--batch-acq-size", type=int, default=5)
    # p.add_argument("--n-hooks",        type=int, default=20)
    # p.add_argument("--hook-quantile",  type=float, default=0.05)
    p.add_argument("--candidate-pool-size", type=int, default=10_000)
    p.add_argument("--cv-fallback-k",  type=int, default=80)
    p.add_argument("--make-tsne-plots", action="store_true")
    p.add_argument("--train-indices",
                   type=str, default="",
                   help="[rs only] path to random baseline's train_indices.npy")
    p.add_argument("--epochs",    type=int,   default=1200)
    p.add_argument("--n-draws",   type=int,   default=50)
    p.add_argument("--is-beta",   type=float, default=8.0)
    p.add_argument("--remove-unknown", action="store_true")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
