#!/usr/bin/env python3
"""
scripts/nuplan/train_model_star.py
------------------------------------
Train model* — a BNN trained on the ENTIRE nuplan dataset.

model* serves as the oracle/ground-truth surrogate.  All other BNNs
(trained on subsets selected by SCOUT, random sampling, IS, BAMS) are
evaluated by comparing their predictions to model*'s predictions via MSE.

This gives a principled evaluation that does not require knowing the true
y_target for every point in the dataset — instead model* provides a
consistent reference whose predictions we can compute everywhere.

Outputs
-------
<output_dir>/model_star.pt        — saved BNN weights + metadata
<output_dir>/model_star_preds.npy — (N,) mean predictions on all N scenarios
<output_dir>/model_star_std.npy   — (N,) predictive std (epistemic)

Example
-------
python scripts/nuplan/train_model_star.py \
    --output-dir outputs/nuplan/model_star \
    --epochs 10000 \
    --n-draws 50
    -remove-unknown True
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from utils.nuplan.data_utils   import set_seed, load_and_prepare, build_concatenated_embedding, DEFAULT_PARQUET
from utils.nuplan.bnn_utils    import HeteroBNNEmbedding, train_bnn, batched_posterior_draws
from utils.nuplan.al_utils     import add_common_args


def main(args):
    set_seed(args.random_state)
    device  = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load full dataset ─────────────────────────────────────────────────
    print(f"[model*] Loading {DEFAULT_PARQUET}…")
    df = load_and_prepare(
        DEFAULT_PARQUET, args.target_col, args.cv_col,
        args.scenario_type_col, remove_unknown=True,
    )
    y_all = df[args.target_col].to_numpy(np.float32)
    n     = len(df)
    print(f"[model*] Dataset: {n:,} scenarios")

    X_raw = build_concatenated_embedding(df)
    scaler = StandardScaler()
    X_all  = scaler.fit_transform(
        np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    ).astype(np.float32)

    # ── Train on all data ─────────────────────────────────────────────────
    print(f"[model*] Training BNN on {n:,} scenarios  (epochs={args.epochs})…")
    model = HeteroBNNEmbedding(
        input_dim=X_all.shape[1], p_drop=args.dropout
    ).to(device)
    train_bnn(
        model, X_all, y_all,
        epochs=args.epochs, lr=args.lr,
        weight_decay=args.weight_decay, device=device,
    )

    # ── Predict on all data ───────────────────────────────────────────────
    print(f"[model*] Drawing {args.n_draws} posterior samples on {n:,} scenarios…")
    draws = batched_posterior_draws(
        model, X_all, n_draws=args.n_draws,
        device=device, batch_size=args.batch_size,
    )   # (n_draws, N)
    preds_mean = draws.mean(axis=0)   # (N,)
    preds_std  = draws.std(axis=0)    # (N,)

    # ── Save ──────────────────────────────────────────────────────────────
    weights_path = out_dir / "model_star.pt"
    torch.save(
        dict(
            model_state_dict = model.state_dict(),
            input_dim        = X_all.shape[1],
            dropout          = args.dropout,
            n_train          = n,
            scaler_mean      = scaler.mean_.tolist(),
            scaler_scale     = scaler.scale_.tolist(),
            args             = vars(args),
        ),
        weights_path,
    )
    np.save(out_dir / "model_star_preds.npy", preds_mean)
    np.save(out_dir / "model_star_std.npy",   preds_std)
    np.save(out_dir / "y_all.npy",            y_all)

    print(f"[model*] pred range: [{preds_mean.min():.4f}, {preds_mean.max():.4f}]")
    print(f"[model*] y    range: [{y_all.min():.4f}, {y_all.max():.4f}]")
    mse_self = float(np.mean((preds_mean - y_all) ** 2))
    print(f"[model*] MSE vs true y: {mse_self:.6f}")
    print(f"\n[DONE]  model* saved → {weights_path}")


def build_parser():
    p = argparse.ArgumentParser(
        description="Train model* (BNN on full dataset) as oracle reference."
    )
    add_common_args(p)
    p.add_argument("--epochs",   type=int,   default=2800)
    p.add_argument("--n-draws",  type=int,   default=50,
                   help="MC-dropout draws for predictive mean/std")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
