#!/usr/bin/env python3
"""
scripts/nuplan/train_encoder.py
--------------------------------
Train a bottleneck autoencoder that compresses the concatenated nuplan
embedding (embedding_agent_ego + embedding_agent_avg + embedding_road_avg)
down to a 12-dimensional scenario space suitable for GP-based BAMS.

Why 12 dimensions?
------------------
The BAMS paper (Sinha et al. 2024, §4) uses a 12-dim representation.
GPs scale as O(n³) in training and O(n²) in prediction; keeping the input
space small is critical for tractable posterior covariance computation.

Architecture
------------
Encoder:  d_in → 256 → 64 → 12   (ReLU, BatchNorm)
Decoder:  12   → 64 → 256 → d_in (ReLU, final linear)
Loss:     MSE reconstruction + 0.001 * L2 weight penalty

After training the encoder weights are saved to disk.  The BAMS baseline
in 4_baselines.py loads the encoder and uses it to project every scenario
into the 12-dim space before running BAMS.

Example
-------
python scripts/nuplan/train_encoder.py \
    --output-dir outputs/nuplan/encoder \
    --latent-dim 12 --epochs 200 --batch-size 512

Outputs
-------
outputs/nuplan/encoder/
    encoder_weights.pt      — encoder state dict + metadata
    reconstruction_loss.npy — per-epoch loss curve
"""

import argparse
import sys
from pathlib import Path
import torch.nn as nn
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from utils.nuplan.data_utils import set_seed, load_and_prepare, build_concatenated_embedding, DEFAULT_PARQUET


# ---------------------------------------------------------------------------
# Model  (defined in utils/nuplan/encoder_model.py to avoid import conflicts)
# ---------------------------------------------------------------------------

from utils.nuplan.encoder_model import ScenarioEncoder  # noqa: F401


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_encoder(
    X_np:       np.ndarray,
    latent_dim: int   = 12,
    epochs:     int   = 200,
    batch_size: int   = 512,
    lr:         float = 1e-3,
    weight_decay: float = 1e-3,
    device:     str   = "cpu",
    log_every:  int   = 10,
) -> tuple:
    """
    Train the ScenarioEncoder on X_np.

    Returns
    -------
    model      : trained ScenarioEncoder
    loss_curve : (epochs,) reconstruction loss per epoch
    """
    X_t  = torch.tensor(X_np, dtype=torch.float32, device=device)
    ds   = TensorDataset(X_t)
    dl   = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = ScenarioEncoder(input_dim=X_np.shape[1], latent_dim=latent_dim).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    mse   = nn.MSELoss()

    loss_curve = []
    model.train()
    for ep in range(epochs):
        ep_loss = 0.0
        for (batch,) in dl:
            opt.zero_grad()
            x_hat, _ = model(batch)
            loss = mse(x_hat, batch)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(batch)
        ep_loss /= len(X_np)
        loss_curve.append(ep_loss)
        if ep % log_every == 0 or ep == epochs - 1:
            print(f"  [ENCODER] epoch={ep:04d}  recon_loss={ep_loss:.6f}")

    return model, np.array(loss_curve)


@torch.no_grad()
def encode_all(model: ScenarioEncoder, X_np: np.ndarray,
               device: str = "cpu", batch_size: int = 4096) -> np.ndarray:
    """Project X_np into the latent space. Returns (N, latent_dim) array."""
    model.eval()
    parts = []
    for s in range(0, len(X_np), batch_size):
        x_t = torch.tensor(X_np[s:s + batch_size], dtype=torch.float32, device=device)
        parts.append(model.encode(x_t).cpu().numpy())
    return np.concatenate(parts, axis=0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"[INFO] device={device}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load & embed ──────────────────────────────────────────────────────
    df = load_and_prepare(
        DEFAULT_PARQUET, args.target_col, args.cv_col,
        remove_unknown=True,
    )
    n = len(df)
    print(f"[INFO] {n:,} scenarios")

    X_raw = build_concatenated_embedding(df)
    X_all = StandardScaler().fit_transform(
        np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    )
    print(f"[INFO] X_all shape: {X_all.shape}  →  latent_dim={args.latent_dim}")

    # ── Train ─────────────────────────────────────────────────────────────
    model, loss_curve = train_encoder(
        X_all,
        latent_dim   = args.latent_dim,
        epochs       = args.epochs,
        batch_size   = args.batch_size,
        lr           = args.lr,
        weight_decay = args.weight_decay,
        device       = device,
        log_every    = max(1, args.epochs // 20),
    )

    # ── Encode all & compute variance retained ────────────────────────────
    Z_all = encode_all(model, X_all, device=device)
    print(f"[INFO] Encoded shape: {Z_all.shape}")
    print(f"[INFO] Latent std per dim: {Z_all.std(axis=0).round(3)}")
    print(f"[INFO] Final recon loss: {loss_curve[-1]:.6f}")

    # ── Save ──────────────────────────────────────────────────────────────
    weights_path = out / "encoder_weights.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim":        X_all.shape[1],
            "latent_dim":       args.latent_dim,
            "scaler_mean":      X_all.mean(axis=0).tolist(),   # already scaled; for reference
            "args":             vars(args),
        },
        weights_path,
    )
    np.save(out / "Z_encoded.npy",        Z_all)
    np.save(out / "reconstruction_loss.npy", loss_curve)
    print(f"[INFO] Encoder saved → {weights_path}")
    print(f"[INFO] Encoded scenarios → {out / 'Z_encoded.npy'}")
    print(f"\n[DONE]  Run 4_baselines.py --baseline bams_encoded "
          f"--encoder-path {weights_path}")


def build_parser():
    p = argparse.ArgumentParser(
        description="Train bottleneck autoencoder for BAMS 12-dim scenario space."
    )
    # p.add_argument("--parquet",       type=str, required=True)
    p.add_argument("--target-col",    type=str, default="closed_loop_ttc")
    p.add_argument("--cv-col",        type=str, default="open_loop_ttc")
    p.add_argument("--latent-dim",    type=int, default=12)
    p.add_argument("--epochs",        type=int, default=200)
    p.add_argument("--batch-size",    type=int, default=512)
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--weight-decay",  type=float, default=1e-3)
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--cpu",           action="store_true")
    p.add_argument("--output-dir",    type=str, default="outputs/nuplan/encoder")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())