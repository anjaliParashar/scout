#!/usr/bin/env python3
"""
scripts/nuplan/plot_paper_results.py
--------------------------------------
Load results from each method's output directory and produce three paper plots:

  1. Retention-recall curve
     Rank all N scenarios by a method-specific score, plot recall of true
     failures (y_target <= threshold) at each retention level k.
     X-axis is scaled by p_gamma_N (number of true failures) so x=1 means
     "retained exactly as many scenarios as there are expected failures".

  2. Mean pairwise distance in encoder space vs number of samples
     (higher = more diverse coverage of the scenario space)

  3. Average distance to nearest hook vs number of samples
     (lower = method is converging toward known failure regions)

Ranking scores per method
--------------------------
  scout / bnn_cv : retrain BNN on collected points, score all N by −BNN_mean
                   (negated so low TTC → high score → retained first)
  bams_encoded   : same — BNN on collected points (no GP in nuplan setup)
  is             : −open_loop_TTC directly (no model needed)
  random         : uniform random scores (averaged over seeds for a smooth curve)

Directory structure expected
----------------------------
  <results_dir>/<method>/train_indices.npy

Example
-------
python scripts/nuplan/plot_paper_results.py \
    --encoder-path   outputs/nuplan/encoder/encoder_weights.pt \
    --results-dir    outputs/nuplan/baselines \
    --methods        random is bnn_cv bnn_is bams_encoded scout bnn_rs\
    --hook-path      outputs/nuplan/baselines/scout/hook_global_idx.npy \
    --n-init         10 \
    --threshold      0.3 \
    --output-dir     outputs/nuplan/paper_plots

python scripts/nuplan/plot_paper_results.py \
    --encoder-path   outputs/nuplan/encoder/encoder_weights.pt \
    --results-dir    outputs/nuplan/baselines \
    --methods        random is bnn_cv bams_encoded scout bnn_rs\
    --hook-path      outputs/nuplan/baselines/scout/hook_global_idx.npy \
    --n-init         10 \
    --threshold      0.5 \
    --output-dir     outputs/nuplan/paper_plots
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from utils.nuplan.data_utils    import load_and_prepare, build_concatenated_embedding, DEFAULT_PARQUET
from utils.nuplan.encoder_model import ScenarioEncoder
from utils.nuplan.bnn_utils     import HeteroBNNEmbedding, train_bnn, batched_posterior_draws
from utils.nuplan.paper_utils   import (
    load_method_outputs, retention_recall_curve,
    cumulative_avg_ttc_curve, prediction_accuracy_on_failures,
)
from utils.baseline.bnn_cv_baseline import train_bnn_surrogate


import torch


# ---------------------------------------------------------------------------
# Encoder helpers
# ---------------------------------------------------------------------------

def _load_encoder(encoder_path: str, device: str) -> ScenarioEncoder:
    ckpt  = torch.load(encoder_path, map_location=device)
    model = ScenarioEncoder(
        input_dim  = ckpt["input_dim"],
        latent_dim = ckpt["latent_dim"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _encode(encoder: ScenarioEncoder, X_np: np.ndarray,
            device: str, batch: int = 4096) -> np.ndarray:
    parts = []
    for s in range(0, len(X_np), batch):
        x_t = torch.tensor(X_np[s:s+batch], dtype=torch.float32, device=device)
        parts.append(encoder.encode(x_t).cpu().numpy())
    return np.concatenate(parts, axis=0)


# ---------------------------------------------------------------------------
# Ranking score per method  (all N scenarios scored, no model fitting needed
# for random/is; BNN refitted for scout/bnn_cv/bams_encoded)
# ---------------------------------------------------------------------------

def _bnn_ranking_score(
    train_idx:  np.ndarray,
    y_target:   np.ndarray,
    X_all:      np.ndarray,
    device:     str,
    n_draws:    int = 50,
    bnn_epochs: int = 300,
) -> np.ndarray:
    """
    Fit BNN on (X_all[train_idx], y_target[train_idx]), then score all N
    scenarios by −posterior_mean so that low TTC → high score.

    Uses fewer epochs than during AL (300 vs 1200) because we only need a
    reasonable ranking, not a tightly-converged surrogate.
    """
    print(f"    Fitting BNN on {len(train_idx)} points "
          f"({bnn_epochs} epochs)…", flush=True)
    model = train_bnn_surrogate(
        X_all[train_idx], y_target[train_idx],
        epochs=bnn_epochs, device=device,
    )
    # MC-dropout draws, shape (n_draws, N)
    draws = batched_posterior_draws(
        model, X_all, n_draws=n_draws, device=device, batch_size=4096,
    )
    mean_pred = draws.mean(axis=0)   # (N,)
    return -mean_pred                # negate: low TTC → high score


def _build_ranking_scores(
    method:     str,
    train_idx:  np.ndarray,
    X_all:      np.ndarray,
    y_target:   np.ndarray,
    y_cv:       np.ndarray,
    device:     str,
    bnn_epochs: int,
    n_bnn_draws: int,
    n_random_seeds: int,
) -> np.ndarray:
    """
    Return (N,) ranking scores for the method.
    Higher score → ranked first → retained first in the curve.
    """
    N = len(y_target)

    if method in ("scout", "bnn_cv", "bams_encoded", "bnn_rs"):
        # All three use a BNN surrogate in the nuplan setting
        return _bnn_ranking_score(
            train_idx, y_target, X_all, device, n_bnn_draws, bnn_epochs,
        )

    elif method == "is":
        # IS ranks by −open_loop_TTC (no model needed)

        # Rank only the collected points by the IS score used to select them.
        # Scenarios not in train_idx were never evaluated — leave them unscored.
        # _retention_recall_curve_collected() handles this case.
        scores = np.full(len(y_target), -np.inf)           # unobserved = never retained
        scores[train_idx] = -y_cv[train_idx]   # IS score for observed points only
        return scores
        # return -y_cv
    

    elif method == "random":
        # Average over multiple random shuffles → expected diagonal
        rng   = np.random.default_rng(0)
        scores = np.stack([rng.random(N) for _ in range(n_random_seeds)], axis=0)
        return scores.mean(axis=0)

    else:
        print(f"  [WARN] No ranking strategy defined for '{method}', "
              f"falling back to −open_loop_TTC")
        return -y_cv


# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------

_STYLE = {
    "scout":        dict(color="#e41a1c", lw=2.2, ls="-",  label="Our"),
    "random":       dict(color="#999999", lw=1.5, ls="--", label="Random"),
    "bnn_rs":           dict(color="#ff7f00", lw=1.5, ls="--", label="BNN-RS"),
    "bnn_cv":       dict(color="#4daf4a", lw=1.5, ls="-.", label="BNN-CV"),
    "bams_encoded": dict(color="#377eb8", lw=1.8, ls=":",  label="BAMS"),
    "bnn_c":      dict(color="#984ea3", lw=1.5, ls="-.", label="BNN-C"),
    # "gp_micv":      dict(color="#984ea3", lw=1.5, ls="-.", label="GP MI+CV"),
    # "gp_cv":        dict(color="#a65628", lw=1.5, ls=":",  label="GP-CV"),
}

def _style(name: str) -> dict:
    return _STYLE.get(name, dict(color="black", lw=1.5, ls="-", label=name))

def _save(fig, path: Path, dpi: int = 200):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 1 — Retention-recall curve
# ---------------------------------------------------------------------------

def plot_cumulative_avg_ttc(
    method_data: dict,
    n_init:      int,
    output_path: Path,
    threshold:   float = 0.3,
):
    """
    Cumulative running average of closed_loop_TTC vs number of samples.

    Each point on the curve is the mean TTC of all scenarios collected up
    to that point.  A method targeting failure regions (low TTC) will trend
    downward; a method covering the space broadly will hover near the dataset
    mean.

    X-axis starts at n_init + 1 so all methods share the same origin.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for name, d in method_data.items():
        st = _style(name)
        ax.plot(d["n_samples_ttc"], d["running_avg"],
                color=st["color"], lw=st["lw"], ls=st["ls"], label=st["label"])

    if n_init > 0:
        ax.axvline(n_init, color="k", lw=0.8, ls=":", alpha=0.5,
                   label=f"End of seed (n={n_init})")

    ax.set_xlabel("Number of samples collected", fontsize=11)
    ax.set_ylabel("Cumulative average closed_loop_TTC", fontsize=11)
    ax.set_title(f"Cumulative average TTC vs samples\n"
                 f"(lower = method finds more failures, γ={threshold})",
                 fontsize=11)
    ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, output_path)


# ---------------------------------------------------------------------------
# Plot 2 — Sample diversity
# ---------------------------------------------------------------------------

def plot_pairwise_diversity(
    method_data: dict,
    n_init:      int,
    output_path: Path,
):
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, d in method_data.items():
        st = _style(name)
        ax.plot(d["n_samples_div"], d["mean_pairwise_dist"],
                color=st["color"], lw=st["lw"], ls=st["ls"], label=st["label"])
    if n_init > 0:
        ax.axvline(n_init, color="k", lw=0.8, ls=":", alpha=0.5,
                   label=f"End of seed (n={n_init})")
    ax.set_xlabel("Number of samples collected", fontsize=11)
    ax.set_ylabel("Mean pairwise distance (encoded space)", fontsize=11)
    ax.set_title("Sample diversity in encoder space\n"
                 "(higher = broader coverage)", fontsize=11)
    ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, output_path)


# ---------------------------------------------------------------------------
# Plot 3 — Distance to hooks
# ---------------------------------------------------------------------------

def plot_hook_distance(
    method_data: dict,
    n_init:      int,
    output_path: Path,
):
    fig, ax = plt.subplots(figsize=(7, 4))

    for name, d in method_data.items():
        st = _style(name)
        # ax.plot(d["n_samples_hook"], d["avg_hook_dist"],
        #         color=st["color"], lw=st["lw"], ls=st["ls"], label=st["label"])
        ax.plot(d["positive_sample"],
                color=st["color"], lw=st["lw"], ls=st["ls"], label=st["label"])
    if n_init > 0:
        ax.axvline(n_init, color="k", lw=0.8, ls=":", alpha=0.5,
                   label=f"End of seed (n={n_init})")
    ax.set_xlabel("Number of samples collected", fontsize=11)
    ax.set_ylabel("Avg. distance to nearest hook", fontsize=11)
    ax.set_title("Proximity to failure hooks\n"
                 "(lower = converging toward known failure regions)", fontsize=11)
    ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, output_path)


# ---------------------------------------------------------------------------
# Combined panel
# ---------------------------------------------------------------------------

def plot_all(
    retention_data: dict,
    method_data:    dict,
    p_gamma_N:      int,
    n_init:         int,
    output_dir:     Path,
    threshold:      float = 0.3,
):
    # Individual files
    plot_cumulative_avg_ttc(method_data, n_init,
                            output_dir / "01_cumulative_avg_ttc.pdf",
                            threshold=threshold)
    plot_pairwise_diversity(method_data, n_init,
                            output_dir / "02_pairwise_diversity.pdf")
    plot_hook_distance(method_data, n_init,
                       output_dir / "03_hook_distance.pdf")

    # Combined 1×3 panel
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

    # Panel 1: cumulative average TTC
    for name, d in method_data.items():
        st = _style(name)
        axes[0].plot(d["n_samples_ttc"], d["running_avg"],
                     color=st["color"], lw=st["lw"], ls=st["ls"], label=st["label"])
    if n_init > 0:
        axes[0].axvline(n_init, color="k", lw=0.8, ls=":", alpha=0.5)
    axes[0].set_xlabel("Number of samples collected", fontsize=20)
    axes[0].set_ylabel("Cumulative avg. TTC", fontsize=20)
    axes[0].set_title("Cumulative average TTC vs samples\n"
                      "(lower = method finds more failures)", fontsize=20)

    # Panels 2 & 3
    for name, d in method_data.items():
        st  = _style(name)
        kw  = dict(color=st["color"], lw=st["lw"], ls=st["ls"], label=st["label"])
        axes[1].plot(d["n_samples_div"],  d["mean_pairwise_dist"], **kw)
        # axes[2].plot(d["n_samples_hook"], d["avg_hook_dist"],      **kw)
        axes[2].plot(d["positive_sample"],      **kw)

    axes[1].set_xlabel("# samples", fontsize=20)
    axes[1].set_ylabel("Mean pairwise dist. (encoded)", fontsize=20)
    axes[1].set_title("Sample diversity\n(higher = broader coverage)", fontsize=20)

    axes[2].set_xlabel("# samples", fontsize=20)
    axes[2].set_ylabel("Positive sample count", fontsize=20)
    axes[2].set_title("No. of failure scenarios for closed TTC less than 0.3", fontsize=20)

    for ax in axes[1:]:
        if n_init > 0:
            ax.axvline(n_init, color="k", lw=0.8, ls=":", alpha=0.5)

    for ax in axes:
        # ax.legend(fontsize=20, framealpha=0.9)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=10, ncols=5,framealpha=0.9)
    axes[0].legend(
        fontsize=10,
        ncols=5,
        framealpha=0.9,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.5),
    )
    fig.tight_layout()
    _save(fig, output_dir / "00_combined_panel.pdf")
    _save(fig, output_dir / "00_combined_panel.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device  = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────
    print("[INFO] Loading parquet…")
    df = load_and_prepare(
        DEFAULT_PARQUET, args.target_col, args.cv_col,
        remove_unknown=True,
    )
    y_target = df[args.target_col].to_numpy(np.float64)
    y_cv     = df[args.cv_col].to_numpy(np.float64)
    n        = len(df)
    print(f"[INFO] {n:,} scenarios  |  target: {args.target_col}")

    # Failure count at threshold
    p_gamma_N = int(np.sum(y_target <= args.threshold))
    print(f"[INFO] True failures at γ={args.threshold}: "
          f"{p_gamma_N} ({100*p_gamma_N/n:.2f}%)")

    # ── Build X_all ────────────────────────────────────────────────────────
    print("[INFO] Building embedding matrix…")
    X_raw = build_concatenated_embedding(df)
    X_all = StandardScaler().fit_transform(
        np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    )

    # ── Encoder space (for diversity / hook plots) ─────────────────────────
    print("[INFO] Building encoder space…")
    encoder   = _load_encoder(args.encoder_path, device)
    Z_encoded = _encode(encoder, X_all, device)
    print(f"[INFO] Z_encoded shape: {Z_encoded.shape}")

    # ── Hooks ──────────────────────────────────────────────────────────────
    hook_path = Path(args.hook_path)
    if not hook_path.exists():
        raise FileNotFoundError(f"Hook file not found: {hook_path}")
    hook_global_idx = np.load(hook_path)
    print(f"[INFO] {len(hook_global_idx)} hooks loaded")

    # ── Load train_indices for each method ─────────────────────────────────
    results_dir = Path(args.results_dir)
    method_data = {}

    for method in args.methods:
        method_dir = results_dir / method
        if not method_dir.is_dir():
            print(f"[WARN] Directory not found, skipping: {method_dir}")
            continue
        try:
            print(f"[INFO] Loading {method}…")
            data = load_method_outputs(
                output_dir      = str(method_dir),
                y_target        = y_target,
                Z_encoded       = Z_encoded,
                hook_global_idx = hook_global_idx,
                n_init          = args.n_init,
                step            = args.step,
            )

 
            method_data[method] = data
            T = len(data["train_indices"])
            print(f"       {T} total samples  |  "
                  f"final P.S. = {data['positive_sample'][-1]:.4f}")
        except FileNotFoundError as e:
            print(f"[WARN] {method}: {e}")

    if not method_data:
        print("[ERROR] No method data loaded.")
        return

    # ── Build ranking scores and retention-recall curves ───────────────────
    retention_data = {}

    for method, data in method_data.items():
        print(f"[INFO] Building retention-recall for {method}…")
        train_idx = data["train_indices"]

        scores = _build_ranking_scores(
            method          = method,
            train_idx       = train_idx,
            X_all           = X_all,
            y_target        = y_target,
            y_cv            = y_cv,
            device          = device,
            bnn_epochs      = args.bnn_epochs,
            n_bnn_draws     = args.n_bnn_draws,
            n_random_seeds  = args.n_random_seeds,
        )

        # Clip scores to valid scenarios (guard against stale index files)
        valid = train_idx < n
        if not valid.all():
            print(f"  [WARN] Dropping {(~valid).sum()} out-of-bounds indices "
                  f"from ranking for {method}")

        ret, rec = retention_recall_curve(
            ranking_scores = scores,
            y_target       = y_target,
            threshold      = args.threshold,
            p_gamma_N      = p_gamma_N,
            max_retention  = args.max_retention,
        )
        retention_data[method] = (ret, rec)
        # Recall at retention = 1, 2, 5 × p_gamma_N
        for mult in [1, 2, 5]:
            k = mult * p_gamma_N
            if k <= len(rec):
                print(f"       recall @ {mult}×p\u03b3N = {rec[k-1]:.3f}")

    # ── Prediction accuracy on ground-truth failures ──────────────────────
    print(f"\n[INFO] Prediction accuracy on ground-truth failures "
          f"(TTC <= {args.threshold}):")
    print(f"{'Method':<20s}  {'n_failures':>10}  "
          f"{'mean_accuracy':>14}  {'min_accuracy':>13}  "
          f"{'mean_abs_err':>13}  {'mean_rel_err':>13}")
    print("-" * 90)

    for method, data in method_data.items():
        train_idx = data["train_indices"]
        try:
            # Reuse the BNN prediction if already available, otherwise
            # build ranking scores which includes BNN predictions
            bnn_scores = _build_ranking_scores(
                method          = method,
                train_idx       = train_idx,
                X_all           = X_all,
                y_target        = y_target,
                y_cv            = y_cv,
                device          = device,
                bnn_epochs      = args.bnn_epochs,
                n_bnn_draws     = args.n_bnn_draws,
                n_random_seeds  = args.n_random_seeds,
            )
            # Convert ranking score back to BNN mean prediction
            # (ranking score = -bnn_mean for BNN methods, -y_cv for IS, random)
            if method in ("scout", "bnn_cv", "bams_encoded", "bnn_rs"):
                bnn_preds = -bnn_scores   # undo the negation
            else:
                bnn_preds = -bnn_scores   # use as-is for IS / random (y_cv)

            acc = prediction_accuracy_on_failures(
                y_target  = y_target,
                bnn_preds = bnn_preds,
                threshold = args.threshold,
            )
            print(f"  {method:<20s}  {acc['n_failures']:>10d}  "
                  f"{acc['mean_accuracy']:>14.4f}  {acc['min_accuracy']:>13.4f}  "
                  f"{acc['mean_abs_err']:>13.4f}  {acc['mean_rel_err']:>13.4f}")
        except Exception as e:
            print(f"  {method:<20s}  [ERROR: {e}]")
    print()

    # ── Plot ───────────────────────────────────────────────────────────────
    print(f"[INFO] Plotting → {out_dir}")
    plot_all(
        retention_data = retention_data,
        method_data    = method_data,
        p_gamma_N      = p_gamma_N,
        n_init         = args.n_init,
        output_dir     = out_dir,
        threshold      = args.threshold,
    )
    print("\n[DONE]")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="Plot retention-recall and diversity curves for nuplan baselines."
    )
    # p.add_argument("--parquet",         type=str, required=True)
    p.add_argument("--encoder-path",    type=str, required=True,
                   help="encoder_weights.pt from train_encoder.py")
    p.add_argument("--results-dir",     type=str, required=True,
                   help="Root dir containing one sub-dir per method")
    p.add_argument("--methods",         type=str, nargs="+",
                   default=["random", "is", "bnn_cv", "bams_encoded", "scout", "bnn_random", "bnn_is"])
    p.add_argument("--hook-path",       type=str, required=True,
                   help="hook_global_idx.npy from scout/3_combine run")
    p.add_argument("--n-init",          type=int, default=50,
                   help="Initial seed size (reference line on diversity/hook plots)")
    p.add_argument("--threshold",       type=float, default=0.3,
                   help="γ: failure threshold on closed_loop_TTC "
                        "(paper uses 0.43 for 1%% failure rate)")
    p.add_argument("--max-retention",   type=float, default=10.0,
                   help="Cap x-axis of retention-recall at this multiple of p_gamma_N")
    p.add_argument("--step",            type=int, default=1,
                   help="Evaluate diversity/hook metrics every N samples")
    p.add_argument("--bnn-epochs",      type=int, default=1300,
                   help="BNN epochs for retention-recall scoring "
                        "(fewer than AL training is fine — only ranking matters)")
    p.add_argument("--n-bnn-draws",     type=int, default=50,
                   help="MC-dropout draws for BNN mean estimate")
    p.add_argument("--n-random-seeds",  type=int, default=20,
                   help="Number of random shuffles to average for the random baseline")
    p.add_argument("--target-col",      type=str, default="closed_loop_ttc")
    p.add_argument("--cv-col",          type=str, default="open_loop_ttc")
    p.add_argument("--output-dir",      type=str, default="outputs/nuplan/paper_plots")
    p.add_argument("--cpu",             action="store_true")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())