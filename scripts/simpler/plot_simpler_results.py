#!/usr/bin/env python3
"""
scripts/plot_simpler_results.py
---------------------------------
Plot two evaluation figures for the SimplerEnv AL experiment:

  1. Retention-recall curve
     Rank all scenarios in the pool by a method-specific score.
     X = retention k / n_failures.  Y = recall of true failures (y >= threshold).
     Failure definition: y_target >= failure_threshold (default 1.0 = never grasped).

  2. Average pairwise distance of collected scenarios in feature space
     vs number of samples  (higher = more diverse coverage).

Both plots are overlaid for SCOUT and random baselines.

Method-specific ranking scores
-------------------------------
  scout  : −mu_cv(x) from the CV results (high CV mean → likely failure)
  random : uniform random scores averaged over multiple shuffles

HOOK: Add IS or other baselines by adding new method directories and
implementing their ranking scores here.

Example
-------
python scripts/simpler/plot_simpler_results.py \
    --method-dirs scout=./results/scout/final random=./results/random/final \
    --failure-threshold 1.0 \
    --output-dir ./results/plots
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.simpler.al_state import ALState
from utils.simpler.domain import scenarios_to_array


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

_STYLE = {
    "scout":  dict(color="#e41a1c", lw=2.2, ls="-",  label="SCOUT (ours)"),
    "random": dict(color="#999999", lw=1.5, ls="--", label="Random"),
}

def _style(name: str) -> dict:
    return _STYLE.get(name, dict(color="black", lw=1.5, ls="-", label=name))

def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Retention-recall
# ---------------------------------------------------------------------------

def retention_recall(
    scores:    np.ndarray,   # (N,) higher = retained first
    y_target:  np.ndarray,   # (N,) outcome values
    threshold: float,        # failure if y >= threshold
    p_fail_N:  int,          # number of true failures (for x-axis scaling)
    max_ret:   float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sort scenarios by scores descending, compute recall at each retention k.
    X-axis scaled by p_fail_N.
    """
    failures = (y_target >= threshold)
    n_fail   = int(failures.sum())
    if n_fail == 0:
        raise ValueError(f"No failures found at threshold={threshold}")

    order      = np.argsort(scores)[::-1]
    cum_recall = np.cumsum(failures[order]) / n_fail
    N          = len(scores)
    retention  = np.arange(1, N + 1, dtype=float) / p_fail_N
    cutoff     = min(int(max_ret * p_fail_N), N)
    return retention[:cutoff], cum_recall[:cutoff]


def _build_scores_scout(state: ALState) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ranking scores for SCOUT: −mu_cv (high failure probability first).
    Only scenarios in state.train have CV estimates.

    Returns (scores, y_target) arrays aligned with state.train.
    """
    scores   = -np.array([r.mu_hat for r in state.cv_results])
    y_target = state.y_train_mean()
    return scores, y_target


def _build_scores_random(
    state:   ALState,
    n_seeds: int = 20,
    seed:    int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Averaged random scores over n_seeds shuffles.
    """
    N   = len(state.train)
    rng = np.random.default_rng(seed)
    all_scores = np.stack([rng.permutation(N).astype(float) for _ in range(n_seeds)])
    scores   = all_scores.mean(axis=0)
    y_target = state.y_train_mean()
    return scores, y_target


# ---------------------------------------------------------------------------
# Pairwise distance
# ---------------------------------------------------------------------------

def pairwise_distance_curve(
    state:  ALState,
    step:   int = 1,
    max_sub: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mean pairwise L2 distance in feature space vs number of collected samples.

    HOOK: Use the encoder space (12-dim) instead of the raw 42-dim feature
    vector for a more semantically meaningful distance if an encoder is available.
    """
    X = scenarios_to_array(state.train)   # (M, 42)
    T = len(X)
    checkpoints = np.arange(2, T + 1, step)
    if len(checkpoints) == 0 or checkpoints[-1] != T:
        checkpoints = np.append(checkpoints, T)

    n_samples = []
    mean_dist = []
    for k in checkpoints:
        X_k = X[:k]
        if k > max_sub:
            rng = np.random.default_rng(0)
            sub = rng.choice(k, max_sub, replace=False)
            X_k = X_k[sub]
        D     = cdist(X_k, X_k, metric="euclidean")
        triu  = D[np.triu_indices_from(D, k=1)]
        n_samples.append(k)
        mean_dist.append(float(np.mean(triu)) if len(triu) > 0 else 0.0)

    return np.array(n_samples), np.array(mean_dist)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Parse method dirs
    method_states: Dict[str, ALState] = {}
    for entry in args.method_dirs:
        name, path = entry.split("=", 1)
        print(f"[INFO] Loading {name} from {path}…")
        state = ALState.load(Path(path))
        method_states[name] = state
        T = len(state.train)
        print(f"       {T} scenarios evaluated")

    if not method_states:
        print("[ERROR] No method directories loaded.")
        return

    # ── Retention-recall ──────────────────────────────────────────────────
    print("\n[INFO] Computing retention-recall curves…")
    fig_rr, ax_rr = plt.subplots(figsize=(7, 4.5))

    for name, state in method_states.items():
        y_target = state.y_train_mean()
        n_fail   = int(np.sum(y_target >= args.failure_threshold))
        if n_fail == 0:
            print(f"  [WARN] {name}: no failures at threshold={args.failure_threshold}")
            continue

        if name == "scout":
            scores, y_t = _build_scores_scout(state)
        elif name == "random":
            scores, y_t = _build_scores_random(state, seed=args.seed)
        else:
            # HOOK: add other methods here
            print(f"  [WARN] No ranking strategy for '{name}', skipping.")
            continue

        try:
            ret, rec = retention_recall(scores, y_t, args.failure_threshold,
                                        n_fail, args.max_retention)
        except ValueError as e:
            print(f"  [WARN] {name}: {e}")
            continue

        st = _style(name)
        ax_rr.plot(ret, rec, color=st["color"], lw=st["lw"],
                   ls=st["ls"], label=st["label"])
        print(f"  {name}: {n_fail} failures  recall@1x={rec[min(n_fail-1,len(rec)-1)]:.3f}")

    ax_rr.plot([0, 1], [0, 1], color="k", lw=0.8, ls=":", alpha=0.4,
               label="Perfect ranker")
    ax_rr.set_xlabel(f"Retention (× n_failures)", fontsize=11)
    ax_rr.set_ylabel("Recall of failures (y ≥ threshold)", fontsize=11)
    ax_rr.set_title(f"Retention-recall  (failure: y ≥ {args.failure_threshold})",
                    fontsize=11)
    ax_rr.set_xlim(0, None)
    ax_rr.set_ylim(0, 1.02)
    ax_rr.legend(fontsize=9)
    ax_rr.grid(alpha=0.3)
    fig_rr.tight_layout()
    _save(fig_rr, out_dir / "retention_recall.pdf")
    _save(fig_rr, out_dir / "retention_recall.png")

    # ── Pairwise distance ─────────────────────────────────────────────────
    print("\n[INFO] Computing pairwise distance curves…")
    fig_pd, ax_pd = plt.subplots(figsize=(7, 4))

    for name, state in method_states.items():
        ns, md = pairwise_distance_curve(state, step=1)
        st = _style(name)
        ax_pd.plot(ns, md, color=st["color"], lw=st["lw"],
                   ls=st["ls"], label=st["label"])

    ax_pd.set_xlabel("Number of samples collected", fontsize=11)
    ax_pd.set_ylabel("Mean pairwise distance (feature space)", fontsize=11)
    ax_pd.set_title("Sample diversity\n(higher = broader scenario coverage)", fontsize=11)
    ax_pd.legend(fontsize=9)
    ax_pd.grid(alpha=0.3)
    fig_pd.tight_layout()
    _save(fig_pd, out_dir / "pairwise_distance.pdf")
    _save(fig_pd, out_dir / "pairwise_distance.png")

    print(f"\n[DONE]  Plots saved to {out_dir}")


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--method-dirs", nargs="+", required=True,
        help="method_name=path/to/final pairs, e.g. scout=./results/scout/final",
    )
    p.add_argument(
        "--failure-threshold", type=float, default=1.0,
        help="y >= threshold → failure.  Default 1.0 (never grasped).",
    )
    p.add_argument(
        "--max-retention", type=float, default=5.0,
        help="Cap x-axis at this multiple of n_failures.",
    )
    p.add_argument("--seed",       type=int, default=0)
    p.add_argument("--output-dir", type=str, default="./results/plots")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
