#!/usr/bin/env python3
"""
utils/nuplan/paper_utils.py
----------------------------
Helper functions for the three paper evaluation plots:

  1. running_avg_ttc      — running mean of closed_loop_TTC vs # samples
  2. cumulative_pairwise_dist — cumulative mean pairwise distance in encoded
                               space vs # samples
  3. avg_dist_to_hooks    — mean distance from collected samples to the
                               nearest hook, vs # samples

All functions operate on arrays of global indices and pre-loaded arrays,
so they have no filesystem dependencies — the plotting script handles I/O.

Conventions
-----------
  train_indices  : (T,) int array — global indices in acquisition order.
                   Index 0..n_init-1 are the initial random seed; the rest
                   are acquired points in the order they were selected.
  y_target       : (N,) float — closed_loop_TTC for every scenario.
  Z_encoded      : (N, d) float — encoder-space embeddings for every scenario.
  hook_global_idx: (H,) int — global indices of the hook scenarios.
"""

import numpy as np
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------------------
# 1. Running average TTC
# ---------------------------------------------------------------------------

def running_avg_ttc(
    train_indices: np.ndarray,
    y_target:      np.ndarray,
    n_init:        int = 0,
) -> tuple:
    """
    Running mean of closed_loop_TTC across collected samples.

    When n_init > 0, the curve starts at x = n_init + 1 (the first AL point)
    so all methods are x-aligned regardless of differences in seed composition.
    The y-value at each x is the running mean of ALL points seen so far
    (seed + AL), so the curve correctly reflects accumulated information.

    Parameters
    ----------
    train_indices : (T,) acquisition order — initial seed first, then AL points
    y_target      : (N,) closed_loop_TTC for all N scenarios
    n_init        : number of initial random seed points

    Returns
    -------
    n_samples  : x-axis starting at n_init+1 (total samples seen)
    running_avg: running mean TTC of all samples seen up to that point
    """
    train_indices = np.asarray(train_indices, dtype=int)
    vals          = y_target[train_indices]           # (T,)
    T             = len(vals)
    full_avg      = np.cumsum(vals) / np.arange(1, T + 1)  # (T,)

    # Start reporting from end of seed so all methods share the same x origin
    start       = max(n_init, 0)
    running_avg = full_avg[start:]
    n_samples   = np.arange(start + 1, T + 1)
    return n_samples, running_avg


# ---------------------------------------------------------------------------
# 2. Cumulative pairwise distance in encoded space
# ---------------------------------------------------------------------------
def retention_recall_curve(
    ranking_scores: np.ndarray,   # (N,) higher = ranked first / retained first
    y_target:       np.ndarray,   # (N,) ground-truth metric
    threshold:      float,        # γ — failure if y_target <= threshold
    p_gamma_N:      int   = None, # scale x-axis; if None use raw retention count
    max_retention:  float = 10.0, # stop plotting at this multiple of p_gamma_N
) -> tuple:
    """
    Sort all N scenarios by ranking_scores descending (highest = retained first),
    compute recall of true failures at each retention level k.
 
    Parameters
    ----------
    ranking_scores : (N,) scores — higher means the method thinks this scenario
                     is more likely to be a failure.  Convention:
                       BNN / SCOUT  →  −posterior_mean
                       IS           →  −open_loop_TTC
                       Random       →  uniform random
    y_target       : (N,) ground-truth closed_loop_TTC
    threshold      : γ — y_target <= threshold is a failure
    p_gamma_N      : total number of true failures (= sum(y_target <= threshold)).
                     If supplied the x-axis is retention/p_gamma_N; if None the
                     x-axis is the raw retention count k.
    max_retention  : only return the curve up to this multiple of p_gamma_N
                     (avoids plotting the long tail where all methods converge).
 
    Returns
    -------
    retention : x-axis values
    recall    : fraction of all true failures found in the top-k retained
    """
    N        = len(y_target)
    failures = (y_target <= threshold)
    n_fail   = int(failures.sum())
    if n_fail == 0:
        raise ValueError(
            f"No failures found at threshold={threshold}. "
            f"Check --threshold and --target-col."
        )
 
    order       = np.argsort(ranking_scores)[::-1]        # descending
    cum_recall  = np.cumsum(failures[order]) / n_fail      # (N,)
  
    # if p_gamma_N is None:
    retention = np.arange(1, N + 1, dtype=float)
    return retention, cum_recall
    # else:
    #     retention  = np.arange(1, N + 1, dtype=float) / p_gamma_N
    #     cutoff     = int(max_retention * p_gamma_N)
    #     cutoff     = min(cutoff, N)
    #     return retention[:cutoff], cum_recall[:cutoff]
 
def cumulative_pairwise_dist(
    train_indices: np.ndarray,
    y_target:np.ndarray,
    Z_encoded:     np.ndarray,
    step:          int = 1,
    n_init:        int = 0,
) -> tuple:
    """
    Mean pairwise L2 distance among all collected samples so far, evaluated
    at every `step` samples.

    This measures diversity: a method that clusters in one region will have
    low pairwise distance; one that discovers multiple modes will have high.

    Computing the full O(T²) pairwise distance matrix at every step is
    expensive for large T, so we subsample to `step` resolution and cap at
    max_pairs internal pairs for speed.

    Parameters
    ----------
    train_indices : (T,) acquisition order
    Z_encoded     : (N, d) encoded embeddings
    step          : evaluate every `step` samples (default 1 = every sample)

    Returns
    -------
    n_samples : evaluated sample counts
    mean_dist : mean pairwise L2 distance among collected samples so far
    """
    train_indices = np.asarray(train_indices, dtype=int)
    T             = len(train_indices)
    start         = max(n_init, 2)   # need ≥2 points; start after seed
    checkpoints   = np.arange(start, T + 1, step)
    if len(checkpoints) == 0 or checkpoints[-1] != T:
        checkpoints = np.append(checkpoints, T)

    n_samples = []
    mean_dist = []

    for k in checkpoints:
        Z_k = Z_encoded[train_indices[:k]]
        y_train = y_target[train_indices[:k]]

        mask = y_train<=0.3
        Z_k = Z_k[mask]


        # Full pairwise — if very large subsample for speed
        if k > 500:
            rng = np.random.default_rng(0)
            sub = rng.choice(k, 500, replace=False)
            Z_k = Z_k[sub]
        if len(Z_k)!=0:
            D = cdist(Z_k, Z_k, metric="euclidean")
        else:
            D=0

        # upper triangle only (exclude diagonal)    
        triu = D[np.triu_indices_from(D, k=1)]
        n_samples.append(k)
        mean_dist.append(float(np.sum(triu)/len(Z_k)) if len(triu) > 0 else 0.0)

    return np.array(n_samples), np.array(mean_dist)


# ---------------------------------------------------------------------------
# 3. Average distance to hooks
# ---------------------------------------------------------------------------

# def avg_dist_to_hooks(
#     train_indices:  np.ndarray,
#     Z_encoded:      np.ndarray,
#     hook_global_idx: np.ndarray,
#     step:           int = 1,
#     n_init:         int = 0,
# ) -> tuple:
def avg_dist_to_hooks(y_target,train_idx):
    """
    Average distance from each collected sample to its nearest hook,
    evaluated at every `step` samples.

    Lower = the method is finding scenarios close to the known failure hooks.

    Parameters
    ----------
    train_indices   : (T,) acquisition order
    Z_encoded       : (N, d) encoded embeddings
    hook_global_idx : (H,) global indices of hook scenarios
    step            : evaluate every `step` samples

    Returns
    -------
    n_samples   : evaluated sample counts
    avg_dist    : mean over collected samples of min-distance to any hook
    """

    K = len(y_target[train_idx])
    Y = y_target[train_idx]

    y_sum = [np.sum(len(Y[0:k][Y[0:k]<0.3]))/K for k in range(K)]
    return y_sum
    # train_indices   = np.asarray(train_indices,   dtype=int)
    # hook_global_idx = np.asarray(hook_global_idx, dtype=int)
    # T               = len(train_indices)

    # Z_hooks = Z_encoded[hook_global_idx]         # (H, d)

    # start       = max(n_init, 1)
    # checkpoints = np.arange(start, T + 1, step)
    # if len(checkpoints) == 0 or checkpoints[-1] != T:
    #     checkpoints = np.append(checkpoints, T)

    # n_samples = []
    # avg_dist  = []

    # for k in checkpoints:
    #     Z_k  = Z_encoded[train_indices[:k]]      # (k, d)
    #     D = cdist(Z_k, Z_hooks, metric="euclidean")   # shape: (k, H)

    #     # For each hook, find nearest candidate
    #     nearest_candidate_idx = D.argmin(axis=0)      # shape: (H,)
    #     nearest_dist = D.min(axis=0)                  # shape: (H,)

    #     # Keep only hook-candidate matches within threshold
    #     threshold = 12
    #     keep_hook_mask = nearest_dist <= threshold    # shape: (H,)

    #     kept_candidate_idx = nearest_candidate_idx[keep_hook_mask]
    #     kept_hook_idx = np.where(keep_hook_mask)[0]
    #     kept_dist = nearest_dist[keep_hook_mask]

    #     Z_selected = Z_k[kept_candidate_idx]          # shape: (num_kept, d)

    #     # Pairwise inter-candidate distance among remaining candidates
    #     D_inter = cdist(Z_selected, Z_selected, metric="euclidean")
    #     triu = D_inter[np.triu_indices_from(D_inter, k=1)]
    #     n_samples.append(k)
    #     # avg_dist.append(float(np.mean(min_d)))
    #     avg_dist.append(float(np.mean(triu)))

    # return np.array(n_samples), np.array(avg_dist)


# ---------------------------------------------------------------------------
# Convenience: load a method's outputs from its output directory
# ---------------------------------------------------------------------------

def load_method_outputs(
    output_dir: str,
    y_target:   np.ndarray,
    Z_encoded:  np.ndarray,
    hook_global_idx: np.ndarray,
    n_init:     int  = 0,
    step:       int  = 1,
) -> dict:
    """
    Load train_indices.npy from `output_dir` and compute all three curves.

    Handles the common case where train_indices were saved from a run on an
    unfiltered dataset (more rows) while y_target / Z_encoded come from a
    filtered load_and_prepare call (fewer rows).  Any out-of-bounds indices
    are dropped with a warning rather than crashing.

    Returns a dict with keys:
        train_indices, n_samples_ttc, running_avg,
        n_samples_div, mean_pairwise_dist,
        n_samples_hook, avg_hook_dist
    """
    import os
    idx_path = os.path.join(output_dir, "train_indices.npy")
    if not os.path.exists(idx_path):
        raise FileNotFoundError(f"train_indices.npy not found in {output_dir}")

    train_idx = np.load(idx_path)
    N         = len(y_target)

    # Drop indices that are out of bounds for the current filtered dataset
    valid_mask = train_idx < N
    n_dropped  = int((~valid_mask).sum())
    if n_dropped > 0:
        print(f"  [WARN] {output_dir}: dropping {n_dropped}/{len(train_idx)} "
              f"out-of-bounds indices (max valid={N-1}, "
              f"max found={int(train_idx.max())}).  "
              f"This happens when train_indices were saved from an unfiltered "
              f"dataset run.  Results are based on the {valid_mask.sum()} "
              f"remaining in-bounds indices.")
        train_idx = train_idx[valid_mask]

    if len(train_idx) == 0:
        raise ValueError(f"No valid indices remain in {output_dir} after filtering.")

    ns_ttc,  ra = running_avg_ttc(train_idx, y_target, n_init)
    ns_div,  md = cumulative_pairwise_dist(train_idx, y_target, Z_encoded, step, n_init)
    # ns_hook, ad = avg_dist_to_hooks(train_idx, Z_encoded, hook_global_idx, step, n_init)
    y_sum = avg_dist_to_hooks(y_target,train_idx)

    return dict(
        train_indices      = train_idx,
        n_samples_ttc      = ns_ttc,
        running_avg        = ra,
        n_samples_div      = ns_div,
        mean_pairwise_dist = md,
        positive_sample = y_sum
        # n_samples_hook     = ns_hook,
        # avg_hook_dist      = ad,
    )