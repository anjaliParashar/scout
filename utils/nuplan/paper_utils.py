#!/usr/bin/env python3
"""
utils/nuplan/paper_utils.py
----------------------------
Helper functions for the three paper evaluation plots:

  1. cumulative_avg_ttc_curve — cumulative running average of closed_loop_TTC
                                vs number of samples collected.
                                Replaces the retention-recall curve.

  2. cumulative_pairwise_dist — cumulative mean pairwise distance in encoded
                               space vs # samples (user-modified version kept)

  3. avg_dist_to_hooks        — kept as-is (user-modified version)

  4. prediction_accuracy_on_failures
                              — for all ground-truth failures (TTC <= threshold),
                                compute mean and min prediction accuracy of
                                each method's BNN surrogate.

All other functions and the user's existing modifications are preserved
exactly as they were.

Conventions
-----------
  train_indices  : (T,) int array — global indices in acquisition order.
  y_target       : (N,) float — closed_loop_TTC for every scenario.
  Z_encoded      : (N, d) float — encoder-space embeddings for every scenario.
  hook_global_idx: (H,) int — global indices of the hook scenarios.
"""

import numpy as np
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------------------
# 1. Cumulative average TTC (replaces retention_recall_curve)
# ---------------------------------------------------------------------------

def cumulative_avg_ttc_curve(
    train_indices: np.ndarray,
    y_target:      np.ndarray,
    n_init:        int = 0,
) -> tuple:
    """
    Running mean of closed_loop_TTC of collected samples vs total samples seen.

    The curve shows how the average TTC of collected scenarios changes as
    the AL method gathers more data.  A method that targets failure regions
    will have a lower running average (it keeps finding low-TTC scenarios).
    A method that covers the space broadly will converge toward the dataset mean.

    Parameters
    ----------
    train_indices : (T,) acquisition order — initial seed first, then AL points
    y_target      : (N,) closed_loop_TTC for all N scenarios
    n_init        : number of initial seed points; curve reported from n_init+1
                    so all methods share the same x-axis origin

    Returns
    -------
    n_samples    : x-axis  (total samples seen, starting at n_init+1)
    running_avg  : cumulative running mean TTC at each x
    """
    train_indices = np.asarray(train_indices, dtype=int)
    vals          = y_target[train_indices]           # (T,)
    T             = len(vals)
    full_avg      = np.cumsum(vals) / np.arange(1, T + 1)   # (T,)

    start       = max(n_init, 0)
    running_avg = full_avg[start:]
    n_samples   = np.arange(start + 1, T + 1)
    return n_samples, running_avg


# Backward-compat alias — old code that imported retention_recall_curve
# will still import something, but callers should use cumulative_avg_ttc_curve.
def retention_recall_curve(
    ranking_scores: np.ndarray,
    y_target:       np.ndarray,
    threshold:      float,
    p_gamma_N:      int   = None,
    max_retention:  float = 10.0,
) -> tuple:
    """
    DEPRECATED — kept for backward compatibility only.

    Sort all N scenarios by ranking_scores descending, compute recall of
    true failures (y_target <= threshold) at each retention level k.

    Returns
    -------
    retention : (N,) x-axis (raw retention count)
    recall    : (N,) cumulative recall fraction
    """
    N        = len(y_target)
    failures = (y_target <= threshold)
    n_fail   = int(failures.sum())
    if n_fail == 0:
        raise ValueError(
            f"No failures found at threshold={threshold}. "
            f"Check --threshold and --target-col."
        )
    order      = np.argsort(ranking_scores)[::-1]
    cum_recall = np.cumsum(failures[order]) / n_fail
    retention  = np.arange(1, N + 1, dtype=float)
    return retention, cum_recall


# ---------------------------------------------------------------------------
# 4. Prediction accuracy on ground-truth failure scenarios
# ---------------------------------------------------------------------------

def prediction_accuracy_on_failures(
    y_target:     np.ndarray,    # (N,) ground-truth closed_loop_TTC
    bnn_preds:    np.ndarray,    # (N,) BNN posterior mean predictions
    threshold:    float = 0.3,
) -> dict:
    """
    Evaluate BNN prediction accuracy specifically on ground-truth failure
    scenarios (y_target <= threshold).

    Accuracy is defined as:
        accuracy_i = 1 - |pred_i - true_i| / (true_i + eps)
                   = 1 - absolute relative error

    Clamped to [0, 1] so a perfect prediction gives 1.0 and a very wrong
    prediction gives 0.0.

    Parameters
    ----------
    y_target  : (N,) true closed_loop_TTC for all scenarios
    bnn_preds : (N,) predicted TTC from the method's BNN
    threshold : failure threshold (y_target <= threshold = failure)

    Returns
    -------
    dict with keys:
        n_failures    : number of ground-truth failure scenarios
        mean_accuracy : mean prediction accuracy on failures
        min_accuracy  : worst-case prediction accuracy on failures
        mean_abs_err  : mean absolute error on failures
        mean_rel_err  : mean relative error on failures
        failure_idx   : global indices of failure scenarios
    """
    y_target  = np.asarray(y_target,  dtype=np.float64)
    bnn_preds = np.asarray(bnn_preds, dtype=np.float64)

    failure_mask = y_target <= threshold
    n_fail       = int(failure_mask.sum())

    if n_fail == 0:
        return dict(
            n_failures    = 0,
            mean_accuracy = np.nan,
            min_accuracy  = np.nan,
            mean_abs_err  = np.nan,
            mean_rel_err  = np.nan,
            failure_idx   = np.array([], int),
        )

    y_fail    = y_target[failure_mask]
    pred_fail = bnn_preds[failure_mask]
    eps       = 1e-6

    abs_err   = np.abs(pred_fail - y_fail)
    rel_err   = abs_err / (np.abs(y_fail) + eps)
    accuracy  = np.clip(1.0 - rel_err, 0.0, 1.0)

    return dict(
        n_failures    = n_fail,
        mean_accuracy = float(accuracy.mean()),
        min_accuracy  = float(accuracy.min()),
        mean_abs_err  = float(abs_err.mean()),
        mean_rel_err  = float(rel_err.mean()),
        failure_idx   = np.where(failure_mask)[0],
    )


# ---------------------------------------------------------------------------
# 2. Cumulative pairwise distance (user-modified version — kept exactly as-is)
# ---------------------------------------------------------------------------

def cumulative_pairwise_dist(
    train_indices: np.ndarray,
    y_target:      np.ndarray,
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

        mask = y_train <= 0.3
        Z_k = Z_k[mask]

        # Full pairwise — if very large subsample for speed
        if k > 500:
            rng = np.random.default_rng(0)
            sub = rng.choice(k, 500, replace=False)
            Z_k = Z_k[sub]
        if len(Z_k) != 0:
            D = cdist(Z_k, Z_k, metric="euclidean")
        else:
            D = 0

        # upper triangle only (exclude diagonal)
        triu = D[np.triu_indices_from(D, k=1)]
        n_samples.append(k)
        mean_dist.append(float(np.sum(triu) / len(Z_k)) if len(triu) > 0 else 0.0)

    return np.array(n_samples), np.array(mean_dist)


# ---------------------------------------------------------------------------
# 3. Average distance to hooks (user-modified version — kept exactly as-is)
# ---------------------------------------------------------------------------

def avg_dist_to_hooks(y_target, train_idx):
    """
    Average distance from each collected sample to its nearest hook,
    evaluated at every `step` samples.

    Lower = the method is finding scenarios close to the known failure hooks.
    """
    K = len(y_target[train_idx])
    Y = y_target[train_idx]

    y_sum = [np.sum(len(Y[0:k][Y[0:k] < 0.3])) / K for k in range(K)]
    return y_sum


# ---------------------------------------------------------------------------
# Running average TTC (original function — kept for backward compat)
# ---------------------------------------------------------------------------

def running_avg_ttc(
    train_indices: np.ndarray,
    y_target:      np.ndarray,
    n_init:        int = 0,
) -> tuple:
    """
    Running mean of closed_loop_TTC across collected samples.
    Identical to cumulative_avg_ttc_curve — kept for backward compat.
    """
    return cumulative_avg_ttc_curve(train_indices, y_target, n_init)


# ---------------------------------------------------------------------------
# Convenience: load a method's outputs from its output directory
# (user-modified version — kept exactly as-is, only running_avg key updated)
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
        positive_sample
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

    # cumulative_avg_ttc_curve replaces running_avg_ttc — same return signature
    ns_ttc, ra = cumulative_avg_ttc_curve(train_idx, y_target, n_init)
    ns_div, md = cumulative_pairwise_dist(train_idx, y_target, Z_encoded,
                                          step, n_init)
    y_sum      = avg_dist_to_hooks(y_target, train_idx)

    return dict(
        train_indices      = train_idx,
        n_samples_ttc      = ns_ttc,
        running_avg        = ra,
        n_samples_div      = ns_div,
        mean_pairwise_dist = md,
        positive_sample    = y_sum,
    )