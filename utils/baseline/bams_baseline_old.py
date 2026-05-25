#!/usr/bin/env python3
"""
bams_baseline_revised.py

Clean BAMS-style baselines for already-encoded scenarios.

Assumptions
-----------
- pool_Z is your trained encoder output, shape (N, 12), or any latent scenario array.
- `gp_high` models the high-fidelity target score over pool_Z.
- In multi-fidelity mode, `gp_low` models the low-fidelity/proxy target score over the same pool_Z.
- Costs are normalized so high-fidelity cost is usually 1.0 and low-fidelity cost < 1.0.

Design
------
1. `single_fidelity_acquisition`: BAS / single-fidelity BAMS.
2. `multi_fidelity_acquisition`: BAMS-style budgeted acquisition over high and low fidelity.

Important correction relative to the reference script:
- Low fidelity is NOT assigned the same information gain as high fidelity.
- Each fidelity has its own GP posterior, threshold, beta uncertainty, and ΔJ score.
- Global selection compares score_per_cost across queued candidates.

The code intentionally skips scenario encoding; pass latent 12-D features directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.special import ndtr, owens_t
from sklearn.cluster import KMeans


# -----------------------------------------------------------------------------
# Numerics for beta/J score
# -----------------------------------------------------------------------------

def _phi2(a: np.ndarray, b: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Vectorized bivariate normal CDF Φ₂(a, b; rho) using Owen's T."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    rho = np.clip(np.asarray(rho, dtype=np.float64), -1.0 + 1e-9, 1.0 - 1e-9)
    denom = np.sqrt(np.maximum(1.0 - rho**2, 1e-12))
    val = (
        ndtr(a) * ndtr(b)
        + 2.0 * owens_t(a, (b - rho * a) / denom)
        + 2.0 * owens_t(b, (a - rho * b) / denom)
    )
    return np.clip(val, 0.0, 1.0)


def _dphi2_drho_symmetric(s: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """
    d/d rho Φ₂(s, -s; rho) = bivariate normal pdf at (s, -s).

    This is used only as a fast first-order ranking approximation.
    Exact beta is recomputed after committing a point.
    """
    s = np.asarray(s, dtype=np.float64)
    rho = np.clip(np.asarray(rho, dtype=np.float64), -1.0 + 1e-9, 1.0 - 1e-9)
    denom = np.maximum(1.0 - rho**2, 1e-12)
    return (1.0 / (2.0 * np.pi * np.sqrt(denom))) * np.exp(-(s**2) / (1.0 - rho))


def _as_numpy_1d(x) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


# -----------------------------------------------------------------------------
# GP posterior cache
# -----------------------------------------------------------------------------

def _posterior_from_gp(gp, X_t: torch.Tensor):
    """
    Get posterior mean/covariance in a way that works for most GPyTorch/BoTorch GPs.
    Falls back to manual kernel computation when posterior covariance is unavailable.
    """
    with torch.no_grad():
        # BoTorch models expose posterior(); ExactGP usually does not.
        if hasattr(gp, "posterior"):
            posterior = gp.posterior(X_t)
            mean = posterior.mean.squeeze(-1)
            cov = posterior.mvn.covariance_matrix
            return mean, cov

        gp.eval()
        if hasattr(gp, "likelihood"):
            gp.likelihood.eval()
        mvn = gp(X_t)
        mean = mvn.mean
        cov = mvn.covariance_matrix
        return mean, cov


def _build_gp_cache(gp, pool_Z: np.ndarray, jitter: float = 1e-8) -> Dict[str, np.ndarray]:
    """
    Cache posterior mean, marginal variance, and posterior covariance on pool_Z.

    This version uses gp.posterior(pool_Z) when available. That avoids reimplementing
    posterior algebra and works better with BoTorch models whose train targets may be
    normalized internally.
    """
    pool_Z = np.asarray(pool_Z, dtype=np.float64)
    device = next(gp.parameters()).device
    dtype = next(gp.parameters()).dtype
    X_t = torch.as_tensor(pool_Z, dtype=dtype, device=device)

    mean_t, cov_t = _posterior_from_gp(gp, X_t)
    mean = _as_numpy_1d(mean_t)
    C = cov_t.detach().cpu().double().numpy()
    C = 0.5 * (C + C.T)  # numerical symmetrization
    var = np.maximum(np.diag(C), jitter)
    C[np.diag_indices_from(C)] = var

    return {"post_mean": mean, "post_var": var, "C": C}


# -----------------------------------------------------------------------------
# Incremental BAS/BAMS state for one fidelity
# -----------------------------------------------------------------------------

class _FidelityState:
    """State for scoring a sequential batch under one GP/fidelity."""

    def __init__(self, cache: Dict[str, np.ndarray], threshold: float):
        self.C = cache["C"]
        self.var = np.maximum(cache["post_var"], 1e-12)
        self.std = np.sqrt(self.var)
        self.s_hat = (float(threshold) - cache["post_mean"]) / self.std
        self.N = len(self.s_hat)

        # No selected observations yet. In the BAS derivation, beta starts as p(1-p).
        self.rho_now = np.full(self.N, -1.0 + 1e-9, dtype=np.float64)
        p = ndtr(self.s_hat)
        self.beta_now = p * (1.0 - p)

        self.sel_idx: List[int] = []
        self.L_sel: Optional[np.ndarray] = None
        self.C_pool_sel: Optional[np.ndarray] = None

    def score_candidate(self, k: int) -> Tuple[float, np.ndarray]:
        """
        Score adding pool index k.

        Returns
        -------
        delta_J : positive scalar, mean beta reduction approximation.
        rho_new : updated rho vector if k is committed.
        """
        m = len(self.sel_idx)

        if m == 0:
            cov_res_col = self.C[:, k].copy()
            schur_k = float(self.C[k, k])
        else:
            assert self.L_sel is not None and self.C_pool_sel is not None
            c_k_sel = self.C_pool_sel[k, :]
            v = np.linalg.solve(self.L_sel, c_k_sel)
            w = np.linalg.solve(self.L_sel.T, v)
            cov_res_col = self.C[:, k] - self.C_pool_sel @ w
            schur_k = float(self.C[k, k] - np.dot(v, v))

        schur_k = max(schur_k, 1e-10)

        # Conditioning on a new noiseless observation reduces normalized variance.
        delta_t = -(cov_res_col**2) / (self.var * schur_k)
        rho_new = np.clip(self.rho_now + delta_t, -1.0 + 1e-9, 1.0 - 1e-9)

        d_beta_d_rho = _dphi2_drho_symmetric(self.s_hat, self.rho_now)
        delta_beta = d_beta_d_rho * (rho_new - self.rho_now)
        delta_J = -float(np.mean(delta_beta))
        return max(delta_J, 0.0), rho_new

    def commit(self, k: int, rho_new: np.ndarray) -> None:
        """Commit k to this fidelity's selected set and update exact beta."""
        m = len(self.sel_idx)

        if m == 0:
            schur_k = max(float(self.C[k, k]), 1e-10)
            self.L_sel = np.array([[np.sqrt(schur_k)]], dtype=np.float64)
            self.C_pool_sel = self.C[:, [k]].copy()
        else:
            assert self.L_sel is not None and self.C_pool_sel is not None
            c_k_sel = self.C_pool_sel[k, :]
            v = np.linalg.solve(self.L_sel, c_k_sel)
            schur_k = max(float(self.C[k, k] - np.dot(v, v)), 1e-10)

            L_new = np.zeros((m + 1, m + 1), dtype=np.float64)
            L_new[:m, :m] = self.L_sel
            L_new[m, :m] = v
            L_new[m, m] = np.sqrt(schur_k)
            self.L_sel = L_new
            self.C_pool_sel = np.concatenate([self.C_pool_sel, self.C[:, [k]]], axis=1)

        self.sel_idx.append(k)
        self.rho_now = np.clip(rho_new, -1.0 + 1e-9, 1.0 - 1e-9)
        self.beta_now = _phi2(self.s_hat, -self.s_hat, self.rho_now)


@dataclass(frozen=True)
class _QueuedCandidate:
    idx: int
    fidelity: str
    raw_gain: float
    score_per_cost: float
    cost: float
    cluster: int


# -----------------------------------------------------------------------------
# Shared helpers
# -----------------------------------------------------------------------------

def _cluster_pool(pool_Z: np.ndarray, n_clusters: int, random_state: int) -> Dict[int, np.ndarray]:
    N = len(pool_Z)
    if N == 0:
        raise ValueError("pool_Z is empty.")
    n_eff = min(int(n_clusters), N)
    labels = KMeans(n_clusters=n_eff, random_state=random_state, n_init="auto").fit_predict(pool_Z)
    return {s: np.where(labels == s)[0] for s in range(n_eff)}


def _budget_for_cluster(total_budget: float, cluster_size: int, N: int, eta: float) -> float:
    # At least one high-fidelity unit budget for non-empty clusters when possible.
    return max(1.0, float(eta) * float(total_budget) * float(cluster_size) / float(N))


def _global_greedy_from_queues(
    queues: Dict[int, List[_QueuedCandidate]],
    total_budget: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Merge per-cluster queues with a global budget.

    Returns selected_idx, selected_fidelity_label, selected_cost.
    """
    ptr = {s: 0 for s in queues}
    selected_idx: List[int] = []
    selected_fid: List[str] = []
    selected_cost: List[float] = []
    spent = 0.0

    while spent < total_budget - 1e-12:
        front: List[_QueuedCandidate] = []
        for s, q in queues.items():
            p = ptr[s]
            while p < len(q) and spent + q[p].cost > total_budget + 1e-12:
                p += 1
            ptr[s] = p
            if p < len(q):
                front.append(q[p])

        if not front:
            break

        best = max(front, key=lambda c: c.score_per_cost)
        selected_idx.append(best.idx)
        selected_fid.append(best.fidelity)
        selected_cost.append(best.cost)
        spent += best.cost
        ptr[best.cluster] += 1

    return (
        np.asarray(selected_idx, dtype=int),
        np.asarray(selected_fid, dtype=object),
        np.asarray(selected_cost, dtype=np.float64),
    )


# -----------------------------------------------------------------------------
# Public API 1: single fidelity acquisition
# -----------------------------------------------------------------------------

def bas_acquisition(
    pool_Z: np.ndarray,
    gp_high,
    batch_size: int,
    threshold: float,
    n_clusters: int = 6,
    eta: float = 1.5,
    random_state: int = 0,
    exclude_idx: Optional[Iterable[int]] = None,
) -> np.ndarray:
    """
    Single-fidelity BAS acquisition.

    Parameters
    ----------
    pool_Z:
        Encoded scenarios, shape (N, d). For your setup d=12.
    gp_high:
        GP over the high-fidelity target/failure score.
    batch_size:
        Number of high-fidelity points to acquire.
    threshold:
        Failure/adverse-event threshold in the GP target space.
    exclude_idx:
        Optional pool indices that should not be reacquired.

    Returns
    -------
    selected_idx:
        Integer pool indices to evaluate at high fidelity.
    """
    pool_Z = np.asarray(pool_Z, dtype=np.float64)
    N = len(pool_Z)
    excluded = set([] if exclude_idx is None else list(exclude_idx))

    cache = _build_gp_cache(gp_high, pool_Z)
    clusters = _cluster_pool(pool_Z, n_clusters=n_clusters, random_state=random_state)

    queues: Dict[int, List[_QueuedCandidate]] = {}
    for s, cluster_idx in clusters.items():
        state = _FidelityState(cache, threshold=threshold)
        cluster_budget = min(
            _budget_for_cluster(batch_size, len(cluster_idx), N, eta),
            float(batch_size),
        )
        used = set(excluded)
        q: List[_QueuedCandidate] = []
        spent_s = 0.0

        while spent_s < cluster_budget - 1e-12:
            candidates = [int(i) for i in cluster_idx if int(i) not in used]
            if not candidates:
                break

            best_idx = None
            best_gain = -np.inf
            best_rho = None
            for k in candidates:
                gain, rho_new = state.score_candidate(k)
                if gain > best_gain:
                    best_idx = k
                    best_gain = gain
                    best_rho = rho_new

            if best_idx is None or best_rho is None:
                break

            q.append(
                _QueuedCandidate(
                    idx=best_idx,
                    fidelity="high",
                    raw_gain=float(best_gain),
                    score_per_cost=float(best_gain),
                    cost=1.0,
                    cluster=s,
                )
            )
            used.add(best_idx)
            state.commit(best_idx, best_rho)
            spent_s += 1.0

        queues[s] = q

    selected_idx, _, _ = _global_greedy_from_queues(queues, total_budget=float(batch_size))
    return selected_idx


# -----------------------------------------------------------------------------
# Public API 2: multi fidelity acquisition
# -----------------------------------------------------------------------------

def bams_acquisition(
    pool_Z: np.ndarray,
    gp_high,
    gp_low,
    total_budget: float,
    high_threshold: float,
    low_threshold: Optional[float] = None,
    high_cost: float = 1.0,
    low_cost: float = 0.2,
    n_clusters: int = 6,
    eta: float = 1.5,
    random_state: int = 0,
    low_fidelity_available_idx: Optional[Sequence[int]] = None,
    exclude_high_idx: Optional[Iterable[int]] = None,
    exclude_low_idx: Optional[Iterable[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Multi-fidelity BAMS-style acquisition.

    The high- and low-fidelity candidates are scored using their own GP posterior
    beta reductions. The global greedy merge selects by gain/cost.

    Parameters
    ----------
    pool_Z:
        Encoded scenarios, shape (N, d). For your setup d=12.
    gp_high:
        GP over high-fidelity outcomes.
    gp_low:
        GP over cheap/proxy outcomes.
    total_budget:
        Budget in high-fidelity-cost units. Example: 10.0 means either 10 high
        evaluations, 50 low evaluations at low_cost=0.2, or a mix.
    high_threshold:
        Failure threshold for high-fidelity target.
    low_threshold:
        Failure threshold for low-fidelity target. Defaults to high_threshold.
    high_cost, low_cost:
        Positive costs. Usually high_cost=1.0 and low_cost<1.0.
    low_fidelity_available_idx:
        Optional subset of pool indices where low-fidelity eval is allowed.
    exclude_high_idx / exclude_low_idx:
        Optional already-acquired indices per fidelity.

    Returns
    -------
    selected_idx:
        Pool indices selected.
    selected_fidelity:
        Array with entries "high" or "low".
    selected_cost:
        Cost of each selected query.
    """
    if high_cost <= 0 or low_cost <= 0:
        raise ValueError("high_cost and low_cost must be positive.")
    if low_cost >= high_cost:
        # Not invalid mathematically, but almost never what you want for multifidelity.
        print("[WARN] low_cost >= high_cost; low fidelity is not cheaper.", flush=True)

    pool_Z = np.asarray(pool_Z, dtype=np.float64)
    N = len(pool_Z)
    low_threshold = high_threshold if low_threshold is None else low_threshold

    lf_allowed = (
        set(range(N))
        if low_fidelity_available_idx is None
        else set(int(i) for i in low_fidelity_available_idx)
    )
    excluded_high = set([] if exclude_high_idx is None else list(exclude_high_idx))
    excluded_low = set([] if exclude_low_idx is None else list(exclude_low_idx))

    high_cache = _build_gp_cache(gp_high, pool_Z)
    low_cache = _build_gp_cache(gp_low, pool_Z)
    clusters = _cluster_pool(pool_Z, n_clusters=n_clusters, random_state=random_state)

    queues: Dict[int, List[_QueuedCandidate]] = {}

    for s, cluster_idx in clusters.items():
        high_state = _FidelityState(high_cache, threshold=high_threshold)
        low_state = _FidelityState(low_cache, threshold=low_threshold)

        cluster_budget = min(
            _budget_for_cluster(total_budget, len(cluster_idx), N, eta),
            float(total_budget),
        )
        used_high = set(excluded_high)
        used_low = set(excluded_low)
        spent_s = 0.0
        q: List[_QueuedCandidate] = []

        while spent_s < cluster_budget - 1e-12:
            best: Optional[_QueuedCandidate] = None
            best_rho: Optional[np.ndarray] = None

            # Score high-fidelity arm.
            for k in cluster_idx:
                k = int(k)
                if k in used_high:
                    continue
                if spent_s + high_cost > cluster_budget + 1e-12:
                    continue
                gain, rho_new = high_state.score_candidate(k)
                cand = _QueuedCandidate(
                    idx=k,
                    fidelity="high",
                    raw_gain=float(gain),
                    score_per_cost=float(gain / high_cost),
                    cost=float(high_cost),
                    cluster=s,
                )
                if best is None or cand.score_per_cost > best.score_per_cost:
                    best, best_rho = cand, rho_new

            # Score low-fidelity arm using low GP, not high GP.
            for k in cluster_idx:
                k = int(k)
                if k not in lf_allowed or k in used_low:
                    continue
                if spent_s + low_cost > cluster_budget + 1e-12:
                    continue
                gain, rho_new = low_state.score_candidate(k)
                cand = _QueuedCandidate(
                    idx=k,
                    fidelity="low",
                    raw_gain=float(gain),
                    score_per_cost=float(gain / low_cost),
                    cost=float(low_cost),
                    cluster=s,
                )
                if best is None or cand.score_per_cost > best.score_per_cost:
                    best, best_rho = cand, rho_new

            if best is None or best_rho is None:
                break

            q.append(best)
            if best.fidelity == "high":
                used_high.add(best.idx)
                high_state.commit(best.idx, best_rho)
            else:
                used_low.add(best.idx)
                low_state.commit(best.idx, best_rho)
            spent_s += best.cost

        queues[s] = q

    return _global_greedy_from_queues(queues, total_budget=float(total_budget))


# -----------------------------------------------------------------------------
# Minimal usage
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    print(
        "Import this file and call single_fidelity_acquisition(...) or "
        "multi_fidelity_acquisition(...). Pass your encoded pool_Z directly."
    )
