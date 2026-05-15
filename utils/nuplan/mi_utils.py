#!/usr/bin/env python3
"""
utils/mi_utils.py
-----------------
Novelty-oriented support-state mutual information estimator.

Implements  I(Z ; R_x | D_t, x)  in high-dimensional embedding space.

  Z     = latent support state: K existing KMeans clusters + 1 "new" state.
  R_x   = binary: does adding x reveal a new/informative cluster state?
  D_t   = current training support, represented by KMeans cluster balls.

All functions are pure numpy — no torch dependency.
"""

import numpy as np
from sklearn.cluster import KMeans


# ---------------------------------------------------------------------------
# Probability utilities
# ---------------------------------------------------------------------------

def _normalize(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, 0.0, None)
    s = p.sum()
    return p / s if s >= eps else np.ones_like(p) / len(p)


def _kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(_normalize(p, eps), eps, 1.0)
    q = np.clip(_normalize(q, eps), eps, 1.0)
    return float(np.sum(p * np.log(p / q)))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


# ---------------------------------------------------------------------------
# Cluster support descriptors
# ---------------------------------------------------------------------------

def build_cluster_info(
    X_support: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    radius_quantile: float = 0.90,
) -> list:
    """
    Build per-cluster descriptor dicts with keys:
        cluster, center, size, radius, scale.

    Distance from x to cluster k = max(0, ‖x − c_k‖ − radius_k).
    """
    info = []
    for k in range(len(centers)):
        pts = X_support[labels == k]
        if len(pts) == 0:
            radius, scale = 1e-6, 1e-6
        else:
            dists = np.linalg.norm(pts - centers[k], axis=1)
            radius = max(float(np.quantile(dists, radius_quantile)), 1e-6)
            scale  = max(float(np.std(dists) + 1e-6),               1e-6)
        info.append(
            dict(cluster=k, center=centers[k], size=len(pts),
                 radius=radius, scale=scale)
        )
    return info


def _dist_to_ball(x: np.ndarray, c: dict) -> float:
    return max(0.0, float(np.linalg.norm(x - c["center"])) - c["radius"])


def _dmin(x: np.ndarray, cluster_info: list) -> float:
    return min(_dist_to_ball(x, c) for c in cluster_info)


# ---------------------------------------------------------------------------
# Likelihood functions  P(R_x = 1 | Z = z)
# ---------------------------------------------------------------------------

def _q_existing(x, c, eps_exist=0.04, tau_scale=1.3) -> float:
    """Near cluster → small; far away → approaches eps_exist."""
    d   = _dist_to_ball(x, c)
    tau = tau_scale * max(c["scale"], 1e-6)
    return float(eps_exist * (1.0 - np.exp(-0.5 * (d / max(tau, 1e-6)) ** 2)))


def _q_new(x, cluster_info, novelty_radius=0.75, gamma=0.25) -> float:
    """Increases as x moves away from all cluster supports."""
    return float(_sigmoid((np.array(_dmin(x, cluster_info)) - novelty_radius) / gamma))


def _likelihood_R1(x, cluster_info, eps_exist, tau_scale, novelty_radius, gamma):
    q = [_q_existing(x, c, eps_exist, tau_scale) for c in cluster_info]
    q.append(_q_new(x, cluster_info, novelty_radius, gamma))
    return np.asarray(q, dtype=np.float64)


def _posterior(x, r, pZ, cluster_info, eps_exist, tau_scale, novelty_radius, gamma):
    q1 = _likelihood_R1(x, cluster_info, eps_exist, tau_scale, novelty_radius, gamma)
    lk = q1 if r == 1 else (1.0 - q1)
    return _normalize(lk * pZ)


# ---------------------------------------------------------------------------
# MI for a single point
# ---------------------------------------------------------------------------

def _mi_single(x, pZ, cluster_info, eps_exist, tau_scale, novelty_radius, gamma) -> dict:
    q1   = _likelihood_R1(x, cluster_info, eps_exist, tau_scale, novelty_radius, gamma)
    p_r1 = float(np.sum(pZ * q1))
    p_r0 = 1.0 - p_r1
    post1 = _posterior(x, 1, pZ, cluster_info, eps_exist, tau_scale, novelty_radius, gamma)
    post0 = _posterior(x, 0, pZ, cluster_info, eps_exist, tau_scale, novelty_radius, gamma)
    mi = p_r1 * _kl(post1, pZ) + p_r0 * _kl(post0, pZ)
    return dict(mi=float(mi), p_r1=float(p_r1),
                post_r1=post1, post_r0=post0)


# ---------------------------------------------------------------------------
# Batch MI computation
# ---------------------------------------------------------------------------

def compute_mi_batch(
    X_query: np.ndarray,
    pZ: np.ndarray,
    cluster_info: list,
    eps_exist: float = 0.04,
    tau_scale: float = 1.3,
    novelty_radius: float = 0.75,
    gamma: float = 0.25,
) -> tuple:
    """
    Compute MI for every row in X_query.

    Returns
    -------
    mi_vals   : (N,)
    p_r1_vals : (N,)
    dmin_vals : (N,)
    """
    N = len(X_query)
    mi_vals   = np.zeros(N)
    p_r1_vals = np.zeros(N)
    dmin_vals = np.zeros(N)
    for i, x in enumerate(X_query):
        out = _mi_single(x, pZ, cluster_info, eps_exist, tau_scale, novelty_radius, gamma)
        mi_vals[i]   = out["mi"]
        p_r1_vals[i] = out["p_r1"]
        dmin_vals[i] = _dmin(x, cluster_info)
    return mi_vals, p_r1_vals, dmin_vals


def fit_support_and_compute_mi(
    X_support: np.ndarray,
    X_query: np.ndarray,
    n_clusters: int,
    radius_quantile: float,
    pi_new: float,
    eps_exist: float,
    tau_scale: float,
    novelty_radius: float,
    gamma: float,
    random_state: int,
) -> tuple:
    """
    Fit KMeans on X_support, build cluster_info + prior, then compute MI
    for every point in X_query.

    Returns
    -------
    mi_vals, p_r1_vals, dmin_vals  (all shape (len(X_query),))
    Also returns cluster_info, pZ, kmeans so callers can reuse them.
    """
    n_eff  = min(n_clusters, len(X_support))
    km     = KMeans(n_clusters=n_eff, random_state=random_state, n_init="auto")
    labels = km.fit_predict(X_support)
    cluster_info = build_cluster_info(
        X_support, labels, km.cluster_centers_, radius_quantile
    )
    sizes = np.array([max(1, c["size"]) for c in cluster_info], dtype=float)
    pZ    = _normalize(
        np.concatenate([(1.0 - pi_new) * sizes / sizes.sum(), [pi_new]])
    )
    mi, p_r1, dmin = compute_mi_batch(
        X_query, pZ, cluster_info, eps_exist, tau_scale, novelty_radius, gamma
    )
    return mi, p_r1, dmin, cluster_info, pZ, km
