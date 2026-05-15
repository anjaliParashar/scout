#!/usr/bin/env python3
"""
utils.simpler/scout_simpler.py
--------------------------------
SCOUT (MI + mu_CV) acquisition for the SimplerEnv experiment.
All acquisition cost is BNN forward passes — no subprocess rollouts.

Two BNN surrogates
------------------
  Target BNN : trained on (X_train,       y_target_mean)   M  scenarios
  Proxy  BNN : trained on (X_proxy_train,  y_proxy_mean)  5M  scenarios
               = M paired scenarios + 4M proxy-only scenarios

mu_CV at shortlist scenario x
-------------------------------
  f          (n=4) : 4 target BNN posterior draws at x
  g_paired   (n=4) : 4 proxy  BNN posterior draws at x
  g_unpaired (k=10): proxy BNN draws at 10 perturbed copies of x
                     (one draw each; only object_x/y and cam_dx/dy perturbed)

Pipeline per AL round
---------------------
  1. Train target BNN on (X_train, y_target_mean).
  2. Train proxy  BNN on (X_proxy_train, y_proxy_mean).
  3. Compute MI(x) for every pool scenario → keep top shortlist.
  4. For each shortlist scenario x:
       a. f         = 4 target BNN draws at x
       b. g_paired  = 4 proxy  BNN draws at x
       c. g_unpaired = proxy BNN draws at 10 perturbed x's (one each)
       d. cv_estimate(f, g_paired, g_unpaired) → mu_hat(x)
  5. Select batch_size=2 scenarios with highest mu_hat.
"""

from __future__ import annotations

import os
import sys
from typing import List

import numpy as np

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils.simpler.al_state import ALState
from utils.simpler.domain import Scenario, scenarios_to_array
from utils.simpler.mi_utils_simpler import fit_support_and_compute_mi, MI_DEFAULTS
from utils.simpler.cv_utils_simpler import (
    cv_estimate, CVResult,
    sample_perturbed_scenarios,
    N_PERTURB_SCENARIOS,
)
from utils.nuplan.bnn_utils import HeteroBNNEmbedding, train_bnn, batched_posterior_draws

FEATURE_DIM:    int = 19
N_TARGET_DRAWS: int = 4    # target BNN draws for f
N_PROXY_DRAWS:  int = 4    # proxy  BNN draws for g_paired
# g_unpaired: N_PERTURB_SCENARIOS=10 perturbed x's, 1 draw each → k=10


# ---------------------------------------------------------------------------
# BNN training
# ---------------------------------------------------------------------------

def _train_bnn(
    X_np:         np.ndarray,
    y_np:         np.ndarray,
    epochs:       int   = 800,
    lr:           float = 1e-3,
    weight_decay: float = 1e-6,
    p_drop:       float = 0.10,
    device:       str   = "cpu",
    label:        str   = "",
) -> HeteroBNNEmbedding:
    print(f"  [SCOUT] Training {label} BNN  "
          f"(n={len(X_np)}, epochs={epochs})…", flush=True)
    model = HeteroBNNEmbedding(input_dim=FEATURE_DIM, p_drop=p_drop).to(device)
    train_bnn(model, X_np, y_np,
              epochs=epochs, lr=lr, weight_decay=weight_decay, device=device)
    return model


# ---------------------------------------------------------------------------
# BNN posterior draws (vectorised over scenarios)
# ---------------------------------------------------------------------------

def _draws_at_scenarios(
    model:      HeteroBNNEmbedding,
    scenarios:  List[Scenario],
    n_draws:    int,
    device:     str = "cpu",
) -> np.ndarray:
    """
    Draw n_draws MC-dropout samples at each scenario in `scenarios`.
    Returns (n_draws, len(scenarios)) float32 array.
    """
    X = scenarios_to_array(scenarios).astype(np.float32)   # (S, 42)
    return batched_posterior_draws(model, X, n_draws=n_draws, device=device)


# ---------------------------------------------------------------------------
# mu_CV for the entire shortlist — vectorised
# ---------------------------------------------------------------------------

def _compute_cv_shortlist(
    shortlist:     List[Scenario],
    target_model:  HeteroBNNEmbedding,
    proxy_model:   HeteroBNNEmbedding,
    random_state:  int,
    device:        str = "cpu",
) -> np.ndarray:
    """
    Compute mu_CV for every scenario in the shortlist using BNN draws only.

    All draw calls are batched across the shortlist — no per-scenario loop
    for the BNN forward passes (only the CV arithmetic loops per scenario).

    Returns (S,) array of mu_hat values.
    """
    S = len(shortlist)
    if S == 0:
        return np.array([], dtype=np.float64)

    # ── f: N_TARGET_DRAWS target BNN draws for each shortlist scenario ────
    # shape (N_TARGET_DRAWS, S)
    f_draws = _draws_at_scenarios(target_model, shortlist, N_TARGET_DRAWS, device)

    # ── g_paired: N_PROXY_DRAWS proxy BNN draws at each shortlist scenario
    # shape (N_PROXY_DRAWS, S)
    g_paired_draws = _draws_at_scenarios(proxy_model, shortlist, N_PROXY_DRAWS, device)

    # ── g_unpaired: proxy BNN at N_PERTURB_SCENARIOS perturbed x's per scenario
    # Build all perturbed scenarios for the entire shortlist at once
    perturb_rng = np.random.default_rng(random_state)
    all_perturbed: List[Scenario] = []
    for sc in shortlist:
        perturbed = sample_perturbed_scenarios(sc, rng=perturb_rng)
        all_perturbed.extend(perturbed)
    # shape (1, S * N_PERTURB_SCENARIOS) → one draw each
    g_unpaired_flat = _draws_at_scenarios(
        proxy_model, all_perturbed, n_draws=1, device=device
    )[0]   # (S * N_PERTURB_SCENARIOS,)

    # ── CV per scenario ───────────────────────────────────────────────────
    cv_vals = np.full(S, np.nan)
    for j in range(S):
        f_j        = f_draws[:, j].astype(np.float64)          # (4,)
        g_p_j      = g_paired_draws[:, j].astype(np.float64)   # (4,)
        g_u_j      = g_unpaired_flat[
            j * N_PERTURB_SCENARIOS : (j + 1) * N_PERTURB_SCENARIOS
        ].astype(np.float64)                                    # (10,)

        result     = cv_estimate(f_j, g_p_j, g_u_j)
        cv_vals[j] = result.mu_hat

    return cv_vals


# ---------------------------------------------------------------------------
# Main acquisition function
# ---------------------------------------------------------------------------

def scout_acquisition(
    state:             ALState,
    batch_size:        int   = 2,
    iteration:         int   = 0,
    mi_shortlist_frac: float = 0.15,
    min_shortlist:     int   = 5,
    random_state:      int   = 0,
    mi_kwargs:         dict  = None,
    bnn_epochs:        int   = 800,
    bnn_lr:            float = 1e-3,
    bnn_weight_decay:  float = 1e-6,
    bnn_p_drop:        float = 0.10,
    device:            str   = "cpu",
) -> List[Scenario]:
    """
    Select `batch_size` pool scenarios using MI + mu_CV.
    No subprocess calls — all CV estimation uses BNN forward passes.

    Parameters
    ----------
    state             : current AL state
    batch_size        : scenarios to select per round (default 2)
    iteration         : current AL round
    mi_shortlist_frac : fraction of pool as MI shortlist
    min_shortlist     : minimum shortlist size
    random_state      : KMeans + perturbation seed
    mi_kwargs         : MI hyperparameter overrides
    bnn_*             : BNN training hyperparameters
    device            : torch device string
    """
    X_train       = state.X_train()
    X_proxy_train = state.X_proxy_train()
    X_pool        = state.X_pool()

    # Fallback: random if insufficient data
    if len(X_train) == 0 or len(X_pool) == 0:
        rng = np.random.default_rng(random_state)
        k   = min(batch_size, len(state.pool))
        return [state.pool[i] for i in rng.choice(len(state.pool), k, replace=False)]

    # ── Step 1: Train target BNN on y_target ─────────────────────────────
    target_model = _train_bnn(
        X_train.astype(np.float32),
        state.y_train_mean(),
        epochs=bnn_epochs, lr=bnn_lr,
        weight_decay=bnn_weight_decay, p_drop=bnn_p_drop,
        device=device, label="target",
    )

    # ── Step 2: Train proxy BNN on y_proxy (5× more scenarios) ───────────
    proxy_model = _train_bnn(
        X_proxy_train.astype(np.float32),
        state.y_proxy_train_mean(),
        epochs=bnn_epochs, lr=bnn_lr,
        weight_decay=bnn_weight_decay, p_drop=bnn_p_drop,
        device=device, label="proxy",
    )

    # ── Step 3: MI on full pool ───────────────────────────────────────────
    kw = dict(MI_DEFAULTS)
    if mi_kwargs:
        kw.update(mi_kwargs)
    kw["random_state"] = random_state + iteration

    mi_vals, _, _, _, _, _ = fit_support_and_compute_mi(
        X_support = X_train.astype(np.float64),
        X_query   = X_pool.astype(np.float64),
        **kw,
    )
    mi_vals = np.nan_to_num(mi_vals, nan=0.0)

    frac    = 0.05 if iteration > 2 else mi_shortlist_frac
    n_top   = max(min_shortlist, int(frac * len(mi_vals)))
    n_top   = min(n_top, len(mi_vals))
    top_local = np.argsort(mi_vals)[-n_top:]

    shortlist = [state.pool[i] for i in top_local]
    print(f"  [SCOUT] MI shortlist: {n_top}  "
          f"MI max={mi_vals.max():.4g}  median={np.median(mi_vals):.4g}",
          flush=True)

    # ── Step 4: mu_CV for entire shortlist (vectorised BNN draws) ─────────
    print(f"  [SCOUT] Computing mu_CV for {n_top} shortlist scenarios…", flush=True)
    cv_vals = _compute_cv_shortlist(
        shortlist    = shortlist,
        target_model = target_model,
        proxy_model  = proxy_model,
        random_state = random_state + iteration * 9973,
        device       = device,
    )

    # Replace NaN with global target mean (neutral fallback)
    fallback = float(np.mean(state.y_train_mean()))
    cv_vals  = np.where(np.isfinite(cv_vals), cv_vals, fallback)

    print(f"  [SCOUT] mu_CV: max={cv_vals.max():.4g}  "
          f"min={cv_vals.min():.4g}  median={np.median(cv_vals):.4g}",
          flush=True)

    # ── Step 5: Select top batch_size by highest mu_CV ────────────────────
    order    = np.argsort(cv_vals)[::-1]
    selected = [shortlist[i] for i in order[:batch_size]]
    print(f"  [SCOUT] Selected: {[s.scenario_id for s in selected]}", flush=True)
    return selected
