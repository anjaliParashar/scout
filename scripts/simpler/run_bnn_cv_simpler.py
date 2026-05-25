#!/usr/bin/env python3
"""
scripts/simpler/run_bnn_cv_simpler.py
---------------------------------------
BNN-CV active-learning baseline for SimplerEnv.

Follows the same directory/seed/init conventions as run_random_simpler.py.
Uses bnn_cv_baseline.bnn_cv_acquisition to select scenarios by lowest
CV-corrected BNN mean (most likely to fail).

Example
-------
python scripts/simpler/run_bnn_cv_simpler.py \\
    --logging-root   ./results/bnn_cv \\
    --scout-init-dir ./results/scout/init \\
    --pool-size 1000 --n-grid 3 --seed 42 \\
    --n-rounds 20 --batch-size 2 --n-seeds 2
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simpler_utils.domain import DesignSpaceLimits, build_scenario_pool
from simpler_utils.al_state import ALState
from simpler_utils.rollout_runner import run_proxy_rollouts, run_target_rollouts
from simpler_utils.bnn_cv_baseline import bnn_cv_acquisition


# ---------------------------------------------------------------------------
# Rollout helpers — identical to run_random_simpler.py
# ---------------------------------------------------------------------------

def _collect_seeds(scenario, n_seeds, logging_root, realization, base_seed, dry_run):
    vals = []
    for s in range(n_seeds):
        if realization == "target":
            mean_y, _, _ = run_target_rollouts(
                scenario, logging_root, n_target=1,
                seed=base_seed + s, dry_run=dry_run)
        else:
            mean_y, _, _ = run_proxy_rollouts(
                scenario, logging_root, n_proxy=1,
                seed=base_seed + s, dry_run=dry_run)
        vals.append(mean_y)
    return np.array(vals, dtype=np.float64)


def _eval_both(scenario, n_seeds, logging_root, base_seed, dry_run):
    y_target = _collect_seeds(scenario, n_seeds, logging_root,
                               "target", base_seed, dry_run)
    y_proxy  = _collect_seeds(scenario, n_seeds, logging_root,
                               "proxy",  base_seed + n_seeds, dry_run)
    return y_target, y_proxy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    rng     = np.random.default_rng(args.seed)
    out_dir = Path(args.logging_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    limits = DesignSpaceLimits(n_grid=args.n_grid)
    pool   = build_scenario_pool(limits=limits, n_random=args.pool_size,
                                 seed=args.seed)

    # ── Initial seed — reuse SCOUT or collect own ─────────────────────────
    if args.scout_init_dir:
        scout_init = Path(args.scout_init_dir)
        print(f"[BNN-CV] Loading init from {scout_init}")
        state = ALState.load(scout_init)
        pool_ids  = {s.scenario_id for s in pool}
        evaluated = ({s.scenario_id for s in state.train} |
                     {s.scenario_id for s in state.proxy_only})
        unknown   = evaluated - pool_ids
        if unknown:
            print(f"  [WARN] {len(unknown)} scenario_ids not in pool.")
        state.pool = [s for s in pool if s.scenario_id not in evaluated]
        state.save(out_dir / "init")
        print(f"[BNN-CV] Loaded: target={len(state.train)}  "
              f"proxy_only={len(state.proxy_only)}  "
              f"pool={len(state.pool)}")
    else:
        state = ALState(pool=pool)
        n_init_proxy   = 5 * args.n_init
        all_init_local = rng.choice(len(state.pool), n_init_proxy, replace=False)
        target_local   = all_init_local[:args.n_init]
        proxy_only_local = all_init_local[args.n_init:]
        orig_pool_map  = {s.scenario_id: s for s in pool}

        print(f"[BNN-CV] Collecting init: {args.n_init} target + "
              f"{len(proxy_only_local)} proxy-only")
        for i, li in enumerate(target_local):
            sc   = state.pool[li]
            base = args.seed + i * 100
            sc_dir = str(out_dir / f"{i}")
            Path(sc_dir).mkdir(parents=True, exist_ok=True)
            y_target, y_proxy = _eval_both(sc, args.n_seeds, sc_dir,
                                            base, args.dry_run)
            state.add_observation(sc, y_target, y_proxy)

        for i, li in enumerate(proxy_only_local):
            sc_id = pool[li].scenario_id
            if sc_id not in {s.scenario_id for s in state.pool}:
                continue
            sc   = orig_pool_map[sc_id]
            base = args.seed + args.n_init * 100 + i * 100
            y_p  = _collect_seeds(sc, args.n_seeds, str(out_dir),
                                   "proxy", base, args.dry_run)
            state.add_proxy_only_observation(sc, y_p)

        state.save(out_dir / "init")
        print(f"[BNN-CV] Init done. target={len(state.train)}")

    # ── BNN-CV AL rounds ──────────────────────────────────────────────────
    for t in range(args.n_rounds):
        print(f"\n[BNN-CV ROUND {t:02d}/{args.n_rounds-1}]  "
              f"target={len(state.train)}  pool={len(state.pool)}")

        if len(state.pool) < args.batch_size:
            print("[STOP] Pool exhausted.")
            break

        batch = bnn_cv_acquisition(
            state        = state,
            batch_size   = args.batch_size,
            iteration    = t,
            random_state = args.seed + t,
            bnn_epochs   = args.bnn_epochs,
            device       = args.device,
        )
        print(f"  Selected: {[s.scenario_id for s in batch]}")

        for j, sc in enumerate(batch):
            base    = args.seed + 100_000 + t * 10_000 + j * 100
            sc_dir  = str(out_dir / f"bnn_cv_{t}_{j}")
            Path(sc_dir).mkdir(parents=True, exist_ok=True)
            y_target, y_proxy = _eval_both(sc, args.n_seeds, sc_dir,
                                            base, args.dry_run)
            print(f"  [EVAL] id={sc.scenario_id}  "
                  f"y_target={y_target.mean():.3f}  y_proxy={y_proxy.mean():.3f}")
            state.add_observation(sc, y_target, y_proxy)

        state.save(out_dir / f"iter_{t:02d}")

    state.save(out_dir / "final")
    print(f"\n[BNN-CV DONE]  target={len(state.train)}")


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--logging-root",   type=str, default="./results/bnn_cv")
    p.add_argument("--pool-size",      type=int, default=1000)
    p.add_argument("--n-grid",         type=int, default=3)
    p.add_argument("--n-init",         type=int, default=20)
    p.add_argument("--n-rounds",       type=int, default=20)
    p.add_argument("--batch-size",     type=int, default=2)
    p.add_argument("--n-seeds",        type=int, default=2)
    p.add_argument("--bnn-epochs",     type=int, default=800)
    p.add_argument("--seed",           type=int, default=42)
    p.add_argument("--device",         type=str, default="cpu")
    p.add_argument("--dry-run",        action="store_true")
    p.add_argument("--scout-init-dir", type=str, default="")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
