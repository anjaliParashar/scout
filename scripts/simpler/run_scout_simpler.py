#!/usr/bin/env python3
"""
scripts/run_scout_simpler.py
-----------------------------
SCOUT active-learning loop for SimplerEnv.

Evaluation protocol
--------------------
  Seeds per scenario: 2 (both target and proxy)
  y value: mean over the 2 seeds

Initial seed (n_init scenarios):
  Target eval : n_init scenarios × 2 seeds  →  y_target per scenario
  Proxy eval  : 5 × n_init scenarios × 2 seeds
                = n_init paired scenarios + 4 × n_init proxy-only scenarios

Sequential rounds (n_rounds=20, batch_size=2):
  Each selected scenario: 2 target seeds + 2 proxy seeds
  Same number of target and proxy evaluations per selected scenario.

Example
-------
python scripts/simpler/run_scout_simpler.py \
    --logging-root ./results/scout \
    --pool-size 1000 \
    --n-init 10 \
    --n-rounds 20 \
    --batch-size 2 \
    --n-seeds 1 \
    --seed 42 \
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.simpler.domain import DesignSpaceLimits, build_scenario_pool
from utils.simpler.al_state import ALState
from utils.simpler.rollout_runner import run_proxy_rollouts, run_target_rollouts
from utils.simpler.scout_simpler import scout_acquisition


# ---------------------------------------------------------------------------
# Rollout helper: collect per-seed outcomes
# ---------------------------------------------------------------------------
"""python scripts/simpler/run_scout_simpler.py \
    --logging-root ./results/scout \
    --pool-size 1000 \
    --n-init 10 \
    --n-rounds 40 \
    --batch-size 2 \
    --n-seeds 1 \
    --seed 42
    """
def _collect_seeds(
    scenario,
    n_seeds:      int,
    logging_root: str,
    realization:  str,   # "target" or "proxy"
    base_seed:    int,
    dry_run:      bool,
) -> np.ndarray:
    """
    Run `n_seeds` rollouts at `scenario`, one per seed.
    Returns (n_seeds,) array of y values (NOT averaged — raw per-seed).
    """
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
    """Collect n_seeds target + n_seeds proxy rollouts. Returns (y_target, y_proxy)."""
    y_target = _collect_seeds(
        scenario, n_seeds, logging_root, "target", base_seed, dry_run)
    y_proxy  = _collect_seeds(
        scenario, n_seeds, logging_root, "proxy",  base_seed + n_seeds, dry_run)
    return y_target, y_proxy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    rng     = np.random.default_rng(args.seed)
    out_dir = Path(args.logging_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Build pool ────────────────────────────────────────────────────────
    limits = DesignSpaceLimits(n_grid=args.n_grid)
    pool   = build_scenario_pool(limits=limits, n_random=args.pool_size,
                                 seed=args.seed)
    print(f"[SCOUT] Pool: {len(pool)} scenarios")

    state = ALState(pool=pool)

    # ── Initial seed ──────────────────────────────────────────────────────
    # Target: n_init scenarios × n_seeds seeds
    # Proxy:  5 × n_init scenarios × n_seeds seeds
    #   = n_init paired (same as target) + 4 × n_init proxy-only
    n_init_proxy = 5 * args.n_init   # total proxy scenarios

    # Draw all init indices at once (no replacement, from full pool)
    all_init_local = rng.choice(len(state.pool), n_init_proxy, replace=False)
    target_local   = all_init_local[:args.n_init]        # first n_init → target+proxy
    proxy_only_local = all_init_local[args.n_init:]      # remaining 4*n_init → proxy only

    print(f"\n[SCOUT] Initial seed: {args.n_init} target + "
          f"{len(proxy_only_local)} proxy-only scenarios")

    # Collect target + paired proxy for the n_init target scenarios
    for i, local_idx in enumerate(target_local):
        sc = state.pool[local_idx]
        scenario_dir = f"{args.logging_root}/{i}"
        scenario_dir_path = Path(scenario_dir)
        breakpoint()
        scenario_dir_path.mkdir(parents=True, exist_ok=True)
        print(f"  [INIT target {i+1}/{args.n_init}] scenario_id={sc.scenario_id}")
        base = args.seed + i * 100
        y_target, y_proxy = _eval_both(sc, args.n_seeds,
                                        scenario_dir, base, args.dry_run)
        print(f"    y_target={y_target}  mean={np.mean(y_target):.3f}")
        print(f"    y_proxy ={y_proxy}   mean={np.mean(y_proxy):.3f}")
        state.add_observation(sc, y_target, y_proxy)

    # Collect proxy-only for the 4*n_init additional scenarios
    # Build id→scenario map from the original pool for safe lookup
    orig_pool_map = {s.scenario_id: s for s in pool}

    for i, local_idx in enumerate(proxy_only_local):
        sc_id = pool[local_idx].scenario_id
        scenario_dir = f"{args.logging_root}/{i}"
        scenario_dir_path = Path(scenario_dir)
        scenario_dir_path.mkdir(parents=True, exist_ok=True)
        if sc_id not in {s.scenario_id for s in state.pool}:
            continue   # already removed
        sc = orig_pool_map[sc_id]
        print(f"  [INIT proxy-only {i+1}/{len(proxy_only_local)}] "
              f"scenario_id={sc.scenario_id}")
        base    = args.seed + args.n_init * 100 + i * 100
        y_proxy = _collect_seeds(sc, args.n_seeds, scenario_dir,
                                 "proxy", base, args.dry_run)
        print(f"    y_proxy={y_proxy}  mean={np.mean(y_proxy):.3f}")
        state.add_proxy_only_observation(sc, y_proxy)

    state.save(out_dir / "init")
    print(f"\n[SCOUT] Seed done. target={len(state.train)}  "
          f"proxy_only={len(state.proxy_only)}  pool={len(state.pool)}")

    # ── AL rounds ─────────────────────────────────────────────────────────
    for t in range(args.n_rounds):
        
        print(f"\n{'='*60}")
        print(f"[SCOUT ROUND {t:02d}/{args.n_rounds-1}]  "
              f"target={len(state.train)}  pool={len(state.pool)}")
        print(f"{'='*60}")

        if len(state.pool) < args.batch_size:
            print("[STOP] Pool exhausted.")
            break
        
        

        batch = scout_acquisition(
            state      = state,
            batch_size = args.batch_size,
            iteration  = t,
            random_state = args.seed,
            bnn_epochs = args.bnn_epochs,
            device     = args.device,
        )
        print(f"  Acquired: {[s.scenario_id for s in batch]}")

        for j, sc in enumerate(batch):
            scenario_dir = f"{args.logging_root}/AL_{t}_{j}"
            scenario_dir_path = Path(scenario_dir)
            scenario_dir_path.mkdir(parents=True, exist_ok=True)
            print(f"  [EVAL {j+1}/{len(batch)}] scenario_id={sc.scenario_id}")
            base = args.seed + 100_000 + t * 10_000 + j * 100
            y_target, y_proxy = _eval_both(sc, args.n_seeds,
                                            scenario_dir, base, args.dry_run)
            print(f"    y_target={y_target}  mean={np.mean(y_target):.3f}")
            print(f"    y_proxy ={y_proxy}   mean={np.mean(y_proxy):.3f}")
            state.add_observation(sc, y_target, y_proxy)

        state.save(out_dir / f"iter_{t:02d}")
        y_t = state.y_train_mean()
        print(f"  y_target: min={y_t.min():.3f}  mean={y_t.mean():.3f}")

    state.save(out_dir / "final")
    print(f"\n[SCOUT DONE]  target={len(state.train)}  "
          f"proxy_only={len(state.proxy_only)}")


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--logging-root", type=str,   default="./results/scout")
    p.add_argument("--pool-size",    type=int,   default=500)
    p.add_argument("--n-grid",       type=int,   default=3)
    p.add_argument("--n-init",       type=int,   default=20,
                   help="Number of TARGET init scenarios; proxy gets 5×")
    p.add_argument("--n-rounds",     type=int,   default=20)
    p.add_argument("--batch-size",   type=int,   default=2)
    p.add_argument("--n-seeds",      type=int,   default=2,
                   help="Seeds per scenario for both target and proxy")
    p.add_argument("--bnn-epochs",   type=int,   default=800)
    p.add_argument("--device",       type=str,   default="cpu")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--dry-run",      action="store_true")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
