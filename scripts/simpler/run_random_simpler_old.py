#!/usr/bin/env python3
"""
scripts/run_random_simpler.py
------------------------------
Random sampling baseline — same evaluation protocol as run_scout_simpler.py.

Initial seed : n_init target + 4*n_init proxy-only scenarios, 2 seeds each.
Sequential   : batch_size=2 scenarios per round, 2 seeds each (target + proxy).
Rounds       : n_rounds=20.

Use the same --seed as the SCOUT run for a fair comparison
(identical initial sample drawn from the same pool).
python scripts/simpler/run_random_simpler.py \
    --logging-root ./results/random \
    --pool-size 1000 \
    --n-init 10 \
    --n-rounds 40 \
    --batch-size 2 \
    --n-seeds 2 \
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
from utils.simpler.random_baseline import random_acquisition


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
                               "proxy", base_seed + n_seeds, dry_run)
    return y_target, y_proxy


def main(args):
    rng     = np.random.default_rng(args.seed)
    out_dir = Path(args.logging_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    limits = DesignSpaceLimits(n_grid=args.n_grid)
    pool   = build_scenario_pool(limits=limits, n_random=args.pool_size,
                                 seed=args.seed)
    state  = ALState(pool=pool)

    # ── Initial seed (same structure as SCOUT for fair comparison) ────────
    n_init_proxy = 5 * args.n_init
    all_init_local   = rng.choice(len(state.pool), n_init_proxy, replace=False)
    target_local     = all_init_local[:args.n_init]
    proxy_only_local = all_init_local[args.n_init:]
    orig_pool_map    = {s.scenario_id: s for s in pool}

    print(f"[RANDOM] Initial seed: {args.n_init} target + "
          f"{len(proxy_only_local)} proxy-only")

    for i, local_idx in enumerate(target_local):
        sc = state.pool[local_idx]
        print(f"  [INIT target {i+1}/{args.n_init}] scenario_id={sc.scenario_id}")
        base = args.seed + i * 100
        y_target, y_proxy = _eval_both(sc, args.n_seeds,
                                        args.logging_root, base, args.dry_run)
        state.add_observation(sc, y_target, y_proxy)

    for i, local_idx in enumerate(proxy_only_local):
        sc_id = pool[local_idx].scenario_id
        if sc_id not in {s.scenario_id for s in state.pool}:
            continue
        sc = orig_pool_map[sc_id]
        base    = args.seed + args.n_init * 100 + i * 100
        y_proxy = _collect_seeds(sc, args.n_seeds, args.logging_root,
                                 "proxy", base, args.dry_run)
        state.add_proxy_only_observation(sc, y_proxy)

    state.save(out_dir / "init")
    print(f"[RANDOM] Seed done. target={len(state.train)}  "
          f"proxy_only={len(state.proxy_only)}")

    # ── AL rounds ─────────────────────────────────────────────────────────
    for t in range(args.n_rounds):
        print(f"\n[RANDOM ROUND {t:02d}/{args.n_rounds-1}]  "
              f"target={len(state.train)}  pool={len(state.pool)}")

        if len(state.pool) < args.batch_size:
            print("[STOP] Pool exhausted.")
            break

        batch = random_acquisition(state, args.batch_size, rng)
        print(f"  Selected: {[s.scenario_id for s in batch]}")

        for j, sc in enumerate(batch):
            base = args.seed + 100_000 + t * 10_000 + j * 100
            y_target, y_proxy = _eval_both(sc, args.n_seeds,
                                            args.logging_root, base, args.dry_run)
            print(f"  [EVAL] scenario_id={sc.scenario_id}  "
                  f"y_target mean={np.mean(y_target):.3f}  "
                  f"y_proxy mean={np.mean(y_proxy):.3f}")
            state.add_observation(sc, y_target, y_proxy)

        state.save(out_dir / f"iter_{t:02d}")

    state.save(out_dir / "final")
    print(f"\n[RANDOM DONE]  target={len(state.train)}")


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--logging-root", type=str,   default="./results/random")
    p.add_argument("--pool-size",    type=int,   default=500)
    p.add_argument("--n-grid",       type=int,   default=3)
    p.add_argument("--n-init",       type=int,   default=20)
    p.add_argument("--n-rounds",     type=int,   default=20)
    p.add_argument("--batch-size",   type=int,   default=2)
    p.add_argument("--n-seeds",      type=int,   default=2)
    p.add_argument("--device",       type=str,   default="cpu")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--dry-run",      action="store_true")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
