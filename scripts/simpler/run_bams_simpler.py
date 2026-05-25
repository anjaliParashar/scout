#!/usr/bin/env python3
"""
scripts/simpler/run_bams_simpler.py
--------------------------------------
BAMS active-learning baseline for SimplerEnv.

Follows the same directory/seed/init conventions as run_random_simpler.py.
Uses bams_simpler_baseline.bams_simpler_acquisition to select HF (target)
and LF (proxy) scenarios via the augmented multi-fidelity GP.

The encoder must be pre-trained via train_encoder_simpler.py.
If --encoder-path is not provided, the raw 19-dim feature is used.

Example
-------
# 1. Train encoder first
python scripts/simpler/train_encoder_simpler.py \\
    --scout-init-dir ./results/scout/init \\
    --output-dir ./results/encoder

# 2. Run BAMS
python scripts/simpler/run_bams_simpler.py \
    --logging-root   ./outputs/simpler/bams \
    --scout-init-dir ./results/scout/init \
    --encoder-path   ./outputs/simpler/encoder/encoder_weights.pt \
    --pool-size 1000 --n-grid 3 --seed 42 \
    --n-rounds 20 --batch-size 2 --n-seeds 2
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.simpler.domain import DesignSpaceLimits, build_scenario_pool
from utils.simpler.al_state import ALState
from utils.simpler.rollout_runner import run_proxy_rollouts, run_target_rollouts
from utils.simpler.bams_baseline_simpler import bams_simpler_acquisition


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
# Load encoder
# ---------------------------------------------------------------------------

def _load_encoder(encoder_path: str):
    if not encoder_path:
        return None
    sys.path.insert(0, str(Path(encoder_path).parents[2]))
    from utils.simpler.bams_baseline_simpler import ScenarioEncoder
    # local import to avoid circular
    from scripts.simpler.train_encoder import ScenarioEncoder as SE
    ckpt  = torch.load(encoder_path, map_location="cpu")
    model = SE(input_dim=ckpt.get("input_dim", 19),
               latent_dim=ckpt.get("latent_dim", 12))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[BAMS] Loaded encoder from {encoder_path}")
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    rng     = np.random.default_rng(args.seed)
    out_dir = Path(args.logging_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load encoder
    encoder = None
    if args.encoder_path:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from scripts.train_encoder_simpler import ScenarioEncoder
            ckpt    = torch.load(args.encoder_path, map_location="cpu")
            encoder = ScenarioEncoder(
                input_dim  = ckpt.get("input_dim",  19),
                latent_dim = ckpt.get("latent_dim", 12),
            )
            encoder.load_state_dict(ckpt["model_state_dict"])
            encoder.eval()
            print(f"[BAMS] Encoder loaded from {args.encoder_path}")
        except Exception as e:
            print(f"[WARN] Could not load encoder ({e}). Using raw features.")

    limits = DesignSpaceLimits(n_grid=args.n_grid)
    pool   = build_scenario_pool(limits=limits, n_random=args.pool_size,
                                 seed=args.seed)

    # ── Initial seed ──────────────────────────────────────────────────────
    if args.scout_init_dir:
        scout_init = Path(args.scout_init_dir)
        print(f"[BAMS] Loading init from {scout_init}")
        state = ALState.load(scout_init)
        pool_ids  = {s.scenario_id for s in pool}
        evaluated = ({s.scenario_id for s in state.train} |
                     {s.scenario_id for s in state.proxy_only})
        unknown   = evaluated - pool_ids
        if unknown:
            print(f"  [WARN] {len(unknown)} ids not in pool.")
        state.pool = [s for s in pool if s.scenario_id not in evaluated]
        state.save(out_dir / "init")
        print(f"[BAMS] Loaded: target={len(state.train)}  "
              f"proxy_only={len(state.proxy_only)}  pool={len(state.pool)}")
    else:
        state = ALState(pool=pool)
        n_init_proxy   = 5 * args.n_init
        all_init_local = rng.choice(len(state.pool), n_init_proxy, replace=False)
        target_local   = all_init_local[:args.n_init]
        proxy_only_local = all_init_local[args.n_init:]
        orig_pool_map  = {s.scenario_id: s for s in pool}

        print(f"[BAMS] Init: {args.n_init} target + "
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
        print(f"[BAMS] Init done. target={len(state.train)}")

    # ── BAMS AL rounds ────────────────────────────────────────────────────
    for t in range(args.n_rounds):
        print(f"\n[BAMS ROUND {t:02d}/{args.n_rounds-1}]  "
              f"target={len(state.train)}  pool={len(state.pool)}")

        if len(state.pool) < args.batch_size:
            print("[STOP] Pool exhausted.")
            break

        hf_batch, lf_batch = bams_simpler_acquisition(
            state          = state,
            encoder        = encoder,
            batch_size     = args.batch_size,
            iteration      = t,
            random_state   = args.seed + t,
            bams_threshold = args.bams_threshold,
            lf_cost        = args.bams_lf_cost,
            n_clusters     = args.bams_n_clusters,
            gp_max_train   = args.bams_gp_max_train,
        )

        # Evaluate HF (target + proxy)
        for j, sc in enumerate(hf_batch):
            base   = args.seed + 100_000 + t * 10_000 + j * 100
            sc_dir = str(out_dir / f"bams_hf_{t}_{j}")
            Path(sc_dir).mkdir(parents=True, exist_ok=True)
            y_target, y_proxy = _eval_both(sc, args.n_seeds, sc_dir,
                                            base, args.dry_run)
            print(f"  [HF EVAL] id={sc.scenario_id}  "
                  f"y_target={y_target.mean():.3f}  y_proxy={y_proxy.mean():.3f}")
            state.add_observation(sc, y_target, y_proxy)

        # Evaluate LF (proxy only)
        for j, sc in enumerate(lf_batch):
            base   = args.seed + 200_000 + t * 10_000 + j * 100
            sc_dir = str(out_dir / f"bams_lf_{t}_{j}")
            Path(sc_dir).mkdir(parents=True, exist_ok=True)
            y_proxy = _collect_seeds(sc, args.n_seeds, sc_dir,
                                     "proxy", base, args.dry_run)
            print(f"  [LF EVAL] id={sc.scenario_id}  "
                  f"y_proxy={y_proxy.mean():.3f}")
            state.add_proxy_only_observation(sc, y_proxy)

        state.save(out_dir / f"iter_{t:02d}")

    state.save(out_dir / "final")
    print(f"\n[BAMS DONE]  target={len(state.train)}  "
          f"proxy_only={len(state.proxy_only)}")


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--logging-root",     type=str, default="./results/bams")
    p.add_argument("--pool-size",        type=int, default=1000)
    p.add_argument("--n-grid",           type=int, default=3)
    p.add_argument("--n-init",           type=int, default=20)
    p.add_argument("--n-rounds",         type=int, default=20)
    p.add_argument("--batch-size",       type=int, default=2)
    p.add_argument("--n-seeds",          type=int, default=1)
    p.add_argument("--seed",             type=int, default=42)
    p.add_argument("--device",           type=str, default="cpu")
    p.add_argument("--dry-run",          action="store_true")
    p.add_argument("--scout-init-dir",   type=str, default="")
    p.add_argument("--encoder-path",     type=str, default="",
                   help="Path to encoder_weights.pt from train_encoder_simpler.py")
    p.add_argument("--bams-threshold",   type=float, default=0.5)
    p.add_argument("--bams-lf-cost",     type=float, default=0.5)
    p.add_argument("--bams-n-clusters",  type=int,   default=6)
    p.add_argument("--bams-gp-max-train", type=int,  default=200)
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
