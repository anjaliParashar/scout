# Active Learning Project

Real-to-sim active learning pipeline for autonomous vehicle scenario evaluation,
with a 2-D toy domain for rapid algorithm development and baseline comparison.

---

## Project layout

```
al_project/
├── scripts/
│   ├── nuplan/                   # Full nuplan dataset experiments
│   │   ├── 1_mi_test.py          # Test MI with varying initial regions
│   │   ├── 2_bnn_test.py         # BNN + CV test on shared t-SNE
│   │   ├── 3_combine.py          # Full MI+CV closed-loop AL (main method)
│   │   └── 4_baselines.py        # Run any nuplan baseline (--baseline flag)
│   │
│   └── toy2D/                    # 2-D synthetic domain experiments
│       ├── run_mi_cv.py          # MI+CV pipeline (equivalent to 3_combine)
│       ├── baseline_random.py    # Baseline 1: uniform random
│       ├── baseline_importance_sampling.py  # Baseline 2: IS via sim
│       ├── baseline_gp_micv.py   # Baseline 3: MI+CV with GP surrogate
│       ├── baseline_bnn_cv.py    # Baseline 4: μ_CV with BNN (no MI)
│       ├── baseline_bams.py      # Baseline 5: BAMS (arXiv:2411.17826)
│       └── compare_all.py        # Run all 6 strategies, produce comparison plots
│
└── utils/
    ├── nuplan/                   # All utilities for the nuplan experiment
    │   ├── data_utils.py         # Loading, embedding parsing
    │   ├── tsne_utils.py         # Shared t-SNE cache
    │   ├── mi_utils.py           # Support-state MI estimator
    │   ├── bnn_utils.py          # Heteroscedastic MC-dropout BNN
    │   ├── cv_utils.py           # Control-variates estimator (parallel)
    │   ├── al_utils.py           # Acquisition, lambda schedule, hooks
    │   ├── plot_utils.py         # All nuplan t-SNE plots
    │   └── gp_utils_nuplan.py    # Lightweight GP for nuplan baselines
    │
    ├── toy2D/                    # All utilities for the toy2D experiment
    │   ├── domain.py             # 2-D synthetic domain (real/sim, diamonds)
    │   ├── gp_utils.py           # BoTorch GP training and inference
    │   ├── mi_toy.py             # MI + CV estimators for toy2D
    │   └── plot_toy.py           # All toy2D plotting functions
    │
    └── baseline/                 # All baseline implementations
        ├── random_baseline.py    # Uniform random acquisition
        ├── importance_sampling_baseline.py  # IS via sim proxy
        ├── gp_micv_baseline.py   # MI+CV with GP surrogate
        ├── bnn_cv_baseline.py    # μ_CV with BNN (no MI)
        └── bams_baseline.py      # BAMS / BAS (Sinha et al. 2024)
```

---

## Quick start — toy2D

### Run all baselines and produce comparison plots
```bash
cd al_project
python scripts/toy2D/compare_all.py \
    --n-rounds 6 --batch-size 5 --n-init 10 --pool-size 500 \
    --output-dir outputs/toy2D/comparison --seed 7
```

### Run a single strategy
```bash
# MI+CV (main method)
python scripts/toy2D/run_mi_cv.py --n-rounds 6 --output-dir outputs/toy2D/mi_cv

# Random
python scripts/toy2D/baseline_random.py --n-rounds 6 --output-dir outputs/toy2D/random

# Importance sampling
python scripts/toy2D/baseline_importance_sampling.py --n-rounds 6 --output-dir outputs/toy2D/is

# MI+CV with GP surrogate
python scripts/toy2D/baseline_gp_micv.py --n-rounds 6 --output-dir outputs/toy2D/gp_micv

# μ_CV with BNN (no MI)
python scripts/toy2D/baseline_bnn_cv.py --n-rounds 6 --output-dir outputs/toy2D/bnn_cv

# BAMS (BAS single-fidelity)
python scripts/toy2D/baseline_bams.py --n-rounds 6 --pool-size 300 --output-dir outputs/toy2D/bams

# BAMS multifidelity (sim = cheap fidelity at 15% cost)
python scripts/toy2D/baseline_bams.py --n-rounds 6 --pool-size 300 \
    --low-fidelity-cost 0.15 --output-dir outputs/toy2D/bams_mf
```

---

## Quick start — nuplan

### Step 1: Compute shared t-SNE (run once)
```bash
python scripts/nuplan/1_mi_test.py \
    --parquet /path/to/nuplan.parquet \
    --initial-region random \
    --output-dir outputs/nuplan/mi_test
```

### Step 2: BNN + CV diagnostic
```bash
python scripts/nuplan/2_bnn_test.py \
    --parquet /path/to/nuplan.parquet \
    --output-dir outputs/nuplan/bnn_test
```

### Step 3: Full closed-loop AL (main method)
```bash
python scripts/nuplan/3_combine.py \
    --parquet /path/to/nuplan.parquet \
    --n-acq-iters 20 --batch-acq-size 10 --remove-unknown \
    --output-dir outputs/nuplan/al_run
```

### Step 4: Baselines
```bash
for B in random is bams bnn_cv; do
  python scripts/nuplan/4_baselines.py \
      --parquet /path/to/nuplan.parquet \
      --baseline $B \
      --n-acq-iters 20 --batch-acq-size 10 \
      --output-dir outputs/nuplan/baselines/$B
done
```

---

## Baselines

| # | Name | Script | Key idea |
|---|------|--------|----------|
| 1 | Random | `baseline_random.py` | Uniform draws from pool |
| 2 | IS (sim) | `baseline_importance_sampling.py` | `q(x) ∝ softmax(β · sim(x))` |
| 3 | GP MI+CV | `baseline_gp_micv.py` | Same objective, GP instead of BNN |
| 4 | BNN μ_CV | `baseline_bnn_cv.py` | CV only, no MI exploration term |
| 5 | BAMS / BAS | `baseline_bams.py` | Forward-looking point-variance minimisation (Sinha et al. arXiv:2411.17826) |

### BAMS details

BAMS (Bayesian Adaptive Multifidelity Sampling) fits a GP on the real-valued
performance metric and selects batches by greedily minimising the expected
forward-looking point variance of the GP-based failure-rate estimator:

```
J({xj}) = E_P[ βn(X; {xj}) ]

βn(x; Xm) = Φ₂( ŝ(x), −ŝ(x); [[1, t̂−1], [t̂−1, 1]] )

ŝ(x)  = (γ − μn(x)) / σn(x)
t̂(x)  = 1 − covn(x, Xm) covn(Xm,Xm)⁻¹ covn(Xm,x) / σ²n(x)
```

Clustering (S clusters) reduces the O(mN²) sequential selection to O(mN²/S²).
The multifidelity extension normalises ΔJ by evaluation cost: `ΔJ(x,l) / c(l)`.

---

## Dependencies

```
pip install numpy scipy scikit-learn matplotlib torch botorch gpytorch joblib
```

For nuplan experiments:
```
pip install pandas pyarrow
```
