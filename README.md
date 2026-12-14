# engine-rul-conformal

Remaining useful life (RUL) prediction for turbofan engines on NASA C-MAPSS,
with **split conformal prediction intervals** and an honest check of whether
those intervals actually cover the truth.

## Problem

Given noisy sensor readings from an aircraft engine, predict how many cycles
it will keep running before failure. Two point predictors are compared:

- **Ridge regression** on trailing-window sensor statistics (linear baseline)
- **LightGBM** on the same features

For each predictor, split conformal prediction turns point estimates into
intervals that should contain the true RUL with probability `1 - α`. The
point of this repo is not just to produce intervals, but to **measure their
empirical coverage** on engines the models have never seen.

## Dataset

- **Source:** NASA Prognostics Center of Excellence (PCoE), *Turbofan Engine
  Degradation Simulation Data Set* (C-MAPSS), the data behind the 2008 PHM
  Challenge. Subsets used: **FD001** (one fault mode, one operating condition)
  and **FD003** (two fault modes, one operating condition).
- **Official page:** <https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/>
- **Download note (checked 2026-12-14):** the official archive link on that
  page (`phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+...zip`) returned
  **HTTP 403 AccessDenied**, and the NASA Open Data Portal CKAN entry exposes
  no files. `scripts/download_data.py` therefore downloads the original NASA
  text files from the public GitHub mirror
  [`hankroark/Turbofan-Engine-Degradation`](https://github.com/hankroark/Turbofan-Engine-Degradation)
  and verifies a pinned SHA-256 for every file. File shapes match the
  documented C-MAPSS format (100 train engines, 100 test engines, 100 RUL
  labels per subset).
- **License:** C-MAPSS is a U.S. Government work distributed by NASA PCoE
  without an explicit open-source licence. The MIT licence in this repo
  covers **code only**; the data is not redistributed here. Check NASA's
  terms before reusing the data.
- **Not committed:** `data/` and `artifacts/` are git-ignored. The tiny
  sample used by tests is synthetic and generated in memory.

## Method

**Preprocessing** (`src/data.py`, `src/features.py`)

- Constant sensors on the training engines are dropped (15 of 21 remain for
  FD001, 16 for FD003).
- Training RUL is `last_cycle - cycle`, **capped at 125 cycles** (standard
  C-MAPSS convention). Test labels are never capped.
- Features for each cycle are trailing-window statistics (window = 30) per
  sensor: last value, mean, standard deviation and least-squares slope (60
  features for FD001, 64 for FD003). Windows at the start of a trajectory are
  left-padded by repeating the first row.

**Splits** (`configs/all.yaml`) — all splits are by **engine**, never by cycle:

| Split | Engines | How it is labelled |
|---|---|---|
| Train | 60 | all cycles of the run-to-failure trajectory |
| Calibration | 20 | one seeded truncation point per engine |
| Holdout | 20 | one seeded truncation point per engine |
| Official test | 100 | NASA test files + `RUL_FDxxx.txt` at last observed cycle |

The engine ids are shuffled with the run seed (0, 1, 2) and split 60/20/20.
Training engines run to failure, so their final cycle always has RUL 0; using
the last cycle for calibration would be meaningless. Calibration and holdout
engines are therefore truncated at a seeded random cycle uniformly between
50% and 95% of their total life, and the uncapped remaining life at that cut
is the label. This mimics the truncated NASA test trajectories. The official
test set is evaluated at each engine's final observed cycle, as in the PHM08
protocol.

**Models** (`src/models.py`)

- `Ridge(alpha=1.0)` inside a `StandardScaler` pipeline (scaler fit on
  training windows only).
- `LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15,
  min_child_samples=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0)`,
  `random_state = run seed`, single-threaded and deterministic.
- Hyperparameters were fixed in advance and were **not tuned** on the test
  set.

**Conformal intervals** (`src/conformal.py`)

- Split conformal on absolute residuals of the 20 calibration engines. The
  quantile uses the finite-sample rank `ceil((n+1)(1-alpha))`; with n = 20
  and 90% intervals that is the 19th of 20 residuals. Lower bounds are
  clipped at 0 cycles.
- Levels: 80% and 90%. Because sample sizes are small, intervals are
  sometimes conservative.
- **Mondrian variant:** separate quantiles for predicted-RUL bins
  `[0, 75)` and `[75, ∞)`. A bin with too few calibration points to support
  the requested level falls back to the pooled quantile; coverage is then no
  longer guaranteed and is reported per bin.
- Seeds 0, 1, 2 repeat the whole engine split, truncation, training and
  calibration. Numbers below are mean ± standard deviation over the 3 seeds
  of a single run on 2026-12-14.

**Metrics** (`src/metrics.py`): RMSE, MAE, R², NASA PHM08 score (late
predictions penalised more), empirical coverage and mean interval width.

## How to run

Requires Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. download FD001 + FD003 (checksum-verified, ~10 MB) into data/raw/
python scripts/download_data.py

# 2. train both models, both datasets, 3 seeds (~12 s on an Apple M4 CPU)
python -m src.train --config configs/all.yaml

# 3. evaluate, write results/ and figures/ (~4 s)
python -m src.evaluate --config configs/all.yaml

# fast tests on a tiny synthetic sample (no data or network needed)
pytest -q
```

Outputs: `results/FD001_summary.{json,csv}`, `results/FD003_summary.{json,csv}`,
`results/train_log.csv`, and figures in `results/figures/`. Model weights and
predictions go to the git-ignored `artifacts/` directory. CI runs the same
`pytest -q` on Ubuntu with Python 3.12.

## Results

All numbers below come from the run on 2026-12-14 produced by the commands
above (`results/*_summary.json`), not from literature.

### Point accuracy — official NASA test set (100 engines, mean ± std over 3 seeds)

| Dataset | Model | RMSE | MAE | R² | NASA score |
|---|---|---:|---:|---:|---:|
| FD001 | Ridge | 17.53 ± 0.25 | 14.42 ± 0.07 | 0.822 ± 0.005 | 507.3 ± 33.8 |
| FD001 | LightGBM | **14.59 ± 0.72** | **11.08 ± 0.47** | **0.877 ± 0.012** | **312.3 ± 25.6** |
| FD003 | Ridge | 19.01 ± 0.44 | 15.80 ± 0.33 | 0.789 ± 0.010 | 697.7 ± 65.1 |
| FD003 | LightGBM | **14.52 ± 0.37** | **10.92 ± 0.15** | **0.877 ± 0.006** | **392.4 ± 94.3** |

LightGBM beats the linear baseline on every point metric on both subsets
(lower RMSE / MAE / NASA score, higher R²).

### Interval coverage — official NASA test set (mean ± std over 3 seeds)

Target coverage is 0.80 or 0.90. `split` is plain split conformal; `Mondrian`
uses per-bin quantiles.

| Dataset | Model | Level | Method | Empirical coverage | Mean width (cycles) |
|---|---|---|---:|---:|---:|
| FD001 | Ridge | 80% | split | 0.793 ± 0.040 | 42.6 ± 3.0 |
| FD001 | Ridge | 90% | split | 0.840 ± 0.056 | 47.1 ± 7.1 |
| FD001 | Ridge | 80% | Mondrian | 0.773 ± 0.090 | 41.2 ± 5.0 |
| FD001 | Ridge | 90% | Mondrian | 0.863 ± 0.038 | 50.0 ± 8.6 |
| FD001 | LightGBM | 80% | split | **0.733 ± 0.060** | 32.9 ± 4.5 |
| FD001 | LightGBM | 90% | split | 0.867 ± 0.137 | 47.1 ± 15.9 |
| FD001 | LightGBM | 80% | Mondrian | 0.917 ± 0.059 | 46.3 ± 8.0 |
| FD001 | LightGBM | 90% | Mondrian | 0.853 ± 0.132 | 43.0 ± 11.9 |
| FD003 | Ridge | 80% | split | 0.883 ± 0.015 | 56.1 ± 2.1 |
| FD003 | Ridge | 90% | split | 0.943 ± 0.038 | 64.6 ± 7.7 |
| FD003 | Ridge | 80% | Mondrian | 0.920 ± 0.040 | 62.5 ± 9.2 |
| FD003 | Ridge | 90% | Mondrian | 0.970 ± 0.010 | 78.7 ± 16.3 |
| FD003 | LightGBM | 80% | split | 0.857 ± 0.103 | 46.1 ± 14.4 |
| FD003 | LightGBM | 90% | split | 0.927 ± 0.101 | 60.7 ± 17.8 |
| FD003 | LightGBM | 80% | Mondrian | 0.887 ± 0.091 | 48.1 ± 8.3 |
| FD003 | LightGBM | 90% | Mondrian | 0.923 ± 0.100 | 64.5 ± 16.1 |

What the check shows:

- **FD003 behaves as conformal theory predicts**: every method is at or above
  the target (80% → 0.86–0.92, 90% → 0.92–0.97). Intervals are somewhat
  conservative, which is expected with only 20 calibration points.
- **FD001 is the interesting failure case.** LightGBM's 90% intervals reach
  0.867 on average but range from 0.72 to 0.99 across seeds; its 80%
  intervals average 0.733 and never reach 0.80. Coverage is a property of the
  calibration draw, not a guarantee for one particular split.
- **Mondrian is not a free lunch here.** With 2 bins and 20 calibration
  engines, each bin has ~10 points, so per-bin quantiles are noisier and
  sometimes forced to fall back to the pooled quantile. On FD001 LightGBM at
  80% it over-covers (0.917) with wider intervals than plain split (46.3 vs
  32.9 cycles).

### Coverage by true RUL — LightGBM, 90% intervals, official test

| Dataset | True RUL bin | Split coverage | Split width | Mondrian coverage | Mondrian width |
|---|---|---:|---:|---:|---:|
| FD001 | 0–74 | 0.938 | 44.6 | 0.915 | 35.5 |
| FD001 | 75+ | 0.813 | 49.0 | 0.807 | 48.7 |
| FD003 | 0–74 | 0.959 | 57.6 | 0.939 | 53.8 |
| FD003 | 75+ | 0.895 | 63.8 | 0.908 | 74.8 |

The constant-width split intervals over-cover engines near failure (small
errors) and under-cover engines far from failure. This conditional-coverage
gap is visible in both subsets and is only partly reduced by the 2-bin
Mondrian variant.

### Held-out training engines (20 engines per seed)

Secondary evaluation on the holdout split, where each engine is cut at one
seeded point between 50% and 95% of its life:

| Dataset | Model | RMSE | R² | 90% split coverage | 90% split width |
|---|---|---:|---:|---:|---:|
| FD001 | Ridge | 19.75 ± 3.25 | 0.422 ± 0.243 | 0.750 ± 0.132 | 48.9 ± 7.7 |
| FD001 | LightGBM | 14.83 ± 4.56 | 0.653 ± 0.248 | 0.867 ± 0.058 | 47.9 ± 16.1 |
| FD003 | Ridge | 27.38 ± 7.27 | 0.589 ± 0.070 | 0.850 ± 0.100 | 66.6 ± 8.5 |
| FD003 | LightGBM | 23.08 ± 8.31 | 0.714 ± 0.078 | 0.833 ± 0.076 | 61.9 ± 18.3 |

R² is much lower here because each seed scores only 20 engines with a wide
RUL range, and predictions tend to be compressed toward the mean. The
official test set (100 engines) is the more stable estimate.

### Figures

![Predicted vs true RUL, FD001 official test](results/figures/pred_vs_true_FD001.png)

![Interval coverage vs target, FD001](results/figures/coverage_FD001.png)

![Conditional coverage by RUL, FD001](results/figures/conditional_FD001.png)

The same three figures exist for FD003 in `results/figures/`.

## Limitations

- **Small calibration set.** 20 engines give a coarse conformal quantile
  (the 90% level is the 19th of 20 residuals). Seed-to-seed coverage varies
  a lot; the marginal guarantee holds over calibration draws, not for every
  split. A larger calibration set (more engines or multiple cuts per engine)
  would stabilise it, at the cost of fewer training engines or correlated
  calibration scores.
- **Approximate exchangeability.** Calibration engines come from the
  training file and are artificially truncated at 50–95% of life; official
  test engines come from a separate NASA simulation and their truncation
  process is not documented in the files. Their error distributions differ
  (worse at mid/high RUL), which explains the FD001 under-coverage.
- **Constant-width intervals are not locally adaptive.** Errors are much
  smaller near failure. The 2-bin Mondrian variant is a crude fix limited
  by calibration size; a conditional conformal method (e.g. CQR) or more
  calibration engines would be needed for uniformly valid local coverage.
- **Only FD001 and FD003.** FD002/FD004 have six operating conditions and
  would need condition-aware normalisation; they are not evaluated here.
- **Simulated data.** C-MAPSS is a simulator, not fleet data. Nothing here
  is validated for real maintenance decisions or safety-critical use.
- **Protocol choices.** RUL cap 125, window 30, truncation range 50–95%, a
  single truncation point per holdout engine, and fixed hyperparameters are
  design choices; no test-set tuning or feature ablation was performed.
- **Data access.** The official NASA download link was broken at the time of
  the run; the mirror's files were checksum-pinned, but a future official
  re-release could differ in packaging.

## Repository layout

```
src/data.py          C-MAPSS loading, RUL labels, engine-level splits
src/features.py      constant-sensor filtering, trailing-window statistics
src/models.py        Ridge pipeline and LightGBM factory
src/conformal.py     split conformal, Mondrian bins, intervals
src/metrics.py       RMSE, MAE, R², NASA score, coverage, width
src/train.py         training CLI (all datasets and seeds)
src/evaluate.py      evaluation CLI, results JSON/CSV, figures
scripts/download_data.py  checksum-pinned data download
configs/all.yaml     full experiment
configs/ci.yaml      tiny synthetic config for tests
tests/               unit tests + synthetic end-to-end test
results/             metrics and figures from the real run (committed)
```

## License

MIT for the code; see [LICENSE](LICENSE). The NASA C-MAPSS data is not
covered by this licence and is not included in the repository.
