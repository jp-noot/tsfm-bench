# tsfm-bench

A small, CPU-friendly benchmark bench for **time series foundation models** on industrial data.
It compares **Timestral**, **Chronos-2** and **Granite PatchTST-FM** on zero-shot accuracy,
calibration and compute cost, and includes a remaining-useful-life (RUL) pipeline on NASA C-MAPSS.
Fine-tuning and embedding-based approaches were first explored in separate notebooks (see the roadmap) and are being ported here.

## Goal

Industrial time series (equipment sensors, degradation data) are usually forecast with models trained
per asset. Time series foundation models promise good forecasts **zero-shot**, i.e. without training.
This project checks whether that holds on industrial data, on a laptop without GPU:

1. **Evaluate zero-shot**: accuracy (MASE), probabilistic quality (CRPS), calibration (80% interval
   coverage) and CPU cost, with one common protocol for all models.
2. **Use them for prognostics**: turn forecasts into a remaining useful life (RUL) and compare with a
   supervised baseline.
3. **Fine-tune** on a given industrial dataset and measure the gain over zero-shot (Chronos-2 first,
   as it is the only one with a documented fine-tuning API).

Public data first (NASA C-MAPSS); the same pipeline is meant to run on private data kept locally.

## Roadmap

| Step | Status |
|---|---|
| Common interface, metrics, runner, report, seasonal naive baseline | done, tested |
| Adapters: Chronos-2, Timestral, Granite PatchTST-FM (CPU) | done |
| C-MAPSS zero-shot comparison (FD001, with / without covariates) | done, see below |
| RUL via health indicator + forecast + threshold | first version, weak (see below) |
| Confidence intervals (bootstrap over engines), per-engine breakdown | done (`scripts/make_ci.py`) |
| RUL from foundation-model embeddings + regression head (explored in notebooks on C-MAPSS FD001–FD004) | explored, to be ported into `src/` |
| RUL with censored engines (ordinal, Tobit, discrete-hazard heads) | explored in notebooks, out of scope for the bench |
| Better forecast-based RUL: HI chosen on a validation split of training engines | todo |
| NASA Li-ion battery capacity forecasting and RUL, classical protocol | done, see below (7 cells for RUL, 10 for capacity forecasting) |
| Battery degradation laws (linear, exponential, double exponential, power) | done, see below |
| Hybrid law + foundation model on the residual | done; helps over the models alone, small and uneven gain over the law alone |
| NASA Randomized Battery Usage (sets 1-7, 20 cells) | done, see below |
| C-MAPSS FD002-FD004 (RUL), FEMTO bearings (forecasting) | done, see "More datasets" |
| FEMTO bearings and the SRU virtual-sensor dataset | explored in notebooks, to be ported |
| IND-Eval datasets, multivariate targets | todo |
| CPU profiling (latency, memory) | todo (stub) |
| Fine-tuning of Chronos-2 (full and LoRA), including few-shot data sizes | explored in a notebook on public benchmark series; not yet on C-MAPSS or the bench tasks |

> Early-stage personal research project: results are a first exploration, not a definitive ranking
> (see [Limitations](#limitations)).

## Design

- **One interface for all models** (`src/tsfm_bench/models/base.py`): `predict(batch, horizon, quantile_levels)`
  returns an `(H, Q)` array of quantile forecasts per series. Adapters live in `src/tsfm_bench/models/`.
- **Task = dataset + horizon + context + number of rolling windows**, described in YAML (`configs/`).
- **Runner** applies a model to a task and writes metrics to `results/metrics/` and forecasts to
  `results/forecasts/` (git-ignored).
- **Report** normalises each score by the seasonal naive baseline per task, then aggregates with
  geometric means.

### Metrics

| Metric | Definition |
|---|---|
| MASE | on the median forecast; scale = in-sample seasonal naive error |
| CRPS (approx.) | weighted quantile loss on 9 deciles (0.1 … 0.9) |
| 80% coverage | empirical coverage of the [q0.1, q0.9] interval (calibration) |

Aggregation follows the GIFT-Eval / IND-Eval convention: geometric mean of ratios to the seasonal
naive, either over all tasks or per dataset then across datasets.

## Repository layout

```
configs/    datasets, tasks and model YAML files
data/       raw/ and processed/ (git-ignored, see "Data")
papers/     links to reference papers (PDFs are git-ignored)
results/    metrics/, ci/, per_series/, rul/ (small, versioned); forecasts/ (git-ignored)
scripts/    command-line entry points
src/        the `tsfm_bench` package
tests/      unit and end-to-end tests (no model download needed)
```

## Installation (conda, CPU only)

```bash
conda env create -f environment.yml
conda activate tsfm-bench
pytest
```

A single environment serves the three models (Python 3.12, PyTorch 2.11 CPU). Model weights are
downloaded from Hugging Face on first use.

## Quick start (synthetic data, no model download)

```bash
python scripts/make_synthetic_example.py
python scripts/run_eval.py --model configs/models/seasonal_naive.yaml --task configs/tasks/example.yaml
python scripts/make_report.py
```

## Data

- **Common format**: "long" parquet (`item_id`, `timestamp`, `target`, covariate columns), described by a
  YAML file in `configs/datasets/`.
- **NASA C-MAPSS** (public): download it from the
  [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
  (also listed on the [PHM Society mirror](https://data.phmsociety.org/nasa/); direct downloads were
  unavailable at the time of writing, NASA asks to email the maintainers named on its page)
  and place `train_FD00X.txt`, `test_FD00X.txt` and `RUL_FD00X.txt` in `data/raw/CMAPSS/`, then:
  ```bash
  python scripts/prepare_cmapss.py --subset FD001
  ```
- **Your own data** (proprietary / confidential): keep it under `data/` only, which is git-ignored, and
  describe it with a dataset YAML. Do not commit it and do not send it to external services.

## Results: zero-shot forecasting on C-MAPSS FD001

Setup: target = sensor `s11`, horizon 30 cycles, context ≤ 512, the last 2 disjoint windows of each of the
100 test engines (200 windows), CPU only (Ryzen 7 4750U, 16 threads). "With covariates" = the other sensors
and the operating settings are given as *past* covariates. Everything is **zero-shot**: no model is trained
or fine-tuned. Brackets are 95% bootstrap intervals obtained by resampling **engines** (the two windows of an
engine are not independent).

| Model | Covariates | MASE | MASE / seasonal naive | 80% coverage (target 80%) | Time |
|---|---|---|---|---|---|
| Chronos-2 (120M) | yes | 0.98 [0.94, 1.02] | 0.62 [0.59, 0.66] | 70% [68, 72] | 58 s |
| Timestral-123M | yes | 0.99 [0.95, 1.04] | 0.63 [0.60, 0.67] | 77% [75, 79] | 196 s |
| Granite PatchTST-FM r2 | no (not supported) | 1.21 [1.16, 1.27] | 0.78 [0.73, 0.82] | 63% [61, 65] | 39 s |
| Chronos-2 (120M) | no | 1.31 [1.26, 1.37] | 0.84 [0.80, 0.88] | 62% [60, 64] | 4 s |
| Timestral-123M | no | 1.33 [1.28, 1.39] | 0.85 [0.81, 0.90] | 60% [58, 63] | 6 s |
| Seasonal naive | no | 1.56 [1.48, 1.65] | 1 | 59% [55, 62] | — |

What the data supports, and what it does not:

- **Covariates are what matters.** Chronos-2 and Timestral improve from MASE ≈ 1.3 to ≈ 1.0 when given the
  other sensors. Granite cannot use them.
- **With covariates, Chronos-2 and Timestral cannot be separated.** The paired MASE difference is
  −0.016 [−0.034, +0.002]; each is the best model on about half of the engines (48 vs 50).
- **Without covariates, Granite is the best model** (best on 83 of 100 engines); Chronos-2 is slightly but
  significantly better than Timestral (−0.023 [−0.038, −0.007]).
- **All models are under-covered**: their 80% intervals contain the truth 60–77% of the time, i.e. they are
  over-confident. Timestral is the best calibrated here.
- Caveats: one sensor, one subset, end-of-life windows only, and CPU timings from a single run.

Reproduce (needs the model weights, downloaded on first use; about 6 minutes for the four models on CPU):

```bash
for m in seasonal_naive chronos2 granite_patchtst_fm timestral; do
  python scripts/run_eval.py --model configs/models/$m.yaml \
      --task configs/tasks/cmapss_fd001_h30.yaml configs/tasks/cmapss_fd001_nocov_h30.yaml
done
python scripts/make_report.py                       # point estimates
python scripts/make_ci.py --task configs/tasks/cmapss_fd001_h30.yaml --compare chronos2 timestral
python scripts/make_ci.py --task configs/tasks/cmapss_fd001_nocov_h30.yaml --compare chronos2 timestral
```

`make_ci.py` recomputes per-window scores from the saved forecasts (no model re-run) and writes
`results/ci/` (confidence intervals) and `results/per_series/` (per-engine MASE of each model).

## RUL prediction on C-MAPSS

Foundation models forecast values, not a RUL. The bridge (`src/tsfm_bench/rul.py`): fit a linear health
indicator (HI) on training engines, forecast the HI over 200 cycles, and take as RUL the first step at which
the forecast crosses the failure threshold.

```bash
python scripts/run_rul.py --baseline gbm --subset FD001
python scripts/run_rul.py --model configs/models/chronos2.yaml --subset FD001
```

FD001, 100 test engines, RMSE with true and predicted RUL both capped at 125; brackets are 95% bootstrap
intervals over engines, and the last column is the paired difference to the gradient boosting baseline
(`python scripts/make_rul_ci.py`):

| Model | RMSE | Difference to gradient boosting |
|---|---|---|
| Gradient boosting (supervised) | 15.5 [12.8, 17.9] | — |
| Granite PatchTST-FM | 32.8 [27.7, 37.4] | +17.3 [+11.9, +22.5] |
| Chronos-2 (120M) | 34.0 [29.1, 38.6] | +18.6 [+13.3, +23.5] |
| Timestral-123M | 40.1 [34.2, 45.7] | +24.7 [+18.4, +30.8] |
| Constant (mean training RUL) | 41.9 [37.4, 46.4] | +26.5 [+20.7, +32.6] |

All foundation models are significantly worse than the supervised baseline, and Timestral is not
significantly better than the constant. The foundation models rank engines reasonably (correlation ≈ 0.83)
but overestimate the RUL (cautious HI extrapolation, narrow intervals). The baseline is trained on the
labelled run-to-failure data, whereas the foundation models only extrapolate a health indicator, so the
comparison is not like for like. Only FD001 and FD003 (single operating condition) are supported.

## Results: NASA Li-ion batteries (capacity forecasting and RUL)

Data: the NASA PCoE *Li-ion Battery Aging* cells, read from a Kaggle conversion
(`patrickfleith/nasa-battery-dataset`; NASA's page gives no licence, so nothing is redistributed). One series
per cell = the discharge capacity (Ah) at each discharge cycle, prepared with `scripts/prepare_battery.py`.
Only **7 cells** are usable: B0005, B0006, B0007, B0018 (24 °C) and B0042–B0044 (22 °C, after removing an
invalid block of ~47 cycles with capacity ≈ 0.07 Ah). The 4 °C cells B0046–B0048 are added only in the
extended forecasting set below; the other cells are discarded (25–47 cycles, corrupted start or already under 1.4 Ah). End of life = first cycle at or below 1.4 Ah
(NASA's criterion for a 2 Ah cell); B0007 never gets there, so it is excluded from the RUL task.

**Capacity forecasting, zero-shot** (horizon 10 cycles, last 40 cycles of each cell in 4 windows, 28 windows;
brackets: 95% bootstrap over the 7 cells; `scripts/make_ci.py --task configs/tasks/battery_nasa_h10.yaml`):

| Model | MASE | MASE / seasonal naive | 80% coverage |
|---|---|---|---|
| Timestral-123M | 1.81 [1.28, 2.32] | 0.67 [0.58, 0.79] | 84% [75, 91] |
| Chronos-2 (120M) | 2.28 [1.77, 2.80] | 0.85 [0.73, 1.08] | 79% [74, 83] |
| Granite PatchTST-FM r2 | 2.34 [1.48, 3.25] | 0.87 [0.77, 0.95] | 70% [62, 78] |
| Seasonal naive | 2.69 [1.72, 3.70] | 1 | 27% [18, 37] |

Timestral has the lowest MASE on all 7 cells (paired difference to Chronos-2: −0.47 [−0.63, −0.31]).
MASE is above 1 for every model because the capacity has regeneration jumps that the in-sample one-step scale
does not reflect.

**Extended set (10 cells).** Adding the 4 °C cells B0046–B0048 (72 cycles each; they cross 1.4 Ah at cycle 10–17,
so they are used for capacity forecasting only, not RUL) gives `configs/tasks/battery_nasa_ext_h10.yaml`
(40 windows, `scripts/prepare_battery.py` writes both parquet files):

| Model | MASE | MASE / seasonal naive |
|---|---|---|
| Timestral-123M | 1.89 [1.50, 2.28] | 0.79 [0.65, 1.00] |
| Granite PatchTST-FM r2 | 2.20 [1.59, 2.88] | 0.92 [0.83, 1.02] |
| Chronos-2 (120M) | 2.30 [1.92, 2.68] | 0.97 [0.81, 1.21] |
| Seasonal naive | 2.38 [1.66, 3.15] | 1 |
| Timestral + prior slope (hybrid) | 1.93 [1.57, 2.24] | 0.81 [0.64, 1.07] |

Timestral stays first, but the picture changes: the paired difference Chronos-2 − Timestral is +0.41
[+0.28, +0.54], and on the three 4 °C cells **the seasonal naive (last value) beats every foundation model**
(MASE 1.57–1.81 against 1.78–2.98). These cells have a fast initial drop followed by a plateau with regeneration
jumps, a regime that is probably very different from the 24 °C cells. The hybrids do no better than the models
alone here either (prior slope: Timestral 1.93, Chronos-2 2.07, Granite 2.03). With 10 cells, the ranking of
Chronos-2 vs naive and Granite vs naive is still not separable.

### NASA Randomized Battery Usage (random walk, RW9–RW12)

A second battery set (`scripts/prepare_battery_rw.py`, manual download of the NASA `.mat` files, not
redistributed): four 18650 cells cycled with random currents (−4.5 … 4.5 A, 5-minute steps). Every 1500 random
steps a 2 A reference discharge measures the capacity (integral of the current), which gives one series of
76–80 points per cell, from 2.1 Ah down to 0.75–1.1 Ah. The time axis is the index of the reference discharge,
so it is **not comparable** with the cycle count of the previous set (the two sets are kept separate). The
cells fall below 1.4 Ah after 23–26 measurements (58 for RW12).

Capacity forecasting (horizon 5, 16 windows, 4 cells; `configs/tasks/battery_rw_h5.yaml`), MASE: seasonal naive
2.50, Chronos-2 2.18, Granite 2.12, Timestral 2.07 (ratio to naive 0.83 [0.72, 0.95]); hybrids with a law or a
prior slope help here, e.g. Chronos-2 + prior slope 1.61 (ratio 0.64 [0.47, 0.76]; the prior uses the other cell at the same measured temperature, 35 °C for RW9/RW10 and 25 °C for RW11/RW12), but with 4 cells none of the
paired differences between a hybrid and its base model is established.

RUL (4 cells × 3 origins = 12 predictions, cap 60, RMSE in measurements, reference = straight line fitted on the
last 20 points): linear 4.5 [1.5, 7.3], Timestral + linear 3.7, Chronos-2 + linear 3.9, Granite + linear 4.4,
the prior-slope hybrids 3.7 (Granite) to 9.2 (Chronos-2), Timestral alone 11.1, Chronos-2 alone 21.8, Granite alone 32.8, mean life 13.4.
Same reading as for the first set: the models alone are clearly worse than the line (exact test, 4 cells, the
smallest possible p is 0.125: Chronos-2, Granite and mean life are worse on 4/4 cells), and the
hybrids are **not distinguishable** from the straight line alone (p 0.6–1.0). Here the degradation is almost
linear over the forecast range, so a line is already hard to beat.

What the other signals show (current, temperature, throughput between two reference discharges, extracted
for exploration only, not used by the models): the mean cell temperature differs between cells (about 35 °C for
RW9/RW10, 26 °C for RW11/RW12), and the cumulative discharged charge at end of life is about 900 Ah for three
cells (RW12: 1440 Ah). The throughput is almost proportional to the measurement index, so using it as the
abscissa of the degradation law would change little here.

**RUL** (`scripts/run_battery_rul.py`, then `scripts/make_rul_ci.py --subset BATTERY --reference mean_life --cap 0`):
6 cells × 3 forecast origins (50%, 70%, 85% of the life) = 18 predictions; the RUL is the number of cycles
until the forecast median capacity crosses 1.4 Ah (capped at 150). `mean_life` is the mean end-of-life cycle of
the *other* cells minus the current cycle; `linear` extrapolates a line fitted on the last 20 cycles.
Brackets resample the 6 cells.

| Method | RMSE | MAE | Difference to `mean_life` (RMSE) |
|---|---|---|---|
| mean_life (supervised constant) | 31.3 [25.7, 35.8] | 29.8 | — |
| Timestral-123M | 43.7 [9.7, 64.3] | 23.0 | +12.4 [−21.3, +31.3] |
| linear extrapolation | 51.9 [28.9, 68.1] | 30.6 | +20.6 [−5.5, +39.2] |
| Chronos-2 (120M) | 54.7 [32.4, 69.9] | 35.6 | +23.4 [+2.5, +37.6] |
| Granite PatchTST-FM r2 | 89.8 [65.1, 111.8] | 69.4 | +58.5 [+32.3, +83.5] |

Reading: with 6 cells nothing is firmly established. Granite and Chronos-2 are significantly worse than the
simple constant; Timestral has the lowest median-like error (MAE 23) but a few large misses (B0042, B0044,
where the forecast is far too late) that dominate its RMSE, so it cannot be separated from the constant.
Whether Timestral's good capacity forecasts come from pre-training on similar public data is unknown.

### NASA Randomized Battery Usage, all sets (RW1–RW20)

The seven NASA random-usage sets (28 cells, manual download) are read with
`scripts/prepare_battery_rw.py --set all --mat-dir data_extra`. RW21–RW28 (40 °C) have only 10–14 reference
discharges and no end of life: dropped. That leaves **20 cells for forecasting** (19–80 points each) and **17 for
RUL** (RW17–RW19 cross 1.4 Ah at their 2nd–3rd measurement, so they are not used for RUL). The temperature column is
the median of the valid temperature samples (one cell has 73% of its samples at a saturated −4095), rounded to 5 °C.
Protocols differ between sets (charge and discharge both random, random discharge only, skewed current
distributions), and the time axis is again the index of the reference discharge.

Capacity forecasting (horizon 3, 60 windows, 20 cells, MASE, ratio to the seasonal naive in brackets):
Chronos-2 1.26 (1.00), Timestral 1.24 (0.98), Granite 1.28 (1.01), seasonal naive 1.27: **the three models alone are
indistinguishable from "repeat the last value"**. With a law or a prior slope some hybrids do better: Timestral +
prior slope 1.08 (0.85 [0.74, 0.94]), Granite + linear 1.11 (0.88 [0.77, 1.00]), Granite + exponential 1.13
(0.89 [0.80, 0.98]). Paired differences to the model alone: Timestral + prior −0.16 [−0.29, −0.06], Granite + linear
−0.17 [−0.31, −0.05], Granite + exponential −0.16 [−0.31, −0.00]; the five others tested (Chronos-2 and the rest of
Timestral/Granite hybrids) are not separable from zero. These are 8 comparisons chosen after the fact, without
multiple-comparison correction: read the three significant ones as suggestive.

RUL (17 cells × 3 origins = 51 predictions, cap 60, reference = line on the last 20 points, RMSE in measurements):
line 3.5 [2.2, 4.6], Timestral + prior 2.8 (difference −0.67 [−1.36, −0.13]), Timestral + linear 3.0 (−0.46
[−0.76, −0.14]), Chronos-2 + linear 3.0 (−0.47 [−0.72, −0.12]), Granite + linear 3.4 (not different), Chronos-2 + prior
5.0 and Granite + prior 6.1 (worse than the line), mean life 9.3, models alone 23.9 (Timestral), 32.5 (Chronos-2),
41.5 (Granite). Per-cell exact test on the MAE: Timestral + linear better than the line on 9/17 cells (p = 0.018),
Timestral + prior 11/17 (p = 0.049), Chronos-2 + linear 9/17 (p = 0.095). So with 17 cells a hybrid does beat the
straight line, but by about **half a measurement of MAE** (2.4 → 1.9–2.0): consistent with the earlier reading
(the line carries most of the information), now with enough cells to see the small remaining gain.

## Battery degradation laws (first step towards hybrids)

`src/tsfm_bench/degradation.py` fits four empirical capacity-fade laws per cell (linear, exponential,
double exponential, power); `scripts/fit_degradation_laws.py` evaluates them like the models (laws fitted only
on the cycles seen so far, then extrapolated) and `scripts/plot_degradation.py` draws
`results/degradation/fits.png` and `extrapolation.png`.

| RUL method (6 cells, 18 predictions) | RMSE | Difference to `mean_life` |
|---|---|---|
| law: linear (fit on all cycles seen) | 23.4 [6.9, 35.4] | −7.9 [−23.4, +1.8] |
| law: exponential | 26.4 [7.0, 39.7] | −4.9 [−23.6, +6.2] |
| law: power | 27.9 [13.6, 42.0] | −3.4 [−19.5, +12.5] |
| mean_life (supervised constant) | 31.3 [25.7, 35.8] | — |
| Timestral-123M | 43.7 [9.7, 64.3] | +12.4 [−21.3, +31.3] |
| law: double exponential | 53.9 [32.9, 68.9] | +22.6 [+0.3, +39.1] |

Capacity MASE on the 28 forecasting windows (point forecasts, so no calibration): exponential 2.90,
double exponential 3.13, linear 3.65, power 3.83, versus 1.81 for Timestral and 2.28 for Chronos-2.

Reading: over the whole remaining life, a plain line or exponential is at least as good as the foundation
models, while at a 10-cycle horizon the models win because they follow the short-term wiggles (capacity
regeneration) that the laws ignore. This complementarity motivates the hybrids to test next (model the
residual of a law, use the law as a covariate, or learn the law's parameters from other cells).
None of the RUL differences is statistically established with 6 cells. For B0042–B0044 the series has a small
jump where the invalid block was removed, which penalises every method on these cells.

## Hybrid: degradation law + foundation model (residual)

`src/tsfm_bench/models/law_residual.py` (registered as `law_residual`, configs `configs/models/hybrid_*.yaml`):
fit a law on the cycles seen so far, let a foundation model forecast the **residual**, add the extrapolated law
back. Only the history of the cell itself is used (no other cell, so no leakage between cells). In
`run_battery_rul.py`, hybrids are named `<model>+<law>` (e.g. `timestral+linear`).

RUL (same 18 predictions as above; brackets resample the 6 cells):

| Method | RMSE | Difference to the linear law alone |
|---|---|---|
| Timestral + linear law | **17.9** [6.7, 24.5] | −5.5 [−11.6, +0.2] |
| Granite + linear law | 20.2 [7.3, 28.7] | −3.3 [−7.2, +0.7] |
| Chronos-2 + linear law | 19.6 [7.5, 27.7] | −3.8 [−8.0, +1.0] |
| Timestral + exponential law | 21.2 [6.4, 29.9] | −2.2 [−6.7, +2.5] |
| linear law alone | 23.4 [6.9, 35.4] | — |
| mean_life (supervised constant) | 31.3 [25.7, 35.8] | +7.9 [−1.8, +23.4] |
| Timestral alone | 43.7 [9.7, 64.3] | +20.3 [−17.2, +50.0] |
| Chronos-2 alone | 54.7 [32.4, 69.9] | +31.3 [+19.9, +41.5] |
| Granite alone | 89.8 [65.1, 111.8] | +66.4 [+36.4, +91.9] |

Capacity forecasting (horizon 10, 28 windows): the hybrids are about as good as the models alone, slightly
better on average (MASE exponential law: Timestral 1.81 → 1.77, Chronos-2 2.28 → 2.11, Granite 2.34 → 1.99),
but none of these paired differences is distinguishable from zero with 7 cells (for example Timestral:
−0.04 [−0.24, +0.17]).

Reading: giving the long-term trend to a law removes the large late-bias of the foundation models on the RUL
(RMSE 44–90 → 18–24) and keeps their short-term skill. The clear and robust finding is "hybrid ≫ model alone"
for the RUL. "Hybrid vs law alone" is a small gain that is not established (intervals touch 0). Caveat: 6 cells,
18 predictions (3 per cell, not independent), and the other two hybrids (law as covariate, law parameters learned
from other cells) are not tested yet.

### Two more hybrids, and the honest reading

- **Law as a known covariate** (`<model>+cov-linear`): worse than the residual hybrid (RUL RMSE 25.8 for Chronos-2,
  35.9 for Timestral at the 150 cap); zero-shot models do not exploit the covariate well. Not recommended.
- **Trend slope learned from the other cells with the same ambient temperature** (`<model>+prior`, level fitted on
  the last 10 cycles, foundation model on the residual): RUL RMSE **8.6** (Timestral), **7.8** (Chronos-2),
  **9.2** (Granite), against 17.9–23.4 for the residual hybrids and the linear law. **But the same line without
  any foundation model already gives RMSE 10.4 (MAE 7.4)** (`prior_alone`). Against it, the foundation model
  brings −0.5 to −0.9 cycle of MAE, on 3 to 4 cells out of 6 (exact p = 0.25–0.63): **the gain comes from
  the prior slope learned on similar cells, not from the foundation model.** This prior uses the complete lives of
  the other cells (leave-one-cell-out) and works here because the cells of a given condition fade almost
  identically; it needs a comparable fleet.

Statistical power: with 6 cells the smallest possible two-sided p-value of the exact paired test
(`scripts/make_rul_ci.py` prints it) is 0.031, and only if all 6 cells agree. No hybrid-versus-law or
foundation-model-versus-prior difference reaches 0.05; "hybrid vs the foundation model alone" is the only
established gain. In addition, plain RMSE depends on the cap applied to the predicted RUL (the models alone
often predict "no crossing" = 150): with a cap of 70 the models alone fall from 44–90 to 22–32 and the
hybrid advantage over the linear law almost disappears (13.4 vs 14.0). Report caps explicitly.

## More datasets

**C-MAPSS FD002–FD004, RUL** (`scripts/run_rul.py --subset FD00X`; FD002 and FD004 have 6 operating regimes, so the
sensors are standardised per regime, see `normalize_by_condition`). RMSE with the usual cap at 125, 95% bootstrap over
engines in brackets (`scripts/make_rul_ci.py --subset FD00X --reference gbm`):

| | FD002 (259 engines) | FD003 (100) | FD004 (248) |
|---|---|---|---|
| Gradient boosting on sensor windows | 15.0 [13.4, 16.5] | 15.9 [12.7, 19.1] | 16.4 [14.4, 18.3] |
| Granite PatchTST-FM | 31.7 | 42.2 | 42.9 |
| Chronos-2 (120M) | 35.9 | 44.5 | 46.9 |
| Timestral-123M | 43.3 | 48.7 | 52.3 |
| Constant (mean RUL) | 44.9 | 43.7 | 45.6 |

On every subset all three models are significantly worse than gradient boosting (the interval of the difference never
includes 0). On FD003 and FD004 they are **no better than predicting a constant** (RMSE 42–52 against 44–46), and their NASA score
is far worse than gradient boosting. I did not investigate why; the health indicator (a linear combination of
sensors fitted on the training engines, then forecast and thresholded) is the first suspect, as on FD001.

**FEMTO / PRONOSTIA bearings** (`scripts/prepare_femto.py`, manual download, 17 bearings run to failure, one point
every ~50 s, target = log RMS of the horizontal vibration, covariates = vertical RMS and horizontal kurtosis; horizon
10, 51 windows, `configs/tasks/femto_h10.yaml`). MASE: seasonal naive 4.10 [3.20, 5.15], Chronos-2 4.20, Timestral
4.29, Granite 4.29; the ratio to the naive is 1.03–1.05 with intervals around 1 (paired Chronos-2 − Timestral
−0.09 [−0.29, +0.13]). The series are very jumpy; **no model beats "repeat the last value"** and the 80% intervals cover
only 56–61%.

**FEMTO, RUL** (`scripts/run_femto_rul.py`, `scripts/femto_peaks.py`). The PHM 2012 failure rule (horizontal
amplitude above 20 g) cannot define the failure time here: 7 of the 17 bearings never exceed 20 g (maxima of
6.7–19.3 g) and Bearing1_3 exceeds it at 74% of its record. The truth is therefore the time left until the **end of the
recording** (the challenge's own convention). Indicator: log RMS, failure level of a held-out bearing = median of the
last values of the 16 others, origins at 50/70/85% of each record (17 bearings × 3 = 51 predictions, RMSE in points
of 50 s, median true RUL 71, max 281):

| Method | RMSE | MAE |
|---|---|---|
| Constant (mean RUL of the other bearings) | 74 [63, 85] | 60 |
| Mean record length of the other bearings minus the current point | 155 [130, 179] | 139 |
| Line on the last 20 points, crossing the level | 197 [172, 221] | 177 |
| Chronos-2 | 199 [174, 223] | 180 |
| Timestral | 208 [180, 231] | 190 |
| Granite PatchTST-FM | 213 [189, 235] | 199 |

**Every forecast-based method is worse than a constant** (the exact per-bearing test gives p ≤ 0.001 in every case, with
the model worse on nearly all bearings). The cause is visible in the predictions: 40–45 of the 51 foundation-model
predictions never reach the failure level and fall back to the 300-point horizon (33/51 for the line). The final
vibration level differs a lot from one bearing to another (peaks from 4 to 48 g), so a single level shared by all
bearings is a poor failure criterion; I did not try to tune it, since that would have to be done without the test
bearings.

A **relative level** (`--level relative`: the healthy level of the bearing, taken on its first 15% of points, plus the
median rise observed on the other bearings) does not change the picture: RMSE 198 (line), 206 (Timestral), 209
(Granite) against 74 for the constant, and 42-45 of 51 foundation-model predictions still never cross the level
(35/51 for the line). The median forecast of these models stays close to persistence, so a level above the current
value is rarely reached within 300 points; I did not plot the forecast paths to confirm it. "Forecast, then cross a
threshold" is a poor bridge to the RUL on this indicator, whatever the level; next candidates are an ordinal head
(P(RUL <= h) on embeddings, as in the notebooks) and an onset detector.

**FEMTO, RUL with an ordinal head on embeddings** (`src/tsfm_bench/heads.py`, `scripts/run_femto_or.py`): the idea of
DAST-OR (PHME 2024): the head predicts P(RUL <= h) for 30 horizons from the frozen Chronos-2 (small) embedding of the
snapshot at the forecast origin, with a masked cross-entropy (so that censored units could be used), leave-one-bearing-out,
same 51 origins; errors in seconds. Truth median 3600 s.

| Method | RMSE (s) | difference to the constant (s) |
|---|---|---|
| Constant | 3715 [3166, 4256] | 0 |
| Ordinal head, mean-pooled embedding | 4779 [3602, 5805] | +620 [-104, +2156] |
| Ordinal head, last-token embedding | 4868 [3739, 6005] | +968 [-23, +2361] |
| Ridge on the RUL, mean-pooled | 4749 | +781 |
| Forecast then threshold (all models and the line, previous tables, 50 s per point) | about 9900-10700 | |

The embedding heads are about **twice as good as forecast-then-threshold** (a RUL of 4800 s against about 10000 s), but they
are not better than the constant: the difference is not separable from zero with 17 bearings, and the ordinal head is not
better than a plain ridge here. No variant was tuned on the evaluation bearings (default head: 300 steps, weight decay 1e-3,
3 seeds averaged; the two poolings are both reported). All bearings are run to failure here, so the censoring capability of
the head is not used on this data set.

**Batteries, ordinal head with real right-censoring** (`scripts/run_battery_or.py`): the same head on the Chronos-2 (small)
embedding of the capacity prefix, leave-one-cell-out on the 17 RW cells of the RUL table above (51 predictions, RUL cap 60,
same cells, origins and truth as the line). Eight more cells (RW21-RW28, 10-14 reference discharges, about 45 C) never
go below 1.4 Ah: they enter the training **only** as right-censored units, which the masked loss can use and a regression
cannot. RMSE, difference to the line, 95% interval over cells:

| Method | RMSE | vs line |
|---|---|---|
| Line (last 20 points) | 3.51 [2.21, 4.61] | |
| Timestral + prior (best hybrid) | 2.84 | -0.67 [-1.36, -0.13] |
| Ordinal head, embedding, uncensored cells only | 3.41 | -0.10 [-0.96, +0.90] |
| Ordinal head, embedding, + 8 censored cells | 3.74 | +0.23 [-0.81, +1.15] |
| Ridge, embedding | 3.95 | +0.43 [-0.83, +1.81] |
| Ordinal head, 3 hand-made features (q, q/q1, slope) | 6.05 | +2.54 [+0.73, +4.44] |
| mean life of the other cells | 9.75 | +6.24 |

Reading: the head on the embedding **matches the line, it does not beat it** (7/17 cells better, p = 0.48), and it is much
better than the same head on three hand-made features, so the embedding does carry information about the degradation stage.
**Adding the censored cells did not help** (+0.3 RMSE, within the noise). Two reasons not to conclude that censoring is
useless: the censored cells are at 45 C whereas the evaluation cells are at 25-35 C (censoring depends on the temperature,
so it is not independent of the lifetime, as in the course notebook 30), and these cells are short (10-14 points) and still
far from the end of life, so they only say "RUL > a few points". The hybrid with a prior slope remains the best method here.

**Richer slope priors (Timestral, RW1-RW20).** `LawPriorResidual` now takes a `shape` and a `rate`: shape `linear` or `sqrt`
(C = level + k (sqrt(x+1) - sqrt(x0+1)), the diffusion-limited SEI-growth shape), rate `class` (mean over the cells of the same
temperature class, the original prior), `arrhenius` (log|k| = a + b/T fitted over ALL other cells, so it interpolates between
temperature classes) or `reg` (ridge of k on 1/T and the initial capacity). Same 17 cells, cap 60, same protocol as above.

| Prior | RUL RMSE | vs line [95% CI] | forecasting MASE (h3) |
|---|---|---|---|
| linear, class (original) | 2.84 | -0.67 [-1.36, -0.13] | 1.077 |
| linear, Arrhenius | 3.15 | -0.36 [-1.19, +0.46] | 1.076 |
| linear, regression (1/T, C0) | 4.40 | +0.89 [-0.90, +2.51] | 1.099 |
| sqrt, class | 6.96 | +3.45 [+0.61, +6.23] | 1.083 |
| sqrt, Arrhenius | 5.43 | +1.92 [+0.07, +3.67] | 1.097 |
| sqrt, regression | 5.64 | +2.13 [+0.74, +3.49] | 1.092 |

Nothing beats the original prior, and the gap to it is not claimed to be significant for the linear variants. For forecasting
(3 steps) all priors are equivalent (1.08-1.10). For the RUL, the **sqrt shape is clearly worse** (bias about +3.5 cycles):
it decelerates, while the capacity of these cells fades at a constant or accelerating rate over the observed range (the
knee), so it predicts the end of life too late. Arrhenius is as good as the class mean within the noise, which is
expected with only three temperature classes (25, 30, 35 C); its interest would be on a wider temperature range. The
regression on (1/T, C0) overfits with 16 training cells. These variants were all run once, with no tuning on the evaluation cells.

### SRU (sulfur recovery unit): forecasting with covariates

`scripts/prepare_sru.py`, `configs/{datasets,tasks}/sru_*`. Fortuna et al. soft-sensor data (OpenML 23515, manual copy in
`data_extra/sru.csv`, not redistributed): 5 gas / air flows `a1-a5`, outputs `y1` (H2S) and `y2` (SO2), 10,081 steps from a
single unit. The long series is cut into **20 consecutive blocks of 504 steps**, so the cluster bootstrap is a block bootstrap
(steps are autocorrelated); each block contributes its last 3 windows of horizon 12 (60 windows). This is **forecasting**,
not the instantaneous soft sensor of the course notebook 22. Three settings: `nocov`; `past` (a1-a5 known up to the origin:
what a real forecaster has); `known` (a1-a5 also known over the horizon: the soft-sensor setting, an upper bound for a
forecaster). Chronos-2 and Timestral use the covariates, Granite ignores them. `ridge_lags` is a classical baseline fitted on
the 500-step context only (direct ridge on 12 lags of y and of the inputs, alpha chosen on the last quarter of the context).
MASE ratio to persistence, 95% interval over the 20 blocks:

| | y1 nocov | y1 past | y1 known | y2 nocov | y2 past | y2 known |
|---|---|---|---|---|---|---|
| Chronos-2 | 0.84 [0.79, 0.87] | 0.83 [0.77, 0.86] | 0.83 [0.58, 0.96] | 0.79 [0.67, 0.92] | 0.77 [0.64, 0.91] | 0.59 [0.47, 0.72] |
| Timestral | 0.88 [0.80, 0.91] | 0.88 [0.78, 0.92] | 0.79 [0.58, 0.89] | 0.81 [0.69, 0.92] | 0.73 [0.60, 0.85] | 0.53 [0.39, 0.67] |
| Granite (no covariates) | 0.84 [0.78, 0.86] | = | = | 0.76 [0.62, 0.89] | = | = |
| Ridge on lags | 1.00 [0.91, 1.05] | 1.26 [0.99, 1.38] | 1.10 [0.76, 1.25] | 0.85 [0.64, 1.05] | 1.24 [0.69, 1.97] | 0.78 [0.46, 1.22] |

Persistence MASE is large (7-8) because the in-sample one-step differences are tiny (the signal is noisy and slow).
- All three foundation models beat persistence everywhere (ratio 0.5-0.9), and are indistinguishable from each other without
  covariates.
- **Past covariates barely help** (paired MASE change for y2: Chronos-2 -0.19 [-0.48, +0.09], Timestral -0.57 [-1.26, -0.08];
  y1: not separable from 0 for both): the delays are short relative to what the inputs can say about the *future* of y.
- **Known future inputs help a lot on y2** (Chronos-2 -1.41 [-2.33, -0.58], Timestral -1.94 [-3.05, -1.05]) and moderately on
  y1 (Timestral -0.71 [-1.32, -0.02], Chronos-2 not separable). On y2 known, Timestral beats Chronos-2 (paired difference
  +0.43 [+0.05, +0.77] in favour of Timestral). It is the soft-sensor information, not a forecast one would have in operation.
- The ridge on 500 steps of context is a weak baseline (overfits with the covariates); it says nothing about the supervised
  ridge trained on the whole record of notebook 22 (R2 0.61 / 0.81), which uses 8,000 more training steps. No model here was
  tuned on the test windows. One unit only: no conclusion on other units or other operating periods.

**SRU, virtual sensor vs forecasting with known inputs, on the same steps** (`scripts/run_sru_softsensor.py`,
`results/ci/sru_softsensor.csv`). Protocol of the course notebook 22 (windows of 30 steps of a1-a5, split 6000 / 2000 / 2052,
cached Chronos-2-small embeddings, alpha chosen on the validation block; its numbers are reproduced). The forecasters are
evaluated on the same 2,052 test steps, cut into 171 windows of 12 steps with 512 steps of context. Zero-shot, no training on
this unit. **They are not like-for-like**: the virtual sensor never sees past y but is trained on 8,000 steps; the forecasters
see y up to 12 steps before the step, plus the true inputs. RMSE [95% block bootstrap, blocks of 96 steps], R2, and the paired
difference to the best supervised method (ridge on the flattened window):

| | y1 RMSE | R2 | vs ridge window | y2 RMSE | R2 | vs ridge window |
|---|---|---|---|---|---|---|
| Ridge, flattened window (soft sensor) | 0.0348 [0.025, 0.044] | 0.61 | | 0.0250 [0.022, 0.028] | 0.81 | |
| Ridge, Chronos-2 embedding (last token) | 0.0407 | 0.47 | +0.0059 [-0.0000, +0.0120] | 0.0328 | 0.67 | +0.0078 [+0.0050, +0.0105] |
| GBM, flattened window | 0.0430 | 0.41 | +0.0082 [+0.0028, +0.0128] | 0.0398 | 0.52 | +0.0148 [+0.0103, +0.0190] |
| Timestral, known inputs (zero-shot) | 0.0388 | 0.52 | +0.0040 [-0.0045, +0.0116] | 0.0262 | 0.79 | +0.0012 [-0.0029, +0.0050] |
| Chronos-2, known inputs (zero-shot) | 0.0452 | 0.35 | +0.0103 [-0.0008, +0.0205] | 0.0325 | 0.68 | +0.0075 [+0.0022, +0.0135] |
| Timestral, without inputs | 0.0539 | 0.07 | +0.0191 [+0.0047, +0.0324] | 0.0458 | 0.36 | +0.0208 [+0.0139, +0.0276] |
| Persistence (12-step) | 0.0570 | -0.04 | +0.0222 | 0.0530 | 0.15 | +0.0280 |
| Constant (train mean) | 0.0564 | -0.02 | +0.0216 | 0.0575 | 0.00 | +0.0325 |

- A zero-shot forecaster given the true inputs (Timestral) is **not separable from the best supervised soft sensor** on either
  target, and is better than the same frozen Chronos-2 embedding with a trained ridge on y2 (0.026 against 0.033). Without the
  inputs the same models are only slightly better than persistence: the information is in the inputs.
- Chronos-2 with the inputs is behind Timestral here (significantly worse than the ridge window on y2, not on y1).
- This does not make the forecaster a replacement for a soft sensor: it needs the recent y (the analyser the soft sensor is meant
  to replace) and the true inputs over the window. It shows that the input-to-output dynamics are picked up zero-shot.
- One unit, one split; the ridge window is the notebook's choice and no variant was tuned on the test steps.

## Fine-tuning: what is known

| Model | Fine-tuning |
|---|---|
| Chronos-2 | `Chronos2Pipeline.fit(...)`, modes `full` and `lora` |
| Timestral | inference-only repository, no training code |
| Granite PatchTST-FM | none documented |

## Limitations

- Univariate targets only (IND-Eval has multivariate targets: to be added).
- The probabilistic seasonal naive is defined in this project (quantiles of in-sample seasonal differences);
  it may differ from the benchmarks' reference, so normalised scores are comparable to the papers only after
  checking their protocol.
- C-MAPSS evaluation covers end-of-life windows of a single sensor (FD001); other sensors, subsets and life stages are not tested.
- The results in this repository are all zero-shot. Fine-tuning has only been tried in separate notebooks on other series, and is not yet part of the bench.
- Possible leakage between public datasets and the models' pre-training corpora is unknown
  (`leakage: unknown` in the dataset YAMLs).
- Profiling (latency, throughput, memory) is a stub.

## Licences and attributions

- Code: MIT (see `LICENSE`). It covers this repository's code only.
- **Model weights have their own licences** — check each checkpoint before any use beyond research:
  Timestral weights are "Modified MIT" (code Apache 2.0); Granite PatchTST-FM is dual-licensed
  OpenMDW 1.0 / Apache 2.0; check the Chronos-2 model cards on Hugging Face.
- **NASA C-MAPSS** data: A. Saxena and K. Goebel (2008), *Turbofan Engine Degradation Simulation Data Set*,
  NASA Ames Prognostics Data Repository. Not redistributed here.
- Reference papers are listed in [`papers/README.md`](papers/README.md).
