# Bike-Sharing Hourly Demand Forecasting

Predicting the hourly number of bike rentals for a city bike-sharing system to
support fleet planning and rebalancing decisions.

End-to-end time-series regression project featuring **leakage-safe 24-hour-ahead
lag & rolling features**, chronological cross-validation, multi-family model
benchmarking and blending, honest test-set evaluation, and an interactive
**6-page Streamlit Analytics Dashboard**.

---

## Results at a Glance (Recorded Reports)

Values below come from existing experiment reports in
[`reports/model_optimization/summary.json`](reports/model_optimization/summary.json)
and [`reports/blend_experiment/summary.json`](reports/blend_experiment/summary.json)
(35-feature pipeline with `lag_168h` and `rolling_mean_24h`, chronological 80/20 split,
`3,475` held-out test rows).

| Model | CV RMSE (`gap=24`) | Test RMSE `[95% CI]` | Test MAE | Test R² | Test MAPE | Neg. Preds (Test) |
|---|---:|---:|---:|---:|---:|---:|
| GradientBoosting (baseline `BEST_PARAMS`) | `61.67 ± 8.90` | `67.47 [64.6, 70.7]` | `43.27` | `0.906` | `44.3%` | `90` (2.6%) |
| HistGradientBoosting (tuned, poisson, `es='auto'`) | `57.79 ± 7.66` | `68.65 [65.8, 71.7]` | `43.67` | `0.903` | `37.7%` | `0` |
| HistGradientBoosting (tuned, poisson, `es=False`) | `57.98 ± 7.76` | `65.67 [62.9, 68.8]` | `42.03` | `0.911` | `36.2%` | `0` |
| **CV-Best Blend `clip>=0` (0.5, 0.1, 0.4)** | **`56.37 ± 7.51`** | **`61.81 [59.0, 65.0]`** | **`39.14`** | **`0.921`** | **`41.5%`** | **`0`** |

> **Note on MAPE:** Global MAPE is inflated by low-demand overnight hours (0–5h), where a
> difference of a few bikes yields a large percentage error. Pair MAPE with **RMSE**, **MAE**,
> **R²**, and hourly/segment diagnostics.
>
> **Note on notebook vs. report baseline:** `notebooks/01_analysis.ipynb` records the 35-feature
> baseline GBR at CV `gap=24`: `62.37` / Test RMSE `68.2` (`R²=0.904`, `MAPE=44%`); minor
> environment/library version differences explain the ~0.7 RMSE offset vs. `reports/`.

---

## Problem Statement & Data

A city bike-sharing operator needs to anticipate **how many bikes will be rented
each hour** (`cnt`) so it can position its fleet and schedule rebalancing trucks.

- **Source:** [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
- **File:** [`data/hour.csv`](data/hour.csv) — Washington D.C. Capital Bikeshare (2011–2012), **17,379 rows**, 0 nulls, 165 missing hourly timestamps handled cleanly on a continuous `freq="h"` grid.
- **Target:** `cnt` (`1`–`977` bikes/hour, mean `189.5`). `casual`, `registered`, and `instant` are strictly excluded from features.
- **Temporal Split:** Train `13,904` rows (`2011-01-01` → `2012-08-07 hr=12`, all 4 seasons) | Test `3,475` rows (`2012-08-07 hr=13` → `2012-12-31`, **excludes Summer `season=2`**).

See [`data/README.md`](data/README.md) for the full attribute schema.

---

## Feature Engineering (35 Active Features)

Implemented in [`src/features.py`](src/features.py) inside a leakage-safe scikit-learn `Pipeline`:

- **One-Hot Encoded (14 cols out):** `season`, `weathersit`, `hr_category` (`night`, `early_am`, `am_rush`, `midday`, `pm_rush`, `late_pm`).
- **Cyclical & Domain Passthrough (18 cols):** `yr`, `holiday`, `workingday`, `hr_sin`/`hr_cos`, `mnth_sin`/`mnth_cos`, `weekday_sin`/`weekday_cos`, `is_workday_rush`, `is_workday_midday`, `is_workday_am_rush`, `is_workday_pm_rush`, `temp_x_hum`, `workday_x_temp`, `temp`, `hum`, `windspeed`.
- **Standard Scaled (1 col):** `days_since_start` (captures two-year growth trend).
- **24h-Ahead Leakage-Safe Lags (2 cols, median-imputed inside pipeline):** `lag_168h` (same hour, 7 days prior) and `rolling_mean_24h` (prior 24h mean strictly shifted by ≥ 24h).

---

## Interactive Streamlit Dashboard

Run from the repository root:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard uses a **Modern Bike Mobility & Analytics** theme (Deep Navy `#102A43`, Teal `#00B894`, Warm Orange `#FFB547`, Off-white `#F4F7FA`) and includes **6 pages**:

1. **Executive Overview** — Project summary, dataset KPIs, recorded headline model metrics, monthly YoY growth, hourly day-type profiles, business insights, and artifact readiness table.
2. **Exploratory Data Analysis** — Interactive filters (Year, Season, Weather, Day Type) with Plotly charts for hourly, daily (7-day rolling), monthly, weekday/weekend, seasonal, weather, and temperature × humidity patterns.
3. **Interactive Demand Forecasting** — Scenario predictor using the exact 35-feature pipeline, strictly leakage-safe historical lag lookup (`≤ t − 24h`), training-quantile demand categories (`Low` / `Moderate` / `High` / `Peak`), full-day forecast vs. actual chart, and temperature sensitivity curve for custom dates.
4. **Model Performance Comparison** — Unified comparison of all benchmarked & blended models (CV `gap=24` vs. `gap=0`, Test RMSE with 95% bootstrap CI, fold consistency, LOFO blend weight stability, and optional live loaded-model evaluation).
5. **Residual & Error Analysis** — Actual vs. predicted, residuals vs. predicted, residual distribution, time-series window, weather error (when a model artifact is loaded), plus recorded segment diagnostics across hour, weekday/weekend/holiday, and **5-fold CV OOF seasons** (since Summer is absent from the test set).
6. **Feature Importance** — Built-in impurity importance (baseline GBR) or permutation importance + component-level importances (HGBR / Blend) with plain-English feature descriptions and lag/rolling explanations.

---

## Model Artifacts

The lightweight baseline artifact **`models/model.joblib` (`3.1 MB`)** is allowlisted in `.gitignore` (`!models/model.joblib`) so all 6 dashboard pages work live immediately after cloning or deploying. Larger experiment artifacts (`optimized_model.joblib`, `blend_model.joblib`) remain gitignored. If any artifact is missing, the dashboard degrades gracefully using recorded reports.

| Artifact | Tracked in Git? | Regenerate Command | Notes |
|---|---|---|---|
| `models/model.joblib` *(baseline GBR)* | **Yes** (`3.1 MB`) | `python reproduce.py` | Powers all 6 pages live out of the box (~1–2 min to retrain) |
| `models/optimized_model.joblib` | No (gitignored) | `python run_optimization.py` | Full multi-family benchmark + `RandomizedSearchCV` (~50 min) |
| `models/blend_model.joblib` *(best CV/test score)* | No (gitignored) | `python run_blend_experiment.py` | Weighted `VotingRegressor` (`ClippedPipeline >= 0`), requires `catboost` (~11 min; reuses `reports/model_optimization/summary.json`) |

Inspect a sample 24h-ahead day forecast via CLI:

```bash
python predict.py
```

---

## Smoke Tests

Run lightweight verification tests (data loading, lag alignment, input validation, missing artifact handling, report parsing, and in-memory prediction/importance checks):

```bash
pytest tests/test_smoke.py -v
```

---

## Deploying to Streamlit Community Cloud

The app is prepared for Streamlit Community Cloud (not yet deployed externally):

1. Push the repository (including `app.py`, `src/dashboard_utils.py`, `.streamlit/config.toml`, `requirements.txt`, `data/hour.csv`, `models/model.joblib`, and `reports/`) to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to your repository and branch (`dashboard` or `main`).
3. Set **Main file path** to `app.py`.
4. Dependencies install automatically from `requirements.txt` (includes `streamlit`, `plotly`, `catboost`, `xgboost`, `scikit-learn`, etc.).
5. Because `models/model.joblib` (`3.1 MB`) is included, **all 6 dashboard pages run live immediately** on deployment (interactive forecasting, actual vs. predicted residuals, and live feature importance). To deploy the higher-scoring `blend_model.joblib` instead, generate it locally and either allowlist it or download it from external storage (e.g., GitHub Release / Hugging Face Hub) at startup.

*(All paths use `Path(__file__).resolve()`, so the app works across Linux, macOS, and Windows without hardcoded paths.)*

---

## Project Structure

```text
Bike-Sharing-Demand-Forecasting/
├── .streamlit/
│   └── config.toml                 # Theme & server config for deployment
├── app.py                          # 6-page interactive Streamlit dashboard
├── reproduce.py                    # Train + evaluate baseline GBR -> models/model.joblib
├── predict.py                      # CLI 24h-ahead forecast for one sample test day
├── run_optimization.py             # Multi-family benchmark + tuning workflow
├── run_blend_experiment.py         # early_stopping=False & blend experiment
├── requirements.txt                # Core ML + dashboard + deployment dependencies
├── data/
│   ├── README.md                   # Dataset source and schema
│   ├── UCI_original_readme.txt     # Original UCI documentation
│   └── hour.csv                    # Hourly rentals (17,379 rows)
├── models/
│   └── model.joblib                # Saved baseline GBR artifact (3.1 MB; other *.joblib gitignored)
├── notebooks/
│   └── 01_analysis.ipynb           # Narrated end-to-end EDA, FE, lag & modeling notebook
├── reports/
│   ├── model_optimization/         # Benchmark CSVs, tuning trials, diagnostics & PNGs
│   └── blend_experiment/           # Blend search, LOFO stability, diagnostics & PNGs
├── src/
│   ├── data.py                     # Loading + chronological split
│   ├── features.py                 # Time, domain & leakage-safe 24h lag pipeline (35 features)
│   ├── train.py                    # Baseline GBR definition + saving
│   ├── evaluate.py                 # Metrics, bootstrap CI, segment error helpers
│   ├── model_optimization.py       # ClippedPipeline, CV/tuning harness & diagnostics
│   └── dashboard_utils.py          # Reusable loaders, lag lookup, prediction & importance utils
└── tests/
    └── test_smoke.py               # Smoke tests for dashboard backend utilities
```

---

## Known Limitations

- **No special-event features:** Festivals, games, or extreme anomalies (e.g., Hurricane Sandy) are not modeled.
- **Partial seasonal test window:** Summer (`season=2`) is absent from the held-out test set; seasonal comparisons must use 5-fold CV OOF results.
- **Rare severe weather:** `weathersit=4` has only 3 records in the entire dataset (all in training).
- **Weaker segments:** Holidays, weekends, and PM rush hours carry higher RMSE / bias than working-day averages.
