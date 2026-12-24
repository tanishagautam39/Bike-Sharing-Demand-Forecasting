"""Reusable backend utilities for the Bike-Sharing Demand Forecasting dashboard.

Strictly reuses the repository's existing data loading, chronological split,
leakage-safe 24-hour-ahead feature engineering, and diagnostic helpers without
duplicating ML logic or hardcoding machine-specific paths.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .data import DATA_PATH, TARGET, load_data, split_X_y, temporal_train_test_split
from .evaluate import rmse_confidence_interval
from .features import ACTIVE_LAG_COLS, LAG_COLS, add_lag_features
from .model_optimization import (
    BASELINE_NAME,
    DEFAULT_OPTIMIZED_MODEL_PATH,
    SEASON_LABELS,
    ClippedPipeline,
    build_segment_diagnostics,
    compute_regression_diagnostics,
)
from .train import BEST_PARAMS, MODEL_PATH

# ---------------------------------------------------------------------------
# Project paths (strictly relative to repository root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
OPT_REPORT_DIR = REPORTS_DIR / "model_optimization"
BLEND_REPORT_DIR = REPORTS_DIR / "blend_experiment"
BLEND_MODEL_PATH = PROJECT_ROOT / "models" / "blend_model.joblib"

# ---------------------------------------------------------------------------
# Design system color palette
# ---------------------------------------------------------------------------
COLORS = {
    "navy": "#102A43",
    "teal": "#00B894",
    "teal_dark": "#00997A",
    "orange": "#FFB547",
    "orange_dark": "#E69524",
    "bg": "#F4F7FA",
    "card": "#FFFFFF",
    "text": "#243B53",
    "muted": "#627D98",
    "border": "#D9E2EC",
    "danger": "#D64545",
    "slate": "#829AB1",
}

SEASON_MAP = {
    1: "Spring (1)",
    2: "Summer (2)",
    3: "Fall (3)",
    4: "Winter (4)",
}
SEASON_SHORT = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}

WEATHER_MAP = {
    1: "Clear / Partly Cloudy",
    2: "Mist / Cloudy",
    3: "Light Rain / Snow",
    4: "Severe Weather (Rare)",
}
WEATHER_SHORT = {1: "Clear", 2: "Mist / Cloudy", 3: "Light Rain/Snow", 4: "Severe"}

WEEKDAY_NAMES = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
}
MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

# Dataset normalization constants (from data/UCI_original_readme.txt)
TEMP_MAX_C = 41.0
ATEMP_MAX_C = 50.0
HUM_MAX_PCT = 100.0
WINDSPEED_MAX_KMH = 67.0

# ---------------------------------------------------------------------------
# Feature explanations (plain-English descriptions for UI)
# ---------------------------------------------------------------------------
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "lag_168h": "Same-hour rental count from exactly 7 days earlier (t - 168h). Leakage-safe weekly anchor.",
    "rolling_mean_24h": "Mean hourly demand over the prior 24h window shifted by >= 24h (t - 47h to t - 24h).",
    "hr": "Hour of day (0-23); drives bimodal commuter peaks and overnight trough.",
    "hr_sin": "Sine cyclical encoding of hour of day so hour 23 connects smoothly to hour 0.",
    "hr_cos": "Cosine cyclical encoding of hour of day.",
    "hr_category": "Grouped demand period (night, early_am, am_rush, midday, pm_rush, late_pm).",
    "days_since_start": "Days elapsed since 2011-01-01; captures two-year ridership growth trend.",
    "temp": "Normalized ambient temperature (Celsius / 41).",
    "temp_x_hum": "Pleasantness interaction: temp * (1 - humidity). Warm & dry boosts ridership.",
    "hum": "Normalized relative humidity (percent / 100).",
    "windspeed": "Normalized wind speed (km/h / 67).",
    "workingday": "1 if weekday and not a holiday, else 0.",
    "workday_x_temp": "Interaction allowing temperature sensitivity to differ on working vs. non-working days.",
    "is_workday_rush": "Flag for working-day peak commuting hours (8, 9, 17, 18).",
    "is_workday_am_rush": "Flag for working-day morning rush (7, 8, 9).",
    "is_workday_pm_rush": "Flag for working-day evening rush (17, 18, 19).",
    "is_workday_midday": "Flag for working-day midday hours (12, 13, 14).",
    "weathersit": "Weather severity class (1 clear to 4 severe; class 4 has only 3 training rows).",
    "season": "UCI season indicator (1 spring, 2 summer, 3 fall, 4 winter).",
    "yr": "Year indicator (0 = 2011, 1 = 2012).",
    "mnth": "Calendar month (1-12).",
    "mnth_sin": "Sine cyclical encoding of month.",
    "mnth_cos": "Cosine cyclical encoding of month.",
    "weekday": "Day of week (0 = Sunday .. 6 = Saturday).",
    "weekday_sin": "Sine cyclical encoding of weekday.",
    "weekday_cos": "Cosine cyclical encoding of weekday.",
    "holiday": "Official D.C. public holiday flag (1 = holiday).",
    "dteday": "Date string used inside pipeline to compute days_since_start growth trend.",
    "atemp": "Feels-like temperature (normalized; excluded from active 35-feature matrix).",
}


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a supported persisted model artifact."""

    key: str
    display_name: str
    path: Path
    description: str
    repro_command: str
    runtime_note: str
    requires_catboost: bool = False
    is_recommended: bool = False


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="blend",
        display_name="CV-Best Blend (HGBR + CatBoost + GBR)",
        path=BLEND_MODEL_PATH,
        description=(
            "Weighted VotingRegressor (0.5 HGBR Poisson es=False, 0.1 CatBoost RMSE, "
            "0.4 GBR squared_error) wrapped in ClippedPipeline(>= 0)."
        ),
        repro_command="python run_blend_experiment.py",
        runtime_note="~11 min (reuses reports/model_optimization/summary.json)",
        requires_catboost=True,
        is_recommended=True,
    ),
    ModelSpec(
        key="optimized",
        display_name="HistGradientBoosting (Tuned, Poisson)",
        path=DEFAULT_OPTIMIZED_MODEL_PATH,
        description="Tuned Poisson HistGradientBoostingRegressor (early_stopping='auto'); zero negative predictions.",
        repro_command="python run_optimization.py",
        runtime_note="~50 min (full multi-family benchmark + RandomizedSearchCV)",
        requires_catboost=False,
    ),
    ModelSpec(
        key="baseline",
        display_name="GradientBoosting (Baseline BEST_PARAMS)",
        path=MODEL_PATH,
        description="Protected baseline GradientBoostingRegressor trained on the 35-feature pipeline.",
        repro_command="python reproduce.py",
        runtime_note="Fastest to reproduce locally (under ~1-2 min).",
        requires_catboost=False,
    ),
)

MODEL_SPEC_MAP: dict[str, ModelSpec] = {s.key: s for s in MODEL_SPECS}


# ---------------------------------------------------------------------------
# Data loading & derived dataset summaries
# ---------------------------------------------------------------------------
def load_full_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load raw hourly data and append non-mutating display labels."""
    df = load_data(path).copy()
    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df["date"] = pd.to_datetime(df["dteday"])
    df["season_label"] = df["season"].map(SEASON_SHORT)
    df["weather_label"] = df["weathersit"].map(WEATHER_SHORT)
    df["weekday_name"] = df["weekday"].map(WEEKDAY_NAMES)
    df["day_type"] = np.where(
        df["workingday"] == 1,
        "Working Day",
        np.where(df["holiday"] == 1, "Holiday", "Weekend"),
    )
    df["is_weekend"] = df["weekday"].isin([0, 6])
    df["temp_c"] = df["temp"] * TEMP_MAX_C
    df["atemp_c"] = df["atemp"] * ATEMP_MAX_C
    df["hum_pct"] = df["hum"] * HUM_MAX_PCT
    df["windspeed_kmh"] = df["windspeed"] * WINDSPEED_MAX_KMH
    df["year_label"] = df["yr"].map({0: "2011", 1: "2012"})
    return df


def load_lag_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load raw data and compute leakage-safe 24h-ahead lag/rolling columns."""
    raw = load_data(path)
    df_lag = add_lag_features(raw)
    df_lag["timestamp"] = pd.to_datetime(df_lag["dteday"]) + pd.to_timedelta(df_lag["hr"], unit="h")
    return df_lag


def get_train_test_splits(df_lag: pd.DataFrame | None = None, test_size: float = 0.2):
    """Return ``(train_df, test_df, X_train, y_train, X_test, y_test)`` using the repo split."""
    if df_lag is None:
        df_lag = load_lag_dataset()
    # Drop helper display column if present before splitting into X/y
    core = df_lag.drop(columns=["timestamp"], errors="ignore")
    train_df, test_df = temporal_train_test_split(core, test_size=test_size)
    X_train, y_train = split_X_y(train_df)
    X_test, y_test = split_X_y(test_df)
    return train_df, test_df, X_train, y_train, X_test, y_test


def get_demand_thresholds(train_df: pd.DataFrame) -> dict[str, float]:
    """Compute leak-free demand category thresholds from the training set."""
    q33, q67, q90 = train_df[TARGET].quantile([0.33, 0.67, 0.90]).tolist()
    return {
        "low_max": float(round(q33)),
        "moderate_max": float(round(q67)),
        "peak_min": float(round(q90)),
    }


def categorize_demand(value: float, thresholds: dict[str, float]) -> dict[str, str]:
    """Map predicted bikes/hour to a dataset-justified category and badge color."""
    if value < thresholds["low_max"]:
        return {
            "label": "Low Demand",
            "color": COLORS["slate"],
            "note": f"Below training 33rd percentile (< {thresholds['low_max']:.0f} bikes/hr).",
        }
    if value < thresholds["moderate_max"]:
        return {
            "label": "Moderate Demand",
            "color": COLORS["teal"],
            "note": (
                f"Between training 33rd and 67th percentiles "
                f"({thresholds['low_max']:.0f}–{thresholds['moderate_max'] - 1:.0f} bikes/hr)."
            ),
        }
    if value < thresholds["peak_min"]:
        return {
            "label": "High Demand",
            "color": COLORS["orange"],
            "note": (
                f"Between training 67th and 90th percentiles "
                f"({thresholds['moderate_max']:.0f}–{thresholds['peak_min'] - 1:.0f} bikes/hr)."
            ),
        }
    return {
        "label": "Peak Demand",
        "color": COLORS["navy"],
        "note": f"Top 10% of training hours (>= {thresholds['peak_min']:.0f} bikes/hr).",
    }


def compute_dataset_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute factual headline dataset metrics for Executive Overview."""
    ts = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    full_grid_len = len(pd.date_range(ts.min(), ts.max(), freq="h"))
    return {
        "total_records": int(len(df)),
        "total_rentals": int(df[TARGET].sum()),
        "avg_hourly": float(df[TARGET].mean()),
        "median_hourly": float(df[TARGET].median()),
        "max_hourly": int(df[TARGET].max()),
        "min_hourly": int(df[TARGET].min()),
        "date_start": str(df["dteday"].min()),
        "date_end": str(df["dteday"].max()),
        "missing_hours": int(full_grid_len - len(df)),
        "null_count": int(df[["dteday", "hr", "temp", "hum", "windspeed", TARGET]].isna().sum().sum()),
    }


# ---------------------------------------------------------------------------
# Model artifact discovery & safe loading
# ---------------------------------------------------------------------------
def list_model_status() -> list[dict[str, Any]]:
    """Return availability status for every known model artifact without crashing."""
    statuses: list[dict[str, Any]] = []
    for spec in MODEL_SPECS:
        exists = spec.path.is_file()
        size_mb = round(spec.path.stat().st_size / (1024 * 1024), 2) if exists else None
        rel_path = (
            str(spec.path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if spec.path.is_relative_to(PROJECT_ROOT)
            else str(spec.path)
        )
        statuses.append(
            {
                "key": spec.key,
                "display_name": spec.display_name,
                "path": spec.path,
                "rel_path": rel_path,
                "exists": exists,
                "size_mb": size_mb,
                "description": spec.description,
                "repro_command": spec.repro_command,
                "runtime_note": spec.runtime_note,
                "is_recommended": spec.is_recommended,
            }
        )
    return statuses


def get_available_model_keys() -> list[str]:
    """Return keys of model artifacts currently present on disk (preferred order)."""
    return [s.key for s in MODEL_SPECS if s.path.is_file()]


def load_model_artifact(model_key: str) -> tuple[Any | None, str | None]:
    """Safely load a persisted model artifact, returning ``(model, error_message)``."""
    spec = MODEL_SPEC_MAP.get(model_key)
    if spec is None:
        return None, f"Unknown model key: '{model_key}'."

    if not spec.path.is_file():
        rel_path = (
            str(spec.path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if spec.path.is_relative_to(PROJECT_ROOT)
            else spec.path.name
        )
        return None, (
            f"Model artifact `{rel_path}` was not found. "
            f"Generate it locally with `{spec.repro_command}` ({spec.runtime_note})."
        )

    # Ensure repository root is on sys.path so pickled `src.model_optimization.ClippedPipeline` resolves.
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    if spec.requires_catboost:
        try:
            import catboost  # noqa: F401
        except ImportError:
            return None, (
                "Loading the blend model requires `catboost`, which is not installed in this environment. "
                "Install it with `pip install catboost` or select the baseline/HGBR model."
            )

    try:
        model = joblib.load(spec.path)
        return model, None
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        return None, f"Failed to load `{spec.path.name}`: {type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Leakage-safe prediction utilities
# ---------------------------------------------------------------------------
def _build_hourly_target_series(df_lag: pd.DataFrame) -> pd.Series:
    """Build a continuous hourly Series of historical ``cnt`` indexed by Timestamp."""
    ts = pd.to_datetime(df_lag["dteday"]) + pd.to_timedelta(df_lag["hr"], unit="h")
    s = pd.Series(df_lag[TARGET].to_numpy(dtype=float), index=ts).sort_index()
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="h")
    return s.reindex(full_idx)


def resolve_historical_lags(
    df_lag: pd.DataFrame,
    target_date: Any,
    hour: int,
) -> dict[str, Any]:
    """Resolve strictly leakage-safe (<= t - 24h) lag features for ``(target_date, hour)``.

    Never inspects demand from the target timestamp or within the preceding 23 hours.
    Missing observations remain ``np.nan`` so the pipeline's fitted median imputer
    handles them honestly without inventing historical counts.
    """
    if not (0 <= int(hour) <= 23):
        raise ValueError(f"hour must be in [0, 23], got {hour}")

    ts = pd.Timestamp(target_date).normalize() + pd.Timedelta(hours=int(hour))
    target_series = _build_hourly_target_series(df_lag)

    # Exact timestamp lookup strictly prior to ts
    def _lookup(offset_hours: int) -> float:
        ref_ts = ts - pd.Timedelta(hours=offset_hours)
        if ref_ts in target_series.index:
            val = target_series.loc[ref_ts]
            return float(val) if pd.notna(val) else float("nan")
        return float("nan")

    # Rolling windows ending strictly at t - 24h (matching add_lag_features)
    def _rolling_mean(window_hours: int) -> tuple[float, int]:
        end_ts = ts - pd.Timedelta(hours=24)
        start_ts = end_ts - pd.Timedelta(hours=window_hours - 1)
        window = target_series.loc[start_ts:end_ts].dropna()
        if len(window) == 0:
            return float("nan"), 0
        return float(window.mean()), int(len(window))

    lag_24h = _lookup(24)
    lag_168h = _lookup(168)
    rolling_24h, n_obs_24 = _rolling_mean(24)
    rolling_168h, n_obs_168 = _rolling_mean(168)

    in_dataset = ts in target_series.index and pd.notna(target_series.loc[ts])
    actual_cnt = float(target_series.loc[ts]) if in_dataset else None

    min_hist = target_series.index.min()
    max_hist = target_series.index.max()

    return {
        "timestamp": ts,
        "lag_24h": lag_24h,
        "lag_168h": lag_168h,
        "rolling_mean_24h": rolling_24h,
        "rolling_mean_168h": rolling_168h,
        "rolling_24h_obs_count": n_obs_24,
        "rolling_168h_obs_count": n_obs_168,
        "has_exact_lag_168h": bool(np.isfinite(lag_168h)),
        "has_rolling_24h": bool(np.isfinite(rolling_24h)),
        "actual_cnt": actual_cnt,
        "history_start": str(min_hist.date()),
        "history_end": str(max_hist.date()),
    }


def infer_uci_weekday(date_val: Any) -> int:
    """Convert Python weekday (Mon=0..Sun=6) to UCI weekday (Sun=0..Sat=6)."""
    py_wd = pd.Timestamp(date_val).weekday()
    return (py_wd + 1) % 7


def infer_season_from_month(month: int) -> int:
    """Approximate UCI season from calendar month for sensible UI defaults."""
    if month in (1, 2, 12):
        return 1
    if month in (3, 4, 5):
        return 2
    if month in (6, 7, 8):
        return 3
    return 4


def prepare_prediction_row(
    target_date: Any,
    hour: int,
    season: int,
    weathersit: int,
    temp_norm: float,
    hum_norm: float,
    windspeed_norm: float,
    workingday: int,
    holiday: int,
    lag_values: dict[str, Any],
    atemp_norm: float | None = None,
    reference_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Build a single-row feature DataFrame matching ``split_X_y(add_lag_features(...))``.

    Validates all numeric ranges and never includes leakage columns (``casual``,
    ``registered``, ``instant``, ``cnt``).
    """
    if not (0 <= int(hour) <= 23):
        raise ValueError(f"Hour must be between 0 and 23 (got {hour}).")
    if int(season) not in (1, 2, 3, 4):
        raise ValueError(f"Season must be 1, 2, 3, or 4 (got {season}).")
    if int(weathersit) not in (1, 2, 3, 4):
        raise ValueError(f"Weather condition must be 1-4 (got {weathersit}).")
    if not (0.0 <= float(temp_norm) <= 1.0):
        raise ValueError(f"Normalized temperature must be in [0, 1] (got {temp_norm}).")
    if not (0.0 <= float(hum_norm) <= 1.0):
        raise ValueError(f"Normalized humidity must be in [0, 1] (got {hum_norm}).")
    if not (0.0 <= float(windspeed_norm) <= 1.0):
        raise ValueError(f"Normalized windspeed must be in [0, 1] (got {windspeed_norm}).")
    if int(workingday) not in (0, 1) or int(holiday) not in (0, 1):
        raise ValueError("workingday and holiday must be binary (0 or 1).")
    if int(holiday) == 1 and int(workingday) == 1:
        raise ValueError("A holiday cannot simultaneously be marked as a working day.")

    dt = pd.Timestamp(target_date)
    dteday = dt.strftime("%Y-%m-%d")
    yr = max(0, dt.year - 2011)
    mnth = int(dt.month)
    weekday = infer_uci_weekday(dt)

    # Note: atemp is not in the active 35-feature matrix; default to temp_norm if not supplied.
    resolved_atemp = float(temp_norm if atemp_norm is None else atemp_norm)

    row = {
        "dteday": dteday,
        "season": int(season),
        "yr": int(yr),
        "mnth": mnth,
        "hr": int(hour),
        "holiday": int(holiday),
        "weekday": weekday,
        "workingday": int(workingday),
        "weathersit": int(weathersit),
        "temp": float(temp_norm),
        "atemp": resolved_atemp,
        "hum": float(hum_norm),
        "windspeed": float(windspeed_norm),
        "lag_24h": float(lag_values.get("lag_24h", np.nan)),
        "lag_168h": float(lag_values.get("lag_168h", np.nan)),
        "rolling_mean_24h": float(lag_values.get("rolling_mean_24h", np.nan)),
        "rolling_mean_168h": float(lag_values.get("rolling_mean_168h", np.nan)),
    }
    df_row = pd.DataFrame([row])

    if reference_columns is not None:
        df_row = df_row[reference_columns]
    return df_row


def predict_demand(
    model: Any,
    feature_row: pd.DataFrame,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Run model inference for a validated feature row and return structured output."""
    raw_pred = float(np.asarray(model.predict(feature_row), dtype=float).ravel()[0])
    was_negative = raw_pred < 0.0
    display_pred = max(0.0, raw_pred)
    category = categorize_demand(display_pred, thresholds)
    return {
        "raw_prediction": raw_pred,
        "prediction": display_pred,
        "rounded_prediction": int(round(display_pred)),
        "was_negative_raw": was_negative,
        "category": category,
    }


def predict_day_profile(
    model: Any,
    df_lag: pd.DataFrame,
    target_date: Any,
) -> pd.DataFrame:
    """Predict hourly demand across a full historical day in ``df_lag``."""
    date_str = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    day_df = df_lag[df_lag["dteday"] == date_str].sort_values("hr").copy()
    if day_df.empty:
        return pd.DataFrame()
    core = day_df.drop(columns=["timestamp"], errors="ignore")
    X_day, y_day = split_X_y(core)
    preds = np.asarray(model.predict(X_day), dtype=float)
    out = pd.DataFrame(
        {
            "hr": day_df["hr"].to_numpy(dtype=int),
            "actual": y_day.to_numpy(dtype=float),
            "predicted_raw": preds,
            "predicted": np.clip(preds, 0.0, None),
        }
    )
    out["error"] = out["actual"] - out["predicted_raw"]
    out["temp_c"] = day_df["temp"].to_numpy(dtype=float) * TEMP_MAX_C
    out["weather_label"] = day_df["weathersit"].map(WEATHER_SHORT).to_numpy()
    return out


# ---------------------------------------------------------------------------
# Report loading & unified model comparison
# ---------------------------------------------------------------------------
def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def load_report_artifacts() -> dict[str, Any]:
    """Load existing optimization & blend experiment outputs from ``reports/``."""
    return {
        "opt_summary": _safe_read_json(OPT_REPORT_DIR / "summary.json"),
        "opt_model_comparison": _safe_read_csv(OPT_REPORT_DIR / "model_comparison.csv"),
        "opt_tuning_results": _safe_read_csv(OPT_REPORT_DIR / "tuning_results.csv"),
        "opt_segment_diagnostics": _safe_read_csv(OPT_REPORT_DIR / "segment_diagnostics.csv"),
        "blend_summary": _safe_read_json(BLEND_REPORT_DIR / "summary.json"),
        "blend_comparison": _safe_read_csv(BLEND_REPORT_DIR / "blend_comparison.csv"),
        "blend_lofo": _safe_read_csv(BLEND_REPORT_DIR / "lofo_weight_stability.csv"),
        "blend_segment_diagnostics": _safe_read_csv(BLEND_REPORT_DIR / "segment_diagnostics.csv"),
    }


def build_unified_model_table(reports: dict[str, Any]) -> pd.DataFrame:
    """Combine recorded CV & test metrics from existing reports without fabrication."""
    rows: list[dict[str, Any]] = []
    blend_sum = reports.get("blend_summary") or {}
    opt_sum = reports.get("opt_summary") or {}
    opt_comp = reports.get("opt_model_comparison")
    blend_comp = reports.get("blend_comparison")

    blend_test = blend_sum.get("final_test_evaluation") or {}

    # 1. Include key tested models from blend_summary (exact held-out test evaluations)
    if blend_test:
        # Lookup CV metrics from blend_comparison
        cv_lookup = {}
        if blend_comp is not None and not blend_comp.empty:
            for r in blend_comp.to_dict("records"):
                cv_lookup[r["model"]] = r

        for model_name, tm in blend_test.items():
            cv_row = cv_lookup.get(model_name, {})
            ci = tm.get("rmse_ci_95", [np.nan, np.nan])
            rows.append(
                {
                    "Model": model_name,
                    "Source": "Recorded (blend_experiment)",
                    "CV RMSE (gap=24)": cv_row.get("cv_rmse_gap24_mean", np.nan),
                    "CV Std (gap=24)": cv_row.get("cv_rmse_gap24_std", np.nan),
                    "CV RMSE (gap=0)": cv_row.get("cv_rmse_gap0_mean", np.nan),
                    "Test RMSE": tm.get("rmse", np.nan),
                    "Test CI Low": ci[0] if len(ci) == 2 else np.nan,
                    "Test CI High": ci[1] if len(ci) == 2 else np.nan,
                    "Test MAE": tm.get("mae", np.nan),
                    "Test R²": tm.get("r2", np.nan),
                    "Test MAPE (%)": tm.get("mape", np.nan),
                    "Test Bias": tm.get("mean_bias", np.nan),
                    "Neg. Preds (Test)": tm.get("n_negative_preds", np.nan),
                }
            )
    elif opt_sum:
        # Fallback if only model_optimization report exists
        base = opt_sum.get("baseline", {})
        if base:
            tm = base.get("test_metrics", {})
            ci = tm.get("rmse_ci_95", [np.nan, np.nan])
            rows.append(
                {
                    "Model": base.get("model", BASELINE_NAME),
                    "Source": "Recorded (model_optimization)",
                    "CV RMSE (gap=24)": base.get("cv_gap24", {}).get("cv_rmse_mean", np.nan),
                    "CV Std (gap=24)": base.get("cv_gap24", {}).get("cv_rmse_std", np.nan),
                    "CV RMSE (gap=0)": base.get("cv_gap0", {}).get("cv_rmse_mean", np.nan),
                    "Test RMSE": tm.get("rmse", np.nan),
                    "Test CI Low": ci[0] if len(ci) == 2 else np.nan,
                    "Test CI High": ci[1] if len(ci) == 2 else np.nan,
                    "Test MAE": tm.get("mae", np.nan),
                    "Test R²": tm.get("r2", np.nan),
                    "Test MAPE (%)": tm.get("mape", np.nan),
                    "Test Bias": tm.get("mean_bias", np.nan),
                    "Neg. Preds (Test)": tm.get("n_negative_preds", np.nan),
                }
            )

    # 2. Append CV-only benchmark models from model_comparison.csv
    existing_names = {r["Model"] for r in rows}
    if opt_comp is not None and not opt_comp.empty:
        for r in opt_comp.to_dict("records"):
            name = r["model"]
            if name in existing_names or name == "HistGradientBoosting (tuned)":
                continue
            rows.append(
                {
                    "Model": name,
                    "Source": "Recorded CV-only (model_optimization)",
                    "CV RMSE (gap=24)": r.get("cv_rmse_gap24_mean", np.nan),
                    "CV Std (gap=24)": r.get("cv_rmse_gap24_std", np.nan),
                    "CV RMSE (gap=0)": r.get("cv_rmse_gap0_mean", np.nan),
                    "Test RMSE": np.nan,
                    "Test CI Low": np.nan,
                    "Test CI High": np.nan,
                    "Test MAE": np.nan,
                    "Test R²": np.nan,
                    "Test MAPE (%)": np.nan,
                    "Test Bias": np.nan,
                    "Neg. Preds (Test)": np.nan,
                }
            )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("CV RMSE (gap=24)", na_position="last").reset_index(drop=True)


def get_best_recorded_headline(reports: dict[str, Any]) -> dict[str, Any] | None:
    """Return headline metrics for the best CV-selected model from recorded reports."""
    blend_sum = reports.get("blend_summary")
    if blend_sum and blend_sum.get("selection"):
        sel_name = blend_sum["selection"]["selected_model"]
        cv_m = blend_sum["selection"].get("metrics_cv_gap24", {})
        te_m = (blend_sum.get("final_test_evaluation") or {}).get(sel_name, {})
        base_te = (blend_sum.get("final_test_evaluation") or {}).get(BASELINE_NAME, {})
        return {
            "model_name": sel_name,
            "source": "Recorded report (reports/blend_experiment/summary.json)",
            "cv_rmse_gap24": cv_m.get("cv_rmse_gap24_mean"),
            "cv_rmse_std": cv_m.get("cv_rmse_gap24_std"),
            "test_rmse": te_m.get("rmse"),
            "test_rmse_ci_95": te_m.get("rmse_ci_95"),
            "test_mae": te_m.get("mae"),
            "test_r2": te_m.get("r2"),
            "test_mape": te_m.get("mape"),
            "test_bias": te_m.get("mean_bias"),
            "neg_preds": te_m.get("n_negative_preds"),
            "baseline_test_rmse": base_te.get("rmse"),
            "baseline_cv_rmse_gap24": cv_m.get("cv_rmse_gap24_mean", 0.0) - cv_m.get("delta_vs_baseline_g24", 0.0)
            if cv_m.get("delta_vs_baseline_g24") is not None
            else None,
        }

    opt_sum = reports.get("opt_summary")
    if opt_sum and opt_sum.get("selection"):
        sel_name = opt_sum["selection"]["selected_model"]
        cv_m = opt_sum["selection"].get("cv_gap24", {})
        te_m = opt_sum.get("final_test_evaluation", {}).get("metrics", {})
        base_te = opt_sum.get("baseline", {}).get("test_metrics", {})
        return {
            "model_name": sel_name,
            "source": "Recorded report (reports/model_optimization/summary.json)",
            "cv_rmse_gap24": cv_m.get("cv_rmse_mean"),
            "cv_rmse_std": cv_m.get("cv_rmse_std"),
            "test_rmse": te_m.get("rmse"),
            "test_rmse_ci_95": te_m.get("rmse_ci_95"),
            "test_mae": te_m.get("mae"),
            "test_r2": te_m.get("r2"),
            "test_mape": te_m.get("mape"),
            "test_bias": te_m.get("mean_bias"),
            "neg_preds": te_m.get("n_negative_preds"),
            "baseline_test_rmse": base_te.get("rmse"),
            "baseline_cv_rmse_gap24": opt_sum.get("baseline", {}).get("cv_gap24", {}).get("cv_rmse_mean"),
        }
    return None


# ---------------------------------------------------------------------------
# Live evaluation, residual diagnostics & feature importance
# ---------------------------------------------------------------------------
def evaluate_loaded_model(
    model: Any,
    test_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute live test-set metrics, row-level residuals, and segment diagnostics."""
    y_pred = np.asarray(model.predict(X_test), dtype=float)
    diag = compute_regression_diagnostics(y_test, y_pred)
    ci_low, ci_high = rmse_confidence_interval(y_test, y_pred)
    metrics = {**diag, "rmse_ci_95": [ci_low, ci_high]}

    pred_df = test_df[
        ["dteday", "yr", "mnth", "hr", "weekday", "holiday", "workingday", "season", "weathersit", "temp", "hum", "windspeed"]
    ].copy().reset_index(drop=True)
    pred_df["timestamp"] = pd.to_datetime(pred_df["dteday"]) + pd.to_timedelta(pred_df["hr"], unit="h")
    pred_df["actual"] = np.asarray(y_test, dtype=float)
    pred_df["pred"] = y_pred
    pred_df["residual"] = pred_df["actual"] - pred_df["pred"]
    pred_df["abs_error"] = np.abs(pred_df["residual"])
    pred_df["season_label"] = pred_df["season"].map(SEASON_SHORT)
    pred_df["weather_label"] = pred_df["weathersit"].map(WEATHER_SHORT)
    pred_df["day_type"] = np.where(
        pred_df["workingday"] == 1,
        "Working Day",
        np.where(pred_df["holiday"] == 1, "Holiday", "Weekend"),
    )

    seg_df = build_segment_diagnostics(X_test, y_test, y_pred, "live_test", "loaded_model")
    return metrics, pred_df, seg_df


def compute_weather_error_table(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Compute error metrics grouped by weather condition on row-level predictions."""
    rows = []
    for ws in sorted(pred_df["weathersit"].unique()):
        sub = pred_df[pred_df["weathersit"] == ws]
        d = compute_regression_diagnostics(sub["actual"], sub["pred"])
        rows.append(
            {
                "weathersit": int(ws),
                "weather_label": WEATHER_MAP.get(int(ws), f"Class {ws}"),
                "n": d["n"],
                "mean_demand": d["mean_demand"],
                "rmse": d["rmse"],
                "mae": d["mae"],
                "mape": d["mape"],
                "mean_bias": d["mean_bias"],
            }
        )
    return pd.DataFrame(rows)


def _strip_feature_prefix(name: str) -> str:
    """Convert ColumnTransformer name like ``pass__hr_sin`` -> ``hr_sin``."""
    for prefix in ("cat__", "pass__", "num__", "lags__"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def extract_model_feature_importance(
    model: Any,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    n_repeats: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Extract feature importances cleanly for baseline, HGBR, or blend artifacts.

    - Single ``GradientBoostingRegressor`` pipeline: built-in impurity importance.
    - ``HistGradientBoostingRegressor`` or ``VotingRegressor`` blend: permutation
      importance on raw evaluation columns (metric: RMSE increase when shuffled),
      plus optional component-level built-in importances when available.
    """
    core = model.pipeline if isinstance(model, ClippedPipeline) else model

    # Case 1: Single sklearn Pipeline
    if hasattr(core, "named_steps") and "preprocessing" in core.named_steps and "model" in core.named_steps:
        est = core.named_steps["model"]
        prep = core.named_steps["preprocessing"]
        if hasattr(est, "feature_importances_"):
            ct = prep.named_steps["column_transformer"]
            raw_names = [_strip_feature_prefix(n) for n in ct.get_feature_names_out()]
            imp = np.asarray(est.feature_importances_, dtype=float)
            imp_df = (
                pd.DataFrame({"feature": raw_names, "importance": imp})
                .sort_values("importance", ascending=False)
                .reset_index(drop=True)
            )
            imp_df["share_pct"] = imp_df["importance"] / imp_df["importance"].sum() * 100.0
            imp_df["description"] = imp_df["feature"].map(
                lambda f: FEATURE_DESCRIPTIONS.get(f, "Engineered/one-hot encoded feature.")
            )
            return {
                "method": f"Built-in Impurity Importance ({type(est).__name__})",
                "unit": "Relative Importance (%)",
                "table": imp_df,
                "components": {},
                "note": (
                    "Computed directly from the fitted tree ensemble's impurity reductions across "
                    "the 35 transformed pipeline features. Impurity importance can favor high-cardinality "
                    "continuous features; interpret alongside domain context."
                ),
            }

    # Case 2: Models without unified built-in importance (HGBR, VotingRegressor blend)
    perm = permutation_importance(
        model,
        X_eval,
        y_eval,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    features = list(X_eval.columns)
    imp_df = (
        pd.DataFrame(
            {
                "feature": features,
                "importance": perm.importances_mean,
                "std": perm.importances_std,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    pos_sum = imp_df["importance"].clip(lower=0.0).sum()
    imp_df["share_pct"] = (imp_df["importance"].clip(lower=0.0) / pos_sum * 100.0) if pos_sum > 0 else 0.0
    imp_df["description"] = imp_df["feature"].map(
        lambda f: FEATURE_DESCRIPTIONS.get(f, "Raw or lag input feature passed to preprocessing pipeline.")
    )

    # Extract available component-level built-in importances for VotingRegressor
    components: dict[str, pd.DataFrame] = {}
    if hasattr(core, "named_estimators_"):
        for est_name, sub_pipe in core.named_estimators_.items():
            if not (hasattr(sub_pipe, "named_steps") and "model" in sub_pipe.named_steps):
                continue
            sub_est = sub_pipe.named_steps["model"]
            sub_ct = sub_pipe.named_steps["preprocessing"].named_steps["column_transformer"]
            sub_names = [_strip_feature_prefix(n) for n in sub_ct.get_feature_names_out()]
            vals = None
            if hasattr(sub_est, "feature_importances_"):
                vals = np.asarray(sub_est.feature_importances_, dtype=float)
            elif hasattr(sub_est, "get_feature_importance"):
                vals = np.asarray(sub_est.get_feature_importance(), dtype=float)
            if vals is not None and len(vals) == len(sub_names):
                cdf = (
                    pd.DataFrame({"feature": sub_names, "importance": vals})
                    .sort_values("importance", ascending=False)
                    .reset_index(drop=True)
                )
                cdf["share_pct"] = cdf["importance"] / cdf["importance"].sum() * 100.0
                components[est_name] = cdf

    return {
        "method": f"Permutation Importance (Held-out Test Set, {n_repeats} repeats, RMSE delta)",
        "unit": "Increase in RMSE (bikes/hr) when feature is shuffled",
        "table": imp_df,
        "components": components,
        "note": (
            "Measures how much test RMSE worsens when each input column is randomly permuted. "
            "Unlike impurity importance, this works cleanly for HistGradientBoosting and multi-model "
            "blends and reflects actual out-of-sample contribution (note: correlated features such as "
            "temp/atemp or dteday/yr can share importance)."
        ),
    }


# ---------------------------------------------------------------------------
# Plotly layout helper for consistent visual design across all pages
# ---------------------------------------------------------------------------
def apply_plotly_theme(fig, title: str | None = None, height: int = 400):
    """Apply the Navy / Teal / Orange Bike Mobility & Analytics styling to a Plotly figure."""
    layout_kwargs: dict[str, Any] = dict(
        template="plotly_white",
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", color=COLORS["text"], size=12),
        height=height,
        margin=dict(l=48, r=24, t=54 if title else 28, b=48),
        hoverlabel=dict(bgcolor=COLORS["navy"], font_color="#FFFFFF", font_size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=15, color=COLORS["navy"]),
            x=0.01,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=True, gridcolor="#EDF2F7", linecolor=COLORS["border"], zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#EDF2F7", linecolor=COLORS["border"], zeroline=False)
    return fig
