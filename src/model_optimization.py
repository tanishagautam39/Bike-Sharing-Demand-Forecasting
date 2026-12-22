"""Leakage-safe model optimization, benchmarking, and diagnostics.

Reuses the repository's existing data loading, chronological split, feature
engineering (including Tanisha's 24h-ahead lag and rolling features), baseline
definition, and evaluation helpers without modifying any existing file.

All candidate selection is driven strictly by chronological TimeSeriesSplit CV
on ``train_df`` (primary metric: ``gap=24`` RMSE, cross-checked against
``gap=0`` and per-fold consistency). The held-out chronological test set is
evaluated only once at the end.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from .data import load_data, split_X_y, temporal_train_test_split
from .evaluate import evaluate, mape, rmse_confidence_interval
from .features import add_lag_features, build_preprocessing
from .train import BEST_PARAMS, MODEL_PATH

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Optional boosting libraries (gracefully skipped if unavailable).
try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except Exception as exc:  # pragma: no cover - environment dependent
    XGBRegressor = None
    HAS_XGBOOST = False
    _XGBOOST_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except Exception as exc:  # pragma: no cover - environment dependent
    CatBoostRegressor = None
    HAS_CATBOOST = False
    _CATBOOST_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OPTIMIZED_MODEL_PATH = PROJECT_ROOT / "models" / "optimized_model.joblib"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "model_optimization"

RANDOM_STATE = 42
N_SPLITS = 5
BASELINE_NAME = "GradientBoosting (baseline BEST_PARAMS)"
N_JOBS_SAFE = max(1, min(4, os.cpu_count() or 1))

SEASON_LABELS = {
    1: "1_spring (Jan-Mar)",
    2: "2_summer (Apr-Jun)",
    3: "3_fall (Jul-Sep)",
    4: "4_winter (Oct-Dec)",
}


class ClippedPipeline(BaseEstimator, RegressorMixin):
    """Lightweight picklable wrapper applying non-negative output clipping."""

    def __init__(self, pipeline: Pipeline, lower_bound: float = 0.0):
        self.pipeline = pipeline
        self.lower_bound = lower_bound

    def fit(self, X, y, **fit_params):
        self.pipeline.fit(X, y, **fit_params)
        return self

    def predict(self, X) -> np.ndarray:
        return np.clip(np.asarray(self.pipeline.predict(X), dtype=float), self.lower_bound, None)

    @property
    def named_steps(self):
        return self.pipeline.named_steps


@dataclass
class CVResult:
    """Container for chronological cross-validation outputs."""

    model_name: str
    family: str
    stage: str
    gap: int
    fold_metrics: pd.DataFrame
    oof_predictions: pd.DataFrame
    summary: dict[str, Any]


def get_optional_library_status() -> dict[str, Any]:
    """Report availability of optional gradient-boosting packages."""
    return {
        "xgboost_available": HAS_XGBOOST,
        "xgboost_error": None if HAS_XGBOOST else _XGBOOST_IMPORT_ERROR,
        "catboost_available": HAS_CATBOOST,
        "catboost_error": None if HAS_CATBOOST else _CATBOOST_IMPORT_ERROR,
    }


def prepare_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load data, add Tanisha's 24h-ahead lag features, and apply the original split."""
    df = add_lag_features(load_data())
    train_df, test_df = temporal_train_test_split(df, test_size=0.2)
    X_train, y_train = split_X_y(train_df)
    X_test, y_test = split_X_y(test_df)
    return train_df, test_df, X_train, y_train, X_test, y_test


def make_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Wrap any regressor with the exact unchanged 35-feature preprocessing pipeline."""
    return Pipeline(
        [
            ("preprocessing", build_preprocessing()),
            ("model", estimator),
        ]
    )


def build_baseline_pipeline() -> Pipeline:
    """Construct the exact existing GradientBoostingRegressor baseline pipeline."""
    return make_pipeline(GradientBoostingRegressor(**BEST_PARAMS))


def get_candidate_models(random_state: int = RANDOM_STATE) -> list[tuple[str, str, BaseEstimator]]:
    """Return Phase 2 benchmark models as ``(display_name, family, estimator)``."""
    candidates: list[tuple[str, str, BaseEstimator]] = [
        (BASELINE_NAME, "GradientBoosting", GradientBoostingRegressor(**BEST_PARAMS)),
        ("GradientBoostingRegressor (default)", "GradientBoosting", GradientBoostingRegressor(random_state=random_state)),
        (
            "RandomForestRegressor (default)",
            "RandomForest",
            RandomForestRegressor(random_state=random_state, n_jobs=N_JOBS_SAFE),
        ),
        (
            "ExtraTreesRegressor (default)",
            "ExtraTrees",
            ExtraTreesRegressor(random_state=random_state, n_jobs=N_JOBS_SAFE),
        ),
        (
            "HistGradientBoostingRegressor (default)",
            "HistGradientBoosting",
            HistGradientBoostingRegressor(random_state=random_state),
        ),
        ("Ridge (default)", "Ridge", Ridge(random_state=random_state)),
    ]

    if HAS_XGBOOST:
        candidates.append(
            (
                "XGBRegressor (default)",
                "XGBoost",
                XGBRegressor(
                    random_state=random_state,
                    n_jobs=N_JOBS_SAFE,
                    verbosity=0,
                ),
            )
        )
    else:
        LOGGER.warning("Skipping XGBRegressor (not available): %s", _XGBOOST_IMPORT_ERROR)

    if HAS_CATBOOST:
        candidates.append(
            (
                "CatBoostRegressor (default)",
                "CatBoost",
                CatBoostRegressor(
                    random_seed=random_state,
                    verbose=0,
                    allow_writing_files=False,
                    thread_count=N_JOBS_SAFE,
                ),
            )
        )
    else:
        LOGGER.warning("Skipping CatBoostRegressor (not available): %s", _CATBOOST_IMPORT_ERROR)

    return candidates


def get_tuning_config(family: str, random_state: int = RANDOM_STATE) -> tuple[BaseEstimator, dict[str, Any], int]:
    """Return ``(base_estimator, param_distributions, n_iter)`` for Phase 3 tuning.

    Uses ``n_jobs=1`` / ``thread_count=1`` inside estimators when running under
    ``RandomizedSearchCV(..., n_jobs=N_JOBS_SAFE)`` to avoid oversubscription.
    """
    if family == "GradientBoosting":
        est = GradientBoostingRegressor(random_state=random_state)
        params = {
            "model__n_estimators": [400, 600, 800, 1000, 1200],
            "model__learning_rate": uniform(0.01, 0.07),
            "model__max_depth": [3, 4, 5, 6],
            "model__min_samples_leaf": [5, 10, 15, 20, 30],
            "model__subsample": [0.7, 0.8, 0.9, 1.0],
            "model__max_features": [None, "sqrt", 0.6, 0.8],
        }
        return est, params, 18

    if family == "HistGradientBoosting":
        est = HistGradientBoostingRegressor(random_state=random_state)
        params = {
            "model__loss": ["squared_error", "poisson"],
            "model__max_iter": [200, 400, 600, 800, 1000],
            "model__learning_rate": uniform(0.01, 0.09),
            "model__max_leaf_nodes": [15, 31, 63, 95],
            "model__max_depth": [None, 5, 7, 10],
            "model__min_samples_leaf": [10, 20, 30, 50],
            "model__l2_regularization": [0.0, 0.1, 1.0, 5.0, 10.0],
            "model__max_features": [0.6, 0.8, 1.0],
        }
        return est, params, 28

    if family == "XGBoost":
        if not HAS_XGBOOST:
            raise RuntimeError(f"XGBoost unavailable: {_XGBOOST_IMPORT_ERROR}")
        est = XGBRegressor(
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
            tree_method="hist",
        )
        params = {
            "model__objective": ["reg:squarederror", "reg:poisson"],
            "model__n_estimators": [300, 500, 700, 900, 1200],
            "model__learning_rate": uniform(0.01, 0.07),
            "model__max_depth": [3, 4, 5, 6, 7],
            "model__min_child_weight": [1, 3, 5, 10, 20],
            "model__subsample": [0.7, 0.8, 0.9, 1.0],
            "model__colsample_bytree": [0.6, 0.75, 0.9, 1.0],
            "model__reg_alpha": [0.0, 0.05, 0.5, 2.0, 5.0],
            "model__reg_lambda": [0.5, 1.0, 3.0, 10.0],
        }
        return est, params, 28

    if family == "CatBoost":
        if not HAS_CATBOOST:
            raise RuntimeError(f"CatBoost unavailable: {_CATBOOST_IMPORT_ERROR}")
        est = CatBoostRegressor(
            random_seed=random_state,
            verbose=0,
            allow_writing_files=False,
            bootstrap_type="Bernoulli",
            thread_count=1,
        )
        params = {
            "model__loss_function": ["RMSE", "Poisson"],
            "model__iterations": [500, 800, 1200, 1600],
            "model__learning_rate": uniform(0.02, 0.08),
            "model__depth": [4, 5, 6, 7, 8],
            "model__l2_leaf_reg": [1.0, 3.0, 5.0, 10.0, 20.0],
            "model__subsample": [0.7, 0.8, 0.9, 1.0],
            "model__rsm": [0.7, 0.85, 1.0],
        }
        return est, params, 24

    if family == "RandomForest":
        est = RandomForestRegressor(random_state=random_state, n_jobs=1)
        params = {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [None, 12, 18, 25],
            "model__min_samples_leaf": [1, 2, 4, 8],
            "model__max_features": [0.5, 0.7, "sqrt", 1.0],
        }
        return est, params, 16

    if family == "ExtraTrees":
        est = ExtraTreesRegressor(random_state=random_state, n_jobs=1)
        params = {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [None, 15, 22, 30],
            "model__min_samples_leaf": [1, 2, 4, 8],
            "model__max_features": [0.5, 0.7, "sqrt", 1.0],
        }
        return est, params, 16

    if family == "Ridge":
        est = Ridge(random_state=random_state)
        params = {"model__alpha": np.logspace(-2, 4, 25)}
        return est, params, 12

    raise ValueError(f"Unknown model family: {family}")


def build_tuned_estimator(family: str, best_params: dict[str, Any], random_state: int = RANDOM_STATE) -> BaseEstimator:
    """Instantiate a clean tuned estimator (with safe multi-threading for final CV/fit)."""
    est, _, _ = get_tuning_config(family, random_state=random_state)
    clean_params = {k.removeprefix("model__"): v for k, v in best_params.items()}
    est.set_params(**clean_params)

    # Restore multi-threading where safe for standalone fold/final fitting.
    if family in ("RandomForest", "ExtraTrees", "XGBoost"):
        est.set_params(n_jobs=N_JOBS_SAFE)
    elif family == "CatBoost":
        est.set_params(thread_count=N_JOBS_SAFE)
    return est


def compute_recency_weights(X_fold_train: pd.DataFrame, half_life_days: float) -> np.ndarray:
    """Compute exponential recency weights strictly from the training fold dates.

    Weights decay with half-life ``half_life_days`` relative to the latest date
    inside ``X_fold_train`` and are normalized to mean 1.0.
    """
    dates = pd.to_datetime(X_fold_train["dteday"])
    age_days = (dates.max() - dates).dt.days.to_numpy(dtype=float)
    weights = np.power(0.5, age_days / float(half_life_days))
    return weights / np.mean(weights)


def compute_regression_diagnostics(y_true, y_pred) -> dict[str, float]:
    """Compute comprehensive error, bias, residual, and negative-prediction metrics."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0:
        return {
            "n": 0,
            "mean_demand": np.nan,
            "mean_pred": np.nan,
            "rmse": np.nan,
            "mae": np.nan,
            "mape": np.nan,
            "r2": np.nan,
            "mean_bias": np.nan,
            "res_mean": np.nan,
            "res_std": np.nan,
            "res_median": np.nan,
            "res_q05": np.nan,
            "res_q25": np.nan,
            "res_q75": np.nan,
            "res_q95": np.nan,
            "res_min": np.nan,
            "res_max": np.nan,
            "res_iqr": np.nan,
            "max_abs_error": np.nan,
            "n_negative_preds": 0,
            "pct_negative_preds": 0.0,
        }

    # Prediction bias = pred - actual; residual = actual - pred.
    bias = yp - yt
    res = yt - yp
    q05, q25, q50, q75, q95 = np.quantile(res, [0.05, 0.25, 0.50, 0.75, 0.95])
    n_neg = int(np.sum(yp < 0))
    safe_r2 = float(r2_score(yt, yp)) if len(yt) > 1 and np.var(yt) > 0 else np.nan
    safe_mape = float(mape(yt, yp)) if np.all(yt != 0) else float(np.mean(np.abs(res[yt != 0] / yt[yt != 0])) * 100)

    return {
        "n": int(len(yt)),
        "mean_demand": float(np.mean(yt)),
        "mean_pred": float(np.mean(yp)),
        "rmse": float(root_mean_squared_error(yt, yp)),
        "mae": float(mean_absolute_error(yt, yp)),
        "mape": safe_mape,
        "r2": safe_r2,
        "mean_bias": float(np.mean(bias)),
        "res_mean": float(np.mean(res)),
        "res_std": float(np.std(res, ddof=0)),
        "res_median": float(q50),
        "res_q05": float(q05),
        "res_q25": float(q25),
        "res_q75": float(q75),
        "res_q95": float(q95),
        "res_min": float(np.min(res)),
        "res_max": float(np.max(res)),
        "res_iqr": float(q75 - q25),
        "max_abs_error": float(np.max(np.abs(res))),
        "n_negative_preds": n_neg,
        "pct_negative_preds": float(n_neg / len(yt) * 100.0),
    }


def evaluate_cv_folds(
    model_name: str,
    family: str,
    stage: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    gap: int,
    n_splits: int = N_SPLITS,
    clip_non_negative: bool = False,
    sample_weight_half_life: float | None = None,
) -> CVResult:
    """Evaluate a pipeline under chronological ``TimeSeriesSplit`` with full diagnostics."""
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    fold_rows: list[dict[str, Any]] = []
    oof_parts: list[pd.DataFrame] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(tscv.split(X_train), start=1):
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]

        fold_pipe = clone(pipeline)
        fit_params: dict[str, Any] = {}
        if sample_weight_half_life is not None:
            fit_params["model__sample_weight"] = compute_recency_weights(X_tr, sample_weight_half_life)

        t0 = time.perf_counter()
        fold_pipe.fit(X_tr, y_tr, **fit_params)
        fit_time = time.perf_counter() - t0

        y_pred = np.asarray(fold_pipe.predict(X_va), dtype=float)
        if clip_non_negative:
            y_pred = np.clip(y_pred, 0.0, None)

        diag = compute_regression_diagnostics(y_va, y_pred)
        val_seasons = X_va["season"].value_counts().sort_index().to_dict()
        fold_rows.append(
            {
                "model": model_name,
                "family": family,
                "stage": stage,
                "gap": gap,
                "fold": fold_idx,
                "train_n": int(len(tr_idx)),
                "val_n": int(len(val_idx)),
                "train_start": str(X_tr["dteday"].iloc[0]),
                "train_end": str(X_tr["dteday"].iloc[-1]),
                "val_start": str(X_va["dteday"].iloc[0]),
                "val_end": str(X_va["dteday"].iloc[-1]),
                "val_seasons": str(val_seasons),
                "fit_time_s": round(fit_time, 3),
                **diag,
            }
        )

        oof_part = X_va[["dteday", "yr", "mnth", "hr", "weekday", "holiday", "workingday", "season", "weathersit"]].copy()
        oof_part["fold"] = fold_idx
        oof_part["actual"] = y_va.to_numpy(dtype=float)
        oof_part["pred"] = y_pred
        oof_parts.append(oof_part)

    fold_df = pd.DataFrame(fold_rows)
    oof_df = pd.concat(oof_parts, ignore_index=True)

    summary = {
        "model": model_name,
        "family": family,
        "stage": stage,
        "gap": gap,
        "clip_non_negative": clip_non_negative,
        "sample_weight_half_life": sample_weight_half_life,
        "cv_rmse_mean": float(fold_df["rmse"].mean()),
        "cv_rmse_std": float(fold_df["rmse"].std(ddof=0)),
        "cv_mae_mean": float(fold_df["mae"].mean()),
        "cv_mape_mean": float(fold_df["mape"].mean()),
        "cv_r2_mean": float(fold_df["r2"].mean()),
        "cv_bias_mean": float(fold_df["mean_bias"].mean()),
        "cv_neg_preds_total": int(fold_df["n_negative_preds"].sum()),
        "total_fit_time_s": float(fold_df["fit_time_s"].sum()),
        **{f"fold_{int(r.fold)}_rmse": float(r.rmse) for r in fold_df.itertuples()},
    }
    return CVResult(
        model_name=model_name,
        family=family,
        stage=stage,
        gap=gap,
        fold_metrics=fold_df,
        oof_predictions=oof_df,
        summary=summary,
    )


def tune_model_family(
    family: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = N_SPLITS,
    gap: int = 24,
    random_state: int = RANDOM_STATE,
    n_iter_override: int | None = None,
) -> tuple[dict[str, Any], float, pd.DataFrame]:
    """Tune one model family using ``RandomizedSearchCV`` and ``TimeSeriesSplit(gap=24)``."""
    est, param_dist, default_n_iter = get_tuning_config(family, random_state=random_state)
    n_iter = n_iter_override if n_iter_override is not None else default_n_iter
    pipe = make_pipeline(est)
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        random_state=random_state,
        n_jobs=N_JOBS_SAFE,
        refit=False,
        error_score=np.nan,
        return_train_score=False,
    )

    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    cv_res = pd.DataFrame(search.cv_results_).copy()
    cv_res["family"] = family
    cv_res["cv_rmse_gap24"] = -cv_res["mean_test_score"]
    cv_res["cv_std_gap24"] = cv_res["std_test_score"]
    cv_res["params_str"] = cv_res["params"].astype(str)
    cv_res["search_elapsed_s"] = round(elapsed, 2)

    valid = cv_res.dropna(subset=["mean_test_score"])
    if valid.empty:
        raise RuntimeError(f"All {n_iter} RandomizedSearchCV trials failed for {family}.")

    best_idx = valid["mean_test_score"].idxmax()
    best_params = dict(cv_res.loc[best_idx, "params"])
    best_rmse = float(-cv_res.loc[best_idx, "mean_test_score"])

    keep_cols = [
        "family",
        "rank_test_score",
        "cv_rmse_gap24",
        "cv_std_gap24",
        "mean_fit_time",
        "search_elapsed_s",
        "params_str",
    ] + [f"split{i}_test_score" for i in range(n_splits)]
    keep_cols = [c for c in keep_cols if c in cv_res.columns]
    results_df = cv_res[keep_cols].sort_values("cv_rmse_gap24", na_position="last").reset_index(drop=True)
    for i in range(n_splits):
        col = f"split{i}_test_score"
        if col in results_df.columns:
            results_df[f"fold_{i + 1}_rmse"] = -results_df.pop(col)

    return best_params, best_rmse, results_df


def _hour_period(hr: pd.Series) -> pd.Series:
    """Match the existing notebook/features hour grouping for diagnostic reporting."""
    conditions = [
        hr.isin([0, 1, 2, 3, 4, 5]),
        hr == 6,
        hr.isin([7, 8, 9]),
        hr.isin([10, 11, 12, 13, 14, 15]),
        hr.isin([16, 17, 18, 19]),
    ]
    choices = ["night", "early_am", "am_rush", "midday", "pm_rush"]
    return pd.Series(np.select(conditions, choices, default="late_pm"), index=hr.index)


def build_segment_diagnostics(
    meta_df: pd.DataFrame,
    y_true,
    y_pred,
    dataset_label: str,
    model_label: str,
) -> pd.DataFrame:
    """Compute comprehensive diagnostics across all required segments."""
    df = meta_df.copy().reset_index(drop=True)
    df["_actual"] = np.asarray(y_true, dtype=float)
    df["_pred"] = np.asarray(y_pred, dtype=float)
    df["_is_weekend"] = df["weekday"].isin([0, 6])
    df["_hr_period"] = _hour_period(df["hr"])

    rows: list[dict[str, Any]] = []

    def _add(group_name: str, segment_label: str, mask: pd.Series) -> None:
        sub = df.loc[mask]
        diag = compute_regression_diagnostics(sub["_actual"], sub["_pred"])
        rows.append(
            {
                "dataset": dataset_label,
                "model": model_label,
                "segment_group": group_name,
                "segment": segment_label,
                **diag,
            }
        )

    # Overall
    _add("overall", "all", pd.Series(True, index=df.index))

    # Weekend vs working day (+ explicit holiday-only separation)
    _add("day_type", "working_day", df["workingday"] == 1)
    _add("day_type", "weekend_all", df["_is_weekend"])
    _add("day_type", "holiday_non_weekend", (df["holiday"] == 1) & (~df["_is_weekend"]))
    _add("day_type", "non_working_day_combined", df["workingday"] == 0)

    # Saturday vs Sunday vs Mon-Fri
    _add("weekend_day", "saturday", df["weekday"] == 6)
    _add("weekend_day", "sunday", df["weekday"] == 0)
    _add("weekend_day", "mon_to_fri", ~df["_is_weekend"])

    # Holiday vs non-holiday
    _add("holiday", "holiday", df["holiday"] == 1)
    _add("holiday", "non_holiday", df["holiday"] == 0)

    # Night hours (0-5) vs remaining hours (6-23)
    _add("night_vs_rest", "night_0_5", df["hr"].isin([0, 1, 2, 3, 4, 5]))
    _add("night_vs_rest", "remaining_6_23", ~df["hr"].isin([0, 1, 2, 3, 4, 5]))

    # Period buckets
    for period in ["night", "early_am", "am_rush", "midday", "pm_rush", "late_pm"]:
        _add("hr_category", period, df["_hr_period"] == period)

    # Individual hours 0-23
    for h in range(24):
        _add("hour", f"hr_{h:02d}", df["hr"] == h)

    # Day type x hour period (reveals weekend peak & night effects)
    for is_wknd, prefix in [(False, "weekday_or_hol"), (True, "weekend")]:
        for period in ["night", "early_am", "am_rush", "midday", "pm_rush", "late_pm"]:
            _add("daytype_x_period", f"{prefix}_{period}", (df["_is_weekend"] == is_wknd) & (df["_hr_period"] == period))

    # Each season (1-4)
    for s in [1, 2, 3, 4]:
        _add("season", SEASON_LABELS[s], df["season"] == s)

    return pd.DataFrame(rows)


def compute_fold_wins(candidate_folds: pd.DataFrame, baseline_folds: pd.DataFrame) -> tuple[int, list[float]]:
    """Count folds where candidate RMSE < baseline RMSE and return per-fold deltas."""
    merged = candidate_folds[["fold", "rmse"]].merge(
        baseline_folds[["fold", "rmse"]], on="fold", suffixes=("_cand", "_base")
    )
    deltas = (merged["rmse_cand"] - merged["rmse_base"]).tolist()
    wins = int(np.sum(np.array(deltas) < 0))
    return wins, [round(float(d), 3) for d in deltas]


def save_optimized_model(model: Any, save_path: Path = DEFAULT_OPTIMIZED_MODEL_PATH) -> Path:
    """Persist optimized candidate model while refusing to overwrite ``models/model.joblib``."""
    resolved_save = save_path.resolve()
    resolved_baseline = MODEL_PATH.resolve()
    if resolved_save == resolved_baseline:
        raise ValueError(
            f"Refusing to overwrite protected baseline artifact at {resolved_baseline}. "
            "Specify a separate path such as models/optimized_model.joblib."
        )
    resolved_save.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, resolved_save)
    return resolved_save


def evaluate_final_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Compute final test metrics including MAE, bias, negative count, and 95% RMSE CI."""
    if isinstance(model, ClippedPipeline):
        y_pred = model.predict(X_test)
        diag = compute_regression_diagnostics(y_test, y_pred)
        low, high = rmse_confidence_interval(y_test, y_pred)
        return {**diag, "rmse_ci_95": [low, high]}

    base_metrics = evaluate(model, X_test, y_test)
    y_pred = model.predict(X_test)
    diag = compute_regression_diagnostics(y_test, y_pred)
    return {**diag, "rmse_ci_95": list(base_metrics["rmse_ci_95"])}


def generate_diagnostic_plots(
    comparison_df: pd.DataFrame,
    fold_df_gap24: pd.DataFrame,
    baseline_name: str,
    selected_name: str,
    cv_diag_df: pd.DataFrame,
    test_diag_df: pd.DataFrame,
    cv_oof_selected: pd.DataFrame,
    phase5_df: pd.DataFrame,
    output_dir: Path,
) -> list[str]:
    """Generate diagnostic PNG figures under ``output_dir`` and return filenames."""
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    plt.rcParams.update(
        {
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
        }
    )

    # 1. Model CV Comparison (gap=0 vs gap=24)
    comp_valid = comparison_df.dropna(subset=["cv_rmse_gap24_mean"]).sort_values("cv_rmse_gap24_mean")
    if not comp_valid.empty:
        fig, ax = plt.subplots(figsize=(11, max(4.5, 0.52 * len(comp_valid) + 1.5)))
        y_pos = np.arange(len(comp_valid))
        h = 0.36
        ax.barh(y_pos + h / 2, comp_valid["cv_rmse_gap24_mean"], h, label="gap=24 (primary)", color="#045a8d")
        ax.barh(y_pos - h / 2, comp_valid["cv_rmse_gap0_mean"], h, label="gap=0", color="#d95f0e")
        base_row = comp_valid[comp_valid["model"] == baseline_name]
        if not base_row.empty:
            ax.axvline(float(base_row["cv_rmse_gap24_mean"].iloc[0]), color="#045a8d", ls="--", lw=1.0, alpha=0.65)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(comp_valid["model"], fontsize=8.5)
        ax.invert_yaxis()
        ax.set(
            title="Chronological 5-Fold TimeSeriesSplit CV RMSE: All Models (train_df only)",
            xlabel="CV RMSE (bikes/hour, lower is better)",
        )
        ax.legend(loc="lower right", fontsize=9)
        plt.tight_layout()
        fname = "cv_model_comparison.png"
        fig.savefig(output_dir / fname, bbox_inches="tight")
        plt.close(fig)
        created.append(fname)

    # 2. Fold-by-fold consistency (gap=24): Baseline vs Selected (+ top others)
    models_to_plot = [baseline_name]
    if selected_name != baseline_name:
        models_to_plot.append(selected_name)
    top_others = (
        fold_df_gap24.groupby("model")["rmse"].mean().sort_values().index.tolist()
    )
    for m in top_others:
        if m not in models_to_plot and len(models_to_plot) < 4:
            models_to_plot.append(m)

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    colors = ["#7f8c8d", "#2ca02c", "#2b8cbe", "#d95f0e"]
    for idx, m in enumerate(models_to_plot):
        sub = fold_df_gap24[fold_df_gap24["model"] == m].sort_values("fold")
        if not sub.empty:
            ls = "--" if m == baseline_name else "-"
            lw = 2.4 if m == selected_name else 1.7
            ax.plot(sub["fold"], sub["rmse"], marker="o", ls=ls, lw=lw, color=colors[idx % len(colors)], label=m)
    ax.set(
        title="Fold-by-Fold RMSE Consistency (TimeSeriesSplit gap=24)",
        xlabel="Fold (chronological expanding window)",
        ylabel="Validation RMSE (bikes/hour)",
        xticks=[1, 2, 3, 4, 5],
    )
    ax.legend(fontsize=8.3)
    plt.tight_layout()
    fname = "fold_consistency_gap24.png"
    fig.savefig(output_dir / fname, bbox_inches="tight")
    plt.close(fig)
    created.append(fname)

    # 3. Weekend vs Working Day & Saturday vs Sunday (CV OOF + Test)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, ddf, title in [
        (axes[0], cv_diag_df[cv_diag_df["model"] == selected_name], f"CV OOF gap=24 ({selected_name})"),
        (axes[1], test_diag_df[test_diag_df["model"] == selected_name], f"Test Set ({selected_name})"),
    ]:
        segs = [
            ("working_day", "day_type"),
            ("weekend_all", "day_type"),
            ("saturday", "weekend_day"),
            ("sunday", "weekend_day"),
            ("holiday", "holiday"),
            ("non_holiday", "holiday"),
        ]
        labels, rmses, biases = [], [], []
        for seg, grp in segs:
            r = ddf[(ddf["segment_group"] == grp) & (ddf["segment"] == seg)]
            if not r.empty:
                labels.append(seg)
                rmses.append(float(r["rmse"].iloc[0]))
                biases.append(float(r["mean_bias"].iloc[0]))
        x = np.arange(len(labels))
        bars = ax.bar(x, rmses, color=["#2b8cbe", "#d95f0e", "#e67e22", "#c0392b", "#6a51a3", "#8c8c8c"])
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
        ax.set(title=title, ylabel="RMSE (bikes/hour)")
    plt.suptitle("Day-Type, Weekend & Holiday Performance", y=1.02, fontsize=11)
    plt.tight_layout()
    fname = "weekend_holiday_diagnostics.png"
    fig.savefig(output_dir / fname, bbox_inches="tight")
    plt.close(fig)
    created.append(fname)

    # 4. Night-time & Hourly Error Profile (Baseline vs Selected on CV OOF gap=24)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
    for m, col, ls in [(baseline_name, "#7f8c8d", "--"), (selected_name, "#045a8d", "-")]:
        hr_sub = cv_diag_df[(cv_diag_df["model"] == m) & (cv_diag_df["segment_group"] == "hour")].copy()
        if not hr_sub.empty:
            hr_sub["h"] = hr_sub["segment"].str.replace("hr_", "").astype(int)
            hr_sub = hr_sub.sort_values("h")
            axes[0].plot(hr_sub["h"], hr_sub["rmse"], marker="o", ms=3.5, ls=ls, color=col, label=m)
            axes[1].plot(hr_sub["h"], hr_sub["mean_bias"], marker="o", ms=3.5, ls=ls, color=col, label=m)
    for ax in axes:
        ax.axvspan(-0.4, 5.4, color="#6a51a3", alpha=0.10, label="Night (0-5h)")
        ax.set_xticks(range(0, 24, 2))
        ax.set_xlabel("Hour of day")
    axes[0].set(title="Hourly RMSE (CV OOF gap=24)", ylabel="RMSE (bikes/hour)")
    axes[1].axhline(0, color="black", lw=0.9, ls=":")
    axes[1].set(title="Hourly Mean Bias: pred - actual (CV OOF gap=24)", ylabel="Bias (bikes/hour)")
    axes[0].legend(fontsize=7.8)
    plt.tight_layout()
    fname = "night_and_hourly_diagnostics.png"
    fig.savefig(output_dir / fname, bbox_inches="tight")
    plt.close(fig)
    created.append(fname)

    # 5. Seasonal Generalization (CV OOF covers ALL 4 seasons; test misses season 2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    seasons = [SEASON_LABELS[s] for s in [1, 2, 3, 4]]
    x = np.arange(len(seasons))
    w = 0.36
    cv_s_base = [
        float(cv_diag_df[(cv_diag_df["model"] == baseline_name) & (cv_diag_df["segment"] == s)]["rmse"].iloc[0])
        for s in seasons
    ]
    cv_s_sel = [
        float(cv_diag_df[(cv_diag_df["model"] == selected_name) & (cv_diag_df["segment"] == s)]["rmse"].iloc[0])
        for s in seasons
    ]
    axes[0].bar(x - w / 2, cv_s_base, w, label=baseline_name, color="#95a5a6")
    axes[0].bar(x + w / 2, cv_s_sel, w, label=selected_name, color="#2ca02c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seasons, rotation=18, ha="right", fontsize=8.3)
    axes[0].set(title="Seasonal RMSE on CV OOF gap=24 (all 4 seasons covered)", ylabel="RMSE (bikes/hour)")
    axes[0].legend(fontsize=7.8)

    te_s_base, te_s_sel = [], []
    for s in seasons:
        rb = test_diag_df[(test_diag_df["model"] == baseline_name) & (test_diag_df["segment"] == s)]["rmse"]
        rs = test_diag_df[(test_diag_df["model"] == selected_name) & (test_diag_df["segment"] == s)]["rmse"]
        te_s_base.append(0.0 if rb.empty or pd.isna(rb.iloc[0]) else float(rb.iloc[0]))
        te_s_sel.append(0.0 if rs.empty or pd.isna(rs.iloc[0]) else float(rs.iloc[0]))
    axes[1].bar(x - w / 2, te_s_base, w, label=baseline_name, color="#95a5a6")
    axes[1].bar(x + w / 2, te_s_sel, w, label=selected_name, color="#045a8d")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s if "2_" not in s else "2_summer (n=0 in test)" for s in seasons], rotation=18, ha="right", fontsize=8.0)
    axes[1].set(title="Seasonal RMSE on Held-Out Test Set", ylabel="RMSE (bikes/hour)")
    axes[1].legend(fontsize=7.8)
    plt.tight_layout()
    fname = "seasonal_generalization.png"
    fig.savefig(output_dir / fname, bbox_inches="tight")
    plt.close(fig)
    created.append(fname)

    # 6. Night residual distribution & Phase 5 controlled experiments
    if not phase5_df.empty and not cv_oof_selected.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
        night_oof = cv_oof_selected[cv_oof_selected["hr"].isin([0, 1, 2, 3, 4, 5])]
        res_night = night_oof["actual"] - night_oof["pred"]
        axes[0].hist(res_night, bins=45, color="#6a51a3", alpha=0.8, edgecolor="white")
        axes[0].axvline(0, color="black", ls="--", lw=1.0)
        axes[0].axvline(res_night.mean(), color="#d95f0e", ls="-", lw=1.4, label=f"Mean={res_night.mean():.1f}")
        axes[0].set(
            title=f"Night (0-5h) Residual Distribution — CV OOF ({selected_name})",
            xlabel="Residual (actual - pred, bikes/hour)",
            ylabel="Count",
        )
        axes[0].legend(fontsize=8.5)

        p5 = phase5_df.sort_values("cv_rmse_gap24_mean")
        y_p = np.arange(len(p5))
        bars = axes[1].barh(y_p, p5["cv_rmse_gap24_mean"], color="#2b8cbe")
        axes[1].bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        axes[1].set_yticks(y_p)
        axes[1].set_yticklabels(p5["experiment"], fontsize=8.3)
        axes[1].invert_yaxis()
        axes[1].set(title="Phase 5: Clipping & Recency Weighting (CV gap=24)", xlabel="CV RMSE (bikes/hour)")
        plt.tight_layout()
        fname = "night_residuals_and_phase5.png"
        fig.savefig(output_dir / fname, bbox_inches="tight")
        plt.close(fig)
        created.append(fname)

    return created
