"""Smoke tests for Bike-Sharing Demand Forecasting dashboard utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard_utils import (
    MODEL_SPEC_MAP,
    build_unified_model_table,
    categorize_demand,
    compute_dataset_kpis,
    compute_weather_error_table,
    evaluate_loaded_model,
    extract_model_feature_importance,
    get_best_recorded_headline,
    get_demand_thresholds,
    get_train_test_splits,
    list_model_status,
    load_full_dataset,
    load_lag_dataset,
    load_model_artifact,
    load_report_artifacts,
    predict_day_profile,
    predict_demand,
    prepare_prediction_row,
    resolve_historical_lags,
)
from src.features import build_preprocessing


@pytest.fixture(scope="module")
def dataset_bundle():
    df = load_full_dataset()
    df_lag = load_lag_dataset()
    train_df, test_df, X_train, y_train, X_test, y_test = get_train_test_splits(df_lag)
    return df, df_lag, train_df, test_df, X_train, y_train, X_test, y_test


def test_data_loading_and_kpis(dataset_bundle):
    df = dataset_bundle[0]
    kpis = compute_dataset_kpis(df)
    assert kpis["total_records"] == 17379
    assert kpis["missing_hours"] == 165
    assert kpis["null_count"] == 0
    assert kpis["date_start"] == "2011-01-01"
    assert kpis["date_end"] == "2012-12-31"
    assert kpis["max_hourly"] == 977


def test_lag_resolution_matches_pipeline_and_no_future_invention(dataset_bundle):
    _, df_lag, _, test_df, _, _, _, _ = dataset_bundle
    sample = test_df.iloc[120]
    lags = resolve_historical_lags(df_lag, sample["dteday"], int(sample["hr"]))

    assert lags["lag_168h"] == pytest.approx(sample["lag_168h"], nan_ok=True)
    assert lags["rolling_mean_24h"] == pytest.approx(sample["rolling_mean_24h"], nan_ok=True)
    assert lags["actual_cnt"] == pytest.approx(sample["cnt"])

    # Far-future date beyond dataset history must return NaN (never invent counts)
    future_lags = resolve_historical_lags(df_lag, "2013-06-15", 17)
    assert np.isnan(future_lags["lag_168h"])
    assert np.isnan(future_lags["rolling_mean_24h"])
    assert future_lags["actual_cnt"] is None
    assert not future_lags["has_exact_lag_168h"]
    assert not future_lags["has_rolling_24h"]


def test_prepare_prediction_row_schema_and_validation(dataset_bundle):
    _, df_lag, _, test_df, X_train, _, _, _ = dataset_bundle
    sample = test_df.iloc[50]
    lags = resolve_historical_lags(df_lag, sample["dteday"], int(sample["hr"]))

    row = prepare_prediction_row(
        target_date=sample["dteday"],
        hour=int(sample["hr"]),
        season=int(sample["season"]),
        weathersit=int(sample["weathersit"]),
        temp_norm=float(sample["temp"]),
        hum_norm=float(sample["hum"]),
        windspeed_norm=float(sample["windspeed"]),
        workingday=int(sample["workingday"]),
        holiday=int(sample["holiday"]),
        lag_values=lags,
        reference_columns=list(X_train.columns),
    )
    assert list(row.columns) == list(X_train.columns)
    assert "cnt" not in row.columns
    assert "casual" not in row.columns
    assert "registered" not in row.columns
    assert "instant" not in row.columns

    with pytest.raises(ValueError, match="holiday"):
        prepare_prediction_row(
            target_date="2012-10-08",
            hour=9,
            season=4,
            weathersit=1,
            temp_norm=0.5,
            hum_norm=0.5,
            windspeed_norm=0.2,
            workingday=1,
            holiday=1,
            lag_values=lags,
        )

    with pytest.raises(ValueError, match="Hour"):
        prepare_prediction_row(
            target_date="2012-10-08",
            hour=25,
            season=4,
            weathersit=1,
            temp_norm=0.5,
            hum_norm=0.5,
            windspeed_norm=0.2,
            workingday=1,
            holiday=0,
            lag_values=lags,
        )


def test_missing_model_artifact_handled_gracefully(tmp_path, monkeypatch):
    statuses = list_model_status()
    assert len(statuses) == 3
    assert all("repro_command" in s for s in statuses)

    # Unknown key
    model, err = load_model_artifact("nonexistent_model_key")
    assert model is None
    assert err is not None and "Unknown model key" in err

    # Existing key pointing to missing file
    fake_path = tmp_path / "missing.joblib"
    spec = MODEL_SPEC_MAP["baseline"]
    patched = spec.__class__(**{**spec.__dict__, "path": fake_path})
    monkeypatch.setitem(MODEL_SPEC_MAP, "baseline", patched)
    model, err = load_model_artifact("baseline")
    assert model is None
    assert err is not None and "not found" in err.lower()


def test_reports_loading_and_comparison_table():
    reports = load_report_artifacts()
    tbl = build_unified_model_table(reports)
    assert not tbl.empty
    assert "CV RMSE (gap=24)" in tbl.columns
    assert "Test RMSE" in tbl.columns
    headline = get_best_recorded_headline(reports)
    assert headline is not None
    assert "Blend" in headline["model_name"]
    assert headline["test_rmse"] is not None


def test_prediction_eval_and_importance_with_tiny_in_memory_pipeline(dataset_bundle):
    _, df_lag, train_df, test_df, X_train, y_train, X_test, y_test = dataset_bundle

    # Tiny in-memory pipeline (does NOT touch models/ or overwrite any artifact)
    pipe = Pipeline(
        [
            ("preprocessing", build_preprocessing()),
            ("model", GradientBoostingRegressor(n_estimators=5, max_depth=3, random_state=42)),
        ]
    )
    pipe.fit(X_train.iloc[:400], y_train.iloc[:400])

    thresholds = get_demand_thresholds(train_df)
    cat = categorize_demand(thresholds["low_max"] - 10, thresholds)
    assert cat["label"] == "Low Demand"

    sample = test_df.iloc[10]
    lags = resolve_historical_lags(df_lag, sample["dteday"], int(sample["hr"]))
    row = prepare_prediction_row(
        target_date=sample["dteday"],
        hour=int(sample["hr"]),
        season=int(sample["season"]),
        weathersit=int(sample["weathersit"]),
        temp_norm=float(sample["temp"]),
        hum_norm=float(sample["hum"]),
        windspeed_norm=float(sample["windspeed"]),
        workingday=int(sample["workingday"]),
        holiday=int(sample["holiday"]),
        lag_values=lags,
        reference_columns=list(X_train.columns),
    )
    pred = predict_demand(pipe, row, thresholds)
    assert pred["prediction"] >= 0.0
    assert pred["category"]["label"] in {"Low Demand", "Moderate Demand", "High Demand", "Peak Demand"}

    day_prof = predict_day_profile(pipe, df_lag, sample["dteday"])
    assert not day_prof.empty
    assert {"hr", "actual", "predicted", "error"}.issubset(day_prof.columns)

    metrics, pred_df, seg_df = evaluate_loaded_model(pipe, test_df.iloc[:120], X_test.iloc[:120], y_test.iloc[:120])
    assert metrics["n"] == 120
    assert len(pred_df) == 120
    assert not seg_df.empty
    w_tbl = compute_weather_error_table(pred_df)
    assert not w_tbl.empty

    imp = extract_model_feature_importance(pipe, X_test.iloc[:120], y_test.iloc[:120])
    assert "Built-in" in imp["method"]
    assert len(imp["table"]) >= 25
    assert imp["table"]["share_pct"].sum() == pytest.approx(100.0, rel=1e-3)
