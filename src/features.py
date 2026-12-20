"""Feature engineering and the preprocessing pipeline.

Two ideas drive the feature design:

1. **Cyclical encoding.** Hour, month and weekday are *circular* (hour 23 is as
   close to hour 0 as hour 1 is). Encoding them as ``sin``/``cos`` pairs lets the
   model treat them as the continuous cycles they are, instead of as arbitrary
   integers.
2. **Domain features.** A rush-hour flag and a temperature/humidity interaction
   give the model business-aware signals it cannot easily learn from raw columns.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# The bike-sharing system started on this date; used to measure long-term growth.
SYSTEM_START = pd.Timestamp("2011-01-01")
# Commuting peak hours on working days.
RUSH_HOURS = [8, 9, 17, 18]
MIDDAY_HOURS = [12, 13, 14]
AM_RUSH_HOURS = [7, 8, 9]
PM_RUSH_HOURS = [17, 18, 19]
WEEKEND_PEAK_HOURS = [11, 12, 13, 14, 15, 16, 17]


def _classify_hour(hr: pd.Series) -> np.ndarray:
    """Group hours of day into meaningful demand periods."""
    conditions = [
        hr.isin([0, 1, 2, 3, 4, 5]),
        hr == 6,
        hr.isin([7, 8, 9]),
        hr.isin([10, 11, 12, 13, 14, 15]),
        hr.isin([16, 17, 18, 19]),
    ]
    choices = ["night", "early_am", "am_rush", "midday", "pm_rush"]
    return np.select(conditions, choices, default="late_pm")


def add_time_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical encodings, a growth trend and interaction features.

    Stateless and side-effect free, so it is safe to wrap in a
    :class:`~sklearn.preprocessing.FunctionTransformer` inside a pipeline.
    All existing features are preserved and new candidate features are added
    without using ``casual``, ``registered``, ``cnt``, or future rows.
    """
    X = X.copy()
    dt = pd.to_datetime(X["dteday"])

    # --- Existing features (preserved unchanged) ---
    # Cyclical encoding of circular time variables.
    X["hr_sin"] = np.sin(2 * np.pi * X["hr"] / 24)
    X["hr_cos"] = np.cos(2 * np.pi * X["hr"] / 24)
    X["mnth_sin"] = np.sin(2 * np.pi * X["mnth"] / 12)
    X["mnth_cos"] = np.cos(2 * np.pi * X["mnth"] / 12)
    X["weekday_sin"] = np.sin(2 * np.pi * X["weekday"] / 7)
    X["weekday_cos"] = np.cos(2 * np.pi * X["weekday"] / 7)

    # Long-term growth: ridership rose steadily over the two years of data.
    X["days_since_start"] = (dt - SYSTEM_START).dt.days

    # Existing domain features.
    X["is_workday_rush"] = (
        (X["workingday"] == 1) & (X["hr"].isin(RUSH_HOURS))
    ).astype(int)
    X["is_workday_midday"] = (
        (X["workingday"] == 1) & (X["hr"].isin(MIDDAY_HOURS))
    ).astype(int)
    # "Pleasantness": warm and dry weather drives rentals.
    X["temp_x_hum"] = X["temp"] * (1 - X["hum"])

    # --- New stateless engineered features ---
    # 1. Weekend indicator (Saturday=6, Sunday=0; distinct from holiday).
    X["is_weekend"] = X["weekday"].isin([0, 6]).astype(int)

    # 2. Detailed hourly demand category (selected by TimeSeriesSplit CV).
    X["hr_category"] = _classify_hour(X["hr"])

    # 3. Day-of-year cyclical encoding (uses 365.25 to account for leap year 2012).
    doy = dt.dt.dayofyear
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # 4. Temperature vs. feels-like temperature gap.
    X["temp_diff"] = X["temp"] - X["atemp"]

    # 5. Zero-windspeed indicator (flags the 12.5% zero-inflated windspeed rows).
    X["is_zero_windspeed"] = (X["windspeed"] == 0).astype(int)

    # 6. Weather and temperature interaction features.
    X["temp_x_windspeed"] = X["temp"] * (1 - X["windspeed"])
    X["hum_x_windspeed"] = X["hum"] * X["windspeed"]
    X["hum_x_weathersit"] = X["hum"] * X["weathersit"]
    X["temp_x_pleasant"] = X["temp"] * (1 - X["hum"]) * (1 - X["windspeed"])
    X["is_adverse_weather"] = (X["weathersit"] >= 3).astype(int)

    # 7. Additional working-day and hourly interaction features.
    X["is_workday_am_rush"] = (
        (X["workingday"] == 1) & (X["hr"].isin(AM_RUSH_HOURS))
    ).astype(int)
    X["is_workday_pm_rush"] = (
        (X["workingday"] == 1) & (X["hr"].isin(PM_RUSH_HOURS))
    ).astype(int)
    X["is_weekend_peak"] = (
        (X["workingday"] == 0) & (X["hr"].isin(WEEKEND_PEAK_HOURS))
    ).astype(int)
    X["workday_x_hr_sin"] = X["workingday"] * X["hr_sin"]
    X["workday_x_hr_cos"] = X["workingday"] * X["hr_cos"]
    X["workday_x_temp"] = X["workingday"] * X["temp"]

    return X


# Categorical variables: the relationship with demand is non-linear, so one-hot.
# `hr_category` improved TimeSeriesSplit CV RMSE (see notebooks/01_analysis.ipynb).
ONEHOT_COLS = ["season", "weathersit", "hr_category"]
# Already-binary, normalized or engineered features passed through untouched.
# Added features selected strictly via TimeSeriesSplit CV on train_df:
#   - is_workday_am_rush, is_workday_pm_rush (-1.25 RMSE alone)
#   - workday_x_temp (-1.76 RMSE combined with hr_category + split rush flags)
# Other engineered candidates (is_weekend, doy_sin/cos, temp_diff,
# is_zero_windspeed, weather interactions, is_weekend_peak, workday_x_hr_sin/cos)
# remain computed in add_time_features() for analysis/reproducibility, but are
# excluded from the active model matrix because they hurt or added variance on CV.
PASSTHROUGH_COLS = [
    "yr", "holiday", "workingday",
    "hr_sin", "hr_cos", "mnth_sin", "mnth_cos", "weekday_sin", "weekday_cos",
    "is_workday_rush", "is_workday_midday", "temp_x_hum",
    "is_workday_am_rush", "is_workday_pm_rush", "workday_x_temp",
    "temp", "hum", "windspeed",
]
# Unbounded numeric trend -> standardize.
SCALE_COLS = ["days_since_start"]


def build_preprocessing() -> Pipeline:
    """Build the full preprocessing pipeline (feature engineering + encoding).

    Fitting happens inside cross-validation/training, so each fold is preprocessed
    using only its own training data - no leakage from validation or test folds.
    """
    column_transformer = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ONEHOT_COLS),
            ("pass", "passthrough", PASSTHROUGH_COLS),
            ("num", StandardScaler(), SCALE_COLS),
        ]
    )
    return Pipeline(
        [
            ("add_features", FunctionTransformer(add_time_features)),
            ("column_transformer", column_transformer),
        ]
    )
