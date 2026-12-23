"""Controlled follow-up experiment: early_stopping=False & weighted blending.

Investigates whether combining Poisson HistGradientBoostingRegressor (with
``early_stopping=False``) and the already-tuned squared-error CatBoost and
GradientBoosting models improves peak-hour (``pm_rush``) accuracy without
sacrificing night-time, MAPE, or non-negative prediction improvements.

Strictly preserves all existing Tanisha files, ``src/model_optimization.py``,
``run_optimization.py``, ``models/model.joblib``, and ``models/optimized_model.joblib``.

Run from the repository root:

    python run_blend_experiment.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, VotingRegressor

from src.evaluate import rmse_confidence_interval
from src.model_optimization import (
    BASELINE_NAME,
    DEFAULT_OPTIMIZED_MODEL_PATH,
    N_SPLITS,
    RANDOM_STATE,
    ClippedPipeline,
    build_baseline_pipeline,
    build_segment_diagnostics,
    build_tuned_estimator,
    compute_fold_wins,
    compute_regression_diagnostics,
    evaluate_cv_folds,
    make_pipeline,
    prepare_dataset,
)
from src.train import MODEL_PATH

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("run_blend_experiment")

PROJECT_ROOT = Path(__file__).resolve().parent
PREV_SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_optimization" / "summary.json"
BLEND_REPORT_DIR = PROJECT_ROOT / "reports" / "blend_experiment"
BLEND_MODEL_PATH = PROJECT_ROOT / "models" / "blend_model.joblib"

PROTECTED_ARTIFACTS = {
    MODEL_PATH.resolve(),
    DEFAULT_OPTIMIZED_MODEL_PATH.resolve(),
}

# Display names
HGBR_AUTO_NAME = "HGBR (tuned, poisson, es='auto')"
HGBR_NOES_NAME = "HGBR (tuned, poisson, es=False)"
CAT_NAME = "CatBoost (tuned, RMSE)"
GBR_TUNED_NAME = "GBR (tuned, squared_error)"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _save_blend_artifact(model: Any, save_path: Path = BLEND_MODEL_PATH) -> Path:
    resolved = save_path.resolve()
    if resolved in PROTECTED_ARTIFACTS:
        raise ValueError(f"Refusing to overwrite protected model artifact: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, resolved)
    return resolved


def _load_previous_tuned_params() -> dict[str, dict[str, Any]]:
    data = json.loads(PREV_SUMMARY_PATH.read_text(encoding="utf-8"))
    return data["tuned_best_params"]


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in params.items():
        clean_k = k.removeprefix("model__")
        out[clean_k] = float(v) if isinstance(v, (np.floating,)) else v
    return out


def _generate_simplex_grid(step: float = 0.1) -> list[tuple[float, float, float]]:
    """Generate all non-negative (w_hgbr, w_cat, w_gbr) summing to 1.0."""
    n = int(round(1.0 / step))
    grid = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            grid.append((round(i * step, 4), round(j * step, 4), round(k * step, 4)))
    return grid


def _eval_blend_on_oof(
    oof_base: pd.DataFrame,
    preds_matrix: np.ndarray,
    weights: tuple[float, float, float],
    clip_non_negative: bool = False,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Evaluate fixed weights on aligned CV OOF predictions across all 5 folds."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    y_pred = preds_matrix @ w
    if clip_non_negative:
        y_pred = np.clip(y_pred, 0.0, None)

    fold_rows = []
    for f in sorted(oof_base["fold"].unique()):
        mask = (oof_base["fold"] == f).to_numpy()
        d = compute_regression_diagnostics(oof_base.loc[mask, "actual"], y_pred[mask])
        d["fold"] = int(f)
        fold_rows.append(d)
    fold_df = pd.DataFrame(fold_rows)

    # Key segment checks on full OOF
    night_mask = oof_base["hr"].isin([0, 1, 2, 3, 4, 5]).to_numpy()
    pm_rush_mask = oof_base["hr"].isin([16, 17, 18, 19]).to_numpy()
    weekend_mask = oof_base["weekday"].isin([0, 6]).to_numpy()
    d_all = compute_regression_diagnostics(oof_base["actual"], y_pred)
    d_night = compute_regression_diagnostics(oof_base.loc[night_mask, "actual"], y_pred[night_mask])
    d_pm = compute_regression_diagnostics(oof_base.loc[pm_rush_mask, "actual"], y_pred[pm_rush_mask])
    d_wknd = compute_regression_diagnostics(oof_base.loc[weekend_mask, "actual"], y_pred[weekend_mask])

    summary = {
        "cv_rmse_mean": float(fold_df["rmse"].mean()),
        "cv_rmse_std": float(fold_df["rmse"].std(ddof=0)),
        "cv_mae_mean": float(fold_df["mae"].mean()),
        "cv_mape_mean": float(fold_df["mape"].mean()),
        "cv_r2_mean": float(fold_df["r2"].mean()),
        "cv_bias_mean": float(fold_df["mean_bias"].mean()),
        "cv_neg_preds_total": int(fold_df["n_negative_preds"].sum()),
        "oof_overall_rmse": d_all["rmse"],
        "oof_overall_mape": d_all["mape"],
        "oof_night_rmse": d_night["rmse"],
        "oof_night_mape": d_night["mape"],
        "oof_night_neg": d_night["n_negative_preds"],
        "oof_pm_rush_rmse": d_pm["rmse"],
        "oof_pm_rush_bias": d_pm["mean_bias"],
        "oof_weekend_rmse": d_wknd["rmse"],
        **{f"fold_{int(r.fold)}_rmse": float(r.rmse) for r in fold_df.itertuples()},
    }
    return y_pred, fold_df, summary


def _make_summary_row(
    name: str,
    kind: str,
    weights: tuple[float, float, float] | None,
    clip_flag: bool,
    fold_df_g24: pd.DataFrame,
    summary_g24: dict[str, Any],
    base_fold_g24: pd.DataFrame,
    hgbr_auto_fold_g24: pd.DataFrame,
    summary_g0: dict[str, Any] | None = None,
) -> dict[str, Any]:
    w_base, d_base = compute_fold_wins(fold_df_g24, base_fold_g24)
    w_auto, d_auto = compute_fold_wins(fold_df_g24, hgbr_auto_fold_g24)
    row = {
        "model": name,
        "kind": kind,
        "weights_hgbr_cat_gbr": "" if weights is None else str(weights),
        "clip_non_negative": clip_flag,
        "cv_rmse_gap24_mean": summary_g24["cv_rmse_mean"],
        "cv_rmse_gap24_std": summary_g24["cv_rmse_std"],
        "cv_mae_gap24_mean": summary_g24["cv_mae_mean"],
        "cv_mape_gap24_mean": summary_g24["cv_mape_mean"],
        "cv_r2_gap24_mean": summary_g24["cv_r2_mean"],
        "cv_bias_gap24_mean": summary_g24["cv_bias_mean"],
        "cv_neg_preds_gap24": summary_g24["cv_neg_preds_total"],
        "oof_night_rmse": summary_g24["oof_night_rmse"],
        "oof_night_mape": summary_g24["oof_night_mape"],
        "oof_pm_rush_rmse": summary_g24["oof_pm_rush_rmse"],
        "oof_pm_rush_bias": summary_g24["oof_pm_rush_bias"],
        "oof_weekend_rmse": summary_g24["oof_weekend_rmse"],
        "delta_vs_baseline_g24": summary_g24["cv_rmse_mean"] - float(base_fold_g24["rmse"].mean()),
        "delta_vs_hgbr_auto_g24": summary_g24["cv_rmse_mean"] - float(hgbr_auto_fold_g24["rmse"].mean()),
        "wins_vs_baseline_g24": w_base,
        "wins_vs_hgbr_auto_g24": w_auto,
        "fold_deltas_vs_baseline_g24": str(d_base),
        "fold_deltas_vs_hgbr_auto_g24": str(d_auto),
        "cv_rmse_gap0_mean": np.nan if summary_g0 is None else summary_g0["cv_rmse_mean"],
        "cv_rmse_gap0_std": np.nan if summary_g0 is None else summary_g0["cv_rmse_std"],
    }
    for f in range(1, N_SPLITS + 1):
        row[f"fold_{f}_rmse_g24"] = summary_g24[f"fold_{f}_rmse"]
    return row


def _eval_member_summary_from_oof(oof_df: pd.DataFrame, fold_df: pd.DataFrame) -> dict[str, Any]:
    night_mask = oof_df["hr"].isin([0, 1, 2, 3, 4, 5]).to_numpy()
    pm_rush_mask = oof_df["hr"].isin([16, 17, 18, 19]).to_numpy()
    weekend_mask = oof_df["weekday"].isin([0, 6]).to_numpy()
    d_night = compute_regression_diagnostics(oof_df.loc[night_mask, "actual"], oof_df.loc[night_mask, "pred"])
    d_pm = compute_regression_diagnostics(oof_df.loc[pm_rush_mask, "actual"], oof_df.loc[pm_rush_mask, "pred"])
    d_wknd = compute_regression_diagnostics(oof_df.loc[weekend_mask, "actual"], oof_df.loc[weekend_mask, "pred"])
    return {
        "cv_rmse_mean": float(fold_df["rmse"].mean()),
        "cv_rmse_std": float(fold_df["rmse"].std(ddof=0)),
        "cv_mae_mean": float(fold_df["mae"].mean()),
        "cv_mape_mean": float(fold_df["mape"].mean()),
        "cv_r2_mean": float(fold_df["r2"].mean()),
        "cv_bias_mean": float(fold_df["mean_bias"].mean()),
        "cv_neg_preds_total": int(fold_df["n_negative_preds"].sum()),
        "oof_night_rmse": d_night["rmse"],
        "oof_night_mape": d_night["mape"],
        "oof_night_neg": d_night["n_negative_preds"],
        "oof_pm_rush_rmse": d_pm["rmse"],
        "oof_pm_rush_bias": d_pm["mean_bias"],
        "oof_weekend_rmse": d_wknd["rmse"],
        **{f"fold_{int(r.fold)}_rmse": float(r.rmse) for r in fold_df.itertuples()},
    }


def _build_voting_pipeline(
    hgbr_noes_pipe,
    cat_pipe,
    gbr_pipe,
    weights: tuple[float, float, float],
    clip_non_negative: bool = False,
):
    """Assemble a picklable sklearn VotingRegressor (optionally clipped >= 0)."""
    # Keep only estimators with strictly positive weight for clean VotingRegressor.
    members = [
        ("hgbr_poisson", clone(hgbr_noes_pipe)),
        ("catboost_rmse", clone(cat_pipe)),
        ("gbr_sqerr", clone(gbr_pipe)),
    ]
    active_est = [(n, p) for (n, p), w in zip(members, weights) if w > 0]
    active_w = [float(w) for w in weights if w > 0]

    if len(active_est) == 1:
        core = active_est[0][1]
    else:
        core = VotingRegressor(estimators=active_est, weights=active_w)

    return ClippedPipeline(core, lower_bound=0.0) if clip_non_negative else core


def _generate_plots(
    comp_df: pd.DataFrame,
    fold_metrics_map: dict[str, pd.DataFrame],
    cv_diag_df: pd.DataFrame,
    test_diag_df: pd.DataFrame,
    selected_name: str,
    out_dir: Path,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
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

    # 1. CV RMSE Comparison (gap=24)
    c = comp_df.sort_values("cv_rmse_gap24_mean").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.44 * len(c) + 1.4)))
    y = np.arange(len(c))
    colors = ["#2ca02c" if m == selected_name else "#7f8c8d" if m == BASELINE_NAME else "#045a8d" if "HGBR" in m else "#2b8cbe" for m in c["model"]]
    bars = ax.barh(y, c["cv_rmse_gap24_mean"], color=colors)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(c["model"], fontsize=8.4)
    ax.invert_yaxis()
    ax.set(
        title="Controlled Follow-Up: Chronological CV RMSE (TimeSeriesSplit gap=24)",
        xlabel="Mean CV RMSE (bikes/hour, lower is better)",
        xlim=(c["cv_rmse_gap24_mean"].min() - 1.5, c["cv_rmse_gap24_mean"].max() + 2.5),
    )
    plt.tight_layout()
    fn = "blend_cv_comparison.png"
    fig.savefig(out_dir / fn, bbox_inches="tight")
    plt.close(fig)
    created.append(fn)

    # 2. Peak (pm_rush) vs Night (0-5h) Trade-off on CV OOF gap=24
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    for r in c.itertuples():
        is_sel = r.model == selected_name
        marker = "*" if is_sel else "o"
        size = 210 if is_sel else 75
        color = "#2ca02c" if is_sel else "#d95f0e" if r.kind == "blend" else "#045a8d"
        ax.scatter(r.oof_pm_rush_rmse, r.oof_night_rmse, s=size, c=color, marker=marker, zorder=4 if is_sel else 3, edgecolors="white")
        ax.annotate(r.model, (r.oof_pm_rush_rmse, r.oof_night_rmse), xytext=(5, 3), textcoords="offset points", fontsize=7.0)
    ax.set(
        title="Peak-Hour (pm_rush) vs Night (0-5h) RMSE Trade-Off (CV OOF gap=24)",
        xlabel="pm_rush RMSE (bikes/hour, lower is better)",
        ylabel="night (0-5h) RMSE (bikes/hour, lower is better)",
    )
    plt.tight_layout()
    fn = "peak_vs_night_tradeoff.png"
    fig.savefig(out_dir / fn, bbox_inches="tight")
    plt.close(fig)
    created.append(fn)

    # 3. Fold-by-fold consistency (gap=24)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    show = [BASELINE_NAME, HGBR_AUTO_NAME, HGBR_NOES_NAME, selected_name]
    seen = []
    for m in show:
        if m in fold_metrics_map and m not in seen:
            seen.append(m)
    palette = ["#7f8c8d", "#d95f0e", "#2b8cbe", "#2ca02c"]
    for idx, m in enumerate(seen):
        fdf = fold_metrics_map[m].sort_values("fold")
        ls = "--" if m == BASELINE_NAME else "-"
        lw = 2.5 if m == selected_name else 1.6
        ax.plot(fdf["fold"], fdf["rmse"], marker="o", ls=ls, lw=lw, color=palette[idx % len(palette)], label=m)
    ax.set(
        title="Fold-by-Fold RMSE Consistency (TimeSeriesSplit gap=24)",
        xlabel="Fold",
        ylabel="RMSE (bikes/hour)",
        xticks=[1, 2, 3, 4, 5],
    )
    ax.legend(fontsize=8.2)
    plt.tight_layout()
    fn = "fold_consistency_blend.png"
    fig.savefig(out_dir / fn, bbox_inches="tight")
    plt.close(fig)
    created.append(fn)

    # 4. Seasonal & key segment comparison on Test Set
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    cmp_models = [BASELINE_NAME, HGBR_AUTO_NAME]
    if selected_name not in cmp_models:
        cmp_models.append(selected_name)
    seg_specs = [
        ("night_vs_rest", "night_0_5", "night_0_5"),
        ("hr_category", "pm_rush", "pm_rush"),
        ("day_type", "working_day", "working_day"),
        ("day_type", "weekend_all", "weekend"),
        ("day_type", "holiday_non_weekend", "holiday"),
    ]
    x = np.arange(len(seg_specs))
    w = 0.25
    cols_m = ["#95a5a6", "#2b8cbe", "#2ca02c"]
    for idx, m in enumerate(cmp_models):
        vals = []
        for grp, seg, _ in seg_specs:
            sub = test_diag_df[(test_diag_df["model"] == m) & (test_diag_df["segment_group"] == grp) & (test_diag_df["segment"] == seg)]
            vals.append(float(sub["rmse"].iloc[0]) if not sub.empty else np.nan)
        axes[0].bar(x + (idx - (len(cmp_models) - 1) / 2) * w, vals, w, label=m, color=cols_m[idx % 3])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, _, lbl in seg_specs], rotation=18, ha="right", fontsize=8.5)
    axes[0].set(title="Held-Out Test RMSE by Key Segment", ylabel="RMSE (bikes/hour)")
    axes[0].legend(fontsize=7.3)

    seasons = ["1_spring (Jan-Mar)", "2_summer (Apr-Jun)", "3_fall (Jul-Sep)", "4_winter (Oct-Dec)"]
    xs = np.arange(len(seasons))
    for idx, m in enumerate(cmp_models):
        vals = []
        for s in seasons:
            sub = cv_diag_df[(cv_diag_df["model"] == m) & (cv_diag_df["segment_group"] == "season") & (cv_diag_df["segment"] == s)]
            vals.append(float(sub["rmse"].iloc[0]) if not sub.empty else np.nan)
        axes[1].bar(xs + (idx - (len(cmp_models) - 1) / 2) * w, vals, w, label=m, color=cols_m[idx % 3])
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(seasons, rotation=18, ha="right", fontsize=8.2)
    axes[1].set(title="CV OOF gap=24 RMSE Across All 4 Seasons", ylabel="RMSE (bikes/hour)")
    axes[1].legend(fontsize=7.3)
    plt.tight_layout()
    fn = "seasonal_blend_comparison.png"
    fig.savefig(out_dir / fn, bbox_inches="tight")
    plt.close(fig)
    created.append(fn)

    return created


def main() -> int:
    t0 = time.perf_counter()
    BLEND_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tuned = _load_previous_tuned_params()

    # Load exact unchanged data & chronological split
    train_df, test_df, X_train, y_train, X_test, y_test = prepare_dataset()
    LOGGER.info(
        "Loaded dataset: train=%d (%s -> %s) | test=%d (%s -> %s)",
        len(train_df),
        train_df["dteday"].min(),
        train_df["dteday"].max(),
        len(test_df),
        test_df["dteday"].min(),
        test_df["dteday"].max(),
    )

    # Assemble the 5 base pipelines (reusing exact tuned configs, zero re-tuning)
    base_pipe = build_baseline_pipeline()

    hgbr_auto_params = _clean_params(tuned["HistGradientBoosting"])
    hgbr_auto_pipe = make_pipeline(HistGradientBoostingRegressor(random_state=RANDOM_STATE, **hgbr_auto_params))

    hgbr_noes_pipe = make_pipeline(
        HistGradientBoostingRegressor(random_state=RANDOM_STATE, early_stopping=False, **hgbr_auto_params)
    )

    cat_est = build_tuned_estimator("CatBoost", tuned["CatBoost"], random_state=RANDOM_STATE)
    cat_pipe = make_pipeline(cat_est)

    gbr_est = build_tuned_estimator("GradientBoosting", tuned["GradientBoosting"], random_state=RANDOM_STATE)
    gbr_pipe = make_pipeline(gbr_est)

    base_specs = [
        (BASELINE_NAME, "baseline", base_pipe),
        (HGBR_AUTO_NAME, "single", hgbr_auto_pipe),
        (HGBR_NOES_NAME, "single", hgbr_noes_pipe),
        (CAT_NAME, "single", cat_pipe),
        (GBR_TUNED_NAME, "single", gbr_pipe),
    ]

    # ------------------------------------------------------------------
    # STEP 1: Evaluate all 5 base models on identical chronological folds
    # ------------------------------------------------------------------
    LOGGER.info("=== STEP 1: Evaluating base models (identical TimeSeriesSplit n_splits=5, gap=24 & gap=0) ===")
    cv_g24: dict[str, Any] = {}
    cv_g0: dict[str, Any] = {}
    fold_metrics_map: dict[str, pd.DataFrame] = {}

    for name, _, pipe in base_specs:
        r24 = evaluate_cv_folds(name, name, "blend_base", pipe, X_train, y_train, gap=24, n_splits=N_SPLITS)
        r0 = evaluate_cv_folds(name, name, "blend_base", pipe, X_train, y_train, gap=0, n_splits=N_SPLITS)
        cv_g24[name] = r24
        cv_g0[name] = r0
        fold_metrics_map[name] = r24.fold_metrics
        LOGGER.info(
            "  %-38s | gap=0: %6.2f +/- %4.2f | gap=24: %6.2f +/- %4.2f | MAPE(g24)=%4.1f%% | neg=%d",
            name,
            r0.summary["cv_rmse_mean"],
            r0.summary["cv_rmse_std"],
            r24.summary["cv_rmse_mean"],
            r24.summary["cv_rmse_std"],
            r24.summary["cv_mape_mean"],
            r24.summary["cv_neg_preds_total"],
        )

    # Verify exact row-for-row chronological fold alignment across blend members
    oof_ref = cv_g24[HGBR_NOES_NAME].oof_predictions.copy().reset_index(drop=True)
    for check_name in [BASELINE_NAME, HGBR_AUTO_NAME, CAT_NAME, GBR_TUNED_NAME]:
        other = cv_g24[check_name].oof_predictions.reset_index(drop=True)
        assert (oof_ref["fold"].values == other["fold"].values).all(), f"Fold mismatch for {check_name}"
        assert (oof_ref["dteday"].values == other["dteday"].values).all(), f"Date mismatch for {check_name}"
        assert (oof_ref["hr"].values == other["hr"].values).all(), f"Hour mismatch for {check_name}"
        assert np.allclose(oof_ref["actual"].values, other["actual"].values), f"Target mismatch for {check_name}"
    LOGGER.info("Verified exact row-for-row identical chronological folds across all 5 base models (n_oof=%d).", len(oof_ref))

    # Build aligned OOF matrix: columns = [HGBR_noes, CatBoost_tuned, GBR_tuned]
    preds_g24 = np.column_stack(
        [
            cv_g24[HGBR_NOES_NAME].oof_predictions["pred"].to_numpy(dtype=float),
            cv_g24[CAT_NAME].oof_predictions["pred"].to_numpy(dtype=float),
            cv_g24[GBR_TUNED_NAME].oof_predictions["pred"].to_numpy(dtype=float),
        ]
    )
    preds_g0 = np.column_stack(
        [
            cv_g0[HGBR_NOES_NAME].oof_predictions["pred"].to_numpy(dtype=float),
            cv_g0[CAT_NAME].oof_predictions["pred"].to_numpy(dtype=float),
            cv_g0[GBR_TUNED_NAME].oof_predictions["pred"].to_numpy(dtype=float),
        ]
    )
    oof_g0_ref = cv_g0[HGBR_NOES_NAME].oof_predictions.copy().reset_index(drop=True)

    # ------------------------------------------------------------------
    # STEP 2: Controlled Simplex Weight Grid Search (strictly CV gap=24 OOF)
    # ------------------------------------------------------------------
    LOGGER.info("=== STEP 2: Simplex weight grid search (step=0.1) on CV gap=24 OOF ===")
    grid = _generate_simplex_grid(step=0.1)
    search_rows = []
    for clip_flag in [False, True]:
        for w in grid:
            _, _, s24 = _eval_blend_on_oof(oof_ref, preds_g24, w, clip_non_negative=clip_flag)
            search_rows.append(
                {
                    "w_hgbr_noes": w[0],
                    "w_catboost": w[1],
                    "w_gbr_tuned": w[2],
                    "clip_non_negative": clip_flag,
                    **s24,
                }
            )
    weight_search_df = pd.DataFrame(search_rows).sort_values("cv_rmse_gap24_mean" if "cv_rmse_gap24_mean" in pd.DataFrame(search_rows).columns else "cv_rmse_mean").reset_index(drop=True)

    best_raw_row = weight_search_df[~weight_search_df["clip_non_negative"]].iloc[0]
    best_clip_row = weight_search_df[weight_search_df["clip_non_negative"]].iloc[0]
    best_raw_w = (float(best_raw_row["w_hgbr_noes"]), float(best_raw_row["w_catboost"]), float(best_raw_row["w_gbr_tuned"]))
    best_clip_w = (float(best_clip_row["w_hgbr_noes"]), float(best_clip_row["w_catboost"]), float(best_clip_row["w_gbr_tuned"]))
    LOGGER.info("  Best raw blend weights     (hgbr, cat, gbr) = %s | gap=24 RMSE=%.3f | MAPE=%.1f%% | neg=%d", best_raw_w, best_raw_row["cv_rmse_mean"], best_raw_row["cv_mape_mean"], int(best_raw_row["cv_neg_preds_total"]))
    LOGGER.info("  Best clipped blend weights (hgbr, cat, gbr) = %s | gap=24 RMSE=%.3f | MAPE=%.1f%% | neg=%d", best_clip_w, best_clip_row["cv_rmse_mean"], best_clip_row["cv_mape_mean"], int(best_clip_row["cv_neg_preds_total"]))

    # ------------------------------------------------------------------
    # STEP 3: Leave-One-Fold-Out (LOFO) Weight Stability Check (gap=24)
    # ------------------------------------------------------------------
    LOGGER.info("=== STEP 3: Leave-one-fold-out (LOFO) weight stability check ===")
    lofo_rows = []
    lofo_oof_preds = np.zeros(len(oof_ref), dtype=float)
    lofo_fold_rmses = []
    for held_fold in range(1, N_SPLITS + 1):
        tr_mask = (oof_ref["fold"] != held_fold).to_numpy()
        va_mask = (oof_ref["fold"] == held_fold).to_numpy()

        best_inner_rmse = np.inf
        best_inner_w = (1.0 / 3, 1.0 / 3, 1.0 / 3)
        for w in grid:
            wv = np.asarray(w, dtype=float)
            p_inner = np.clip(preds_g24[tr_mask] @ wv, 0.0, None)
            inner_rmses = []
            for f in sorted(oof_ref.loc[tr_mask, "fold"].unique()):
                fm = (oof_ref.loc[tr_mask, "fold"] == f).to_numpy()
                inner_rmses.append(np.sqrt(np.mean((oof_ref.loc[tr_mask, "actual"].to_numpy()[fm] - p_inner[fm]) ** 2)))
            mean_inner = float(np.mean(inner_rmses))
            if mean_inner < best_inner_rmse:
                best_inner_rmse = mean_inner
                best_inner_w = w

        wv_best = np.asarray(best_inner_w, dtype=float)
        p_va = np.clip(preds_g24[va_mask] @ wv_best, 0.0, None)
        lofo_oof_preds[va_mask] = p_va
        va_rmse = float(np.sqrt(np.mean((oof_ref.loc[va_mask, "actual"].to_numpy() - p_va) ** 2)))
        lofo_fold_rmses.append(va_rmse)
        lofo_rows.append(
            {
                "held_out_fold": held_fold,
                "inner_mean_rmse": best_inner_rmse,
                "held_out_rmse": va_rmse,
                "w_hgbr_noes": best_inner_w[0],
                "w_catboost": best_inner_w[1],
                "w_gbr_tuned": best_inner_w[2],
            }
        )
        LOGGER.info("  LOFO fold %d: weights=%s | inner_rmse=%.3f | held_out_rmse=%.3f", held_fold, best_inner_w, best_inner_rmse, va_rmse)

    lofo_df = pd.DataFrame(lofo_rows)
    lofo_mean_w = (
        float(lofo_df["w_hgbr_noes"].mean()),
        float(lofo_df["w_catboost"].mean()),
        float(lofo_df["w_gbr_tuned"].mean()),
    )
    lofo_std_w = (
        float(lofo_df["w_hgbr_noes"].std(ddof=0)),
        float(lofo_df["w_catboost"].std(ddof=0)),
        float(lofo_df["w_gbr_tuned"].std(ddof=0)),
    )
    lofo_nested_rmse = float(np.mean(lofo_fold_rmses))
    LOGGER.info("  LOFO nested mean RMSE: %.3f | mean weights=%s | std=%s", lofo_nested_rmse, tuple(round(x, 3) for x in lofo_mean_w), tuple(round(x, 3) for x in lofo_std_w))

    # ------------------------------------------------------------------
    # STEP 4: Full Comparison Table (5 base models + structured blends)
    # ------------------------------------------------------------------
    comp_rows = []
    base_fold_g24 = cv_g24[BASELINE_NAME].fold_metrics
    auto_fold_g24 = cv_g24[HGBR_AUTO_NAME].fold_metrics
    oof_preds_map: dict[str, np.ndarray] = {}

    for name, kind, _ in base_specs:
        oof_p = cv_g24[name].oof_predictions["pred"].to_numpy(dtype=float)
        oof_preds_map[name] = oof_p
        s24 = _eval_member_summary_from_oof(cv_g24[name].oof_predictions, cv_g24[name].fold_metrics)
        s0 = _eval_member_summary_from_oof(cv_g0[name].oof_predictions, cv_g0[name].fold_metrics)
        comp_rows.append(_make_summary_row(name, kind, None, False, cv_g24[name].fold_metrics, s24, base_fold_g24, auto_fold_g24, s0))

    blend_specs = [
        ("VotingRegressor (1/3, 1/3, 1/3)", (1 / 3, 1 / 3, 1 / 3), False),
        ("VotingRegressor (1/3, 1/3, 1/3) [clip>=0]", (1 / 3, 1 / 3, 1 / 3), True),
        ("Blend 50/50: HGBR_noES + CatBoost [clip>=0]", (0.5, 0.5, 0.0), True),
        ("Blend 50/50: HGBR_noES + GBR_tuned [clip>=0]", (0.5, 0.0, 0.5), True),
        ("Blend 50/50: CatBoost + GBR_tuned [clip>=0]", (0.0, 0.5, 0.5), True),
        ("Blend 50/25/25: HGBR/Cat/GBR [clip>=0]", (0.5, 0.25, 0.25), True),
        (f"CV-Best Blend raw {best_raw_w}", best_raw_w, False),
        (f"CV-Best Blend clip>=0 {best_clip_w}", best_clip_w, True),
    ]
    blend_meta: dict[str, tuple[tuple[float, float, float], bool]] = {}
    for name, w, clip_flag in blend_specs:
        yp24, fdf24, s24 = _eval_blend_on_oof(oof_ref, preds_g24, w, clip_non_negative=clip_flag)
        _, _, s0 = _eval_blend_on_oof(oof_g0_ref, preds_g0, w, clip_non_negative=clip_flag)
        oof_preds_map[name] = yp24
        fold_metrics_map[name] = fdf24
        blend_meta[name] = (w, clip_flag)
        comp_rows.append(_make_summary_row(name, "blend", w, clip_flag, fdf24, s24, base_fold_g24, auto_fold_g24, s0))

    comp_df = pd.DataFrame(comp_rows).sort_values("cv_rmse_gap24_mean").reset_index(drop=True)

    # ------------------------------------------------------------------
    # STEP 5: Model Selection (strictly by CV gap=24 — NEVER test score!)
    # ------------------------------------------------------------------
    selected_row = comp_df.iloc[0]
    selected_name = str(selected_row["model"])
    selected_kind = str(selected_row["kind"])
    LOGGER.info(
        "SELECTED CANDIDATE (strictly CV gap=24): %s | gap=24=%.3f +/- %.3f | gap=0=%.3f | MAPE=%.1f%% | neg=%d | wins vs base=%d/5 | wins vs HGBR_auto=%d/5",
        selected_name,
        selected_row["cv_rmse_gap24_mean"],
        selected_row["cv_rmse_gap24_std"],
        selected_row["cv_rmse_gap0_mean"],
        selected_row["cv_mape_gap24_mean"],
        int(selected_row["cv_neg_preds_gap24"]),
        int(selected_row["wins_vs_baseline_g24"]),
        int(selected_row["wins_vs_hgbr_auto_g24"]),
    )

    # ------------------------------------------------------------------
    # STEP 6: Detailed CV OOF Segment Diagnostics (Baseline, HGBR_auto, HGBR_noES, Selected)
    # ------------------------------------------------------------------
    diag_models_cv = list(dict.fromkeys([BASELINE_NAME, HGBR_AUTO_NAME, HGBR_NOES_NAME, CAT_NAME, GBR_TUNED_NAME, selected_name]))
    cv_diag_parts = []
    for m in diag_models_cv:
        cv_diag_parts.append(
            build_segment_diagnostics(oof_ref, oof_ref["actual"], oof_preds_map[m], "cv_oof_gap24", m)
        )
    cv_diag_df = pd.concat(cv_diag_parts, ignore_index=True)

    # ------------------------------------------------------------------
    # STEP 7: Single Final Evaluation on Untouched Test Set
    # ------------------------------------------------------------------
    LOGGER.info("=== STEP 7: Single final evaluation on held-out test set ===")
    # Fit baseline, HGBR_auto (previous optimized), HGBR_noes, CatBoost, GBR on full X_train
    fitted_base = clone(base_pipe).fit(X_train, y_train)
    fitted_auto = clone(hgbr_auto_pipe).fit(X_train, y_train)

    if selected_name in blend_meta:
        sel_w, sel_clip = blend_meta[selected_name]
        selected_artifact = _build_voting_pipeline(hgbr_noes_pipe, cat_pipe, gbr_pipe, sel_w, clip_non_negative=sel_clip)
        selected_artifact.fit(X_train, y_train)
    elif selected_name == HGBR_NOES_NAME:
        sel_w, sel_clip = None, False
        selected_artifact = clone(hgbr_noes_pipe).fit(X_train, y_train)
    elif selected_name == CAT_NAME:
        sel_w, sel_clip = None, False
        selected_artifact = clone(cat_pipe).fit(X_train, y_train)
    elif selected_name == GBR_TUNED_NAME:
        sel_w, sel_clip = None, False
        selected_artifact = clone(gbr_pipe).fit(X_train, y_train)
    else:
        sel_w, sel_clip = None, False
        selected_artifact = clone(hgbr_auto_pipe).fit(X_train, y_train)

    saved_path = _save_blend_artifact(selected_artifact, BLEND_MODEL_PATH)
    LOGGER.info("Saved new candidate artifact to: %s (existing artifacts untouched)", saved_path)

    test_results = {}
    test_diag_parts = []
    # Also evaluate HGBR_noES individually on test ONLY if it differs from selected (for exact es='auto' vs False comparison)
    eval_pairs = [
        (BASELINE_NAME, fitted_base),
        (HGBR_AUTO_NAME, fitted_auto),
    ]
    if selected_name not in {BASELINE_NAME, HGBR_AUTO_NAME}:
        eval_pairs.append((selected_name, selected_artifact))
    if HGBR_NOES_NAME not in {n for n, _ in eval_pairs}:
        fitted_noes = clone(hgbr_noes_pipe).fit(X_train, y_train)
        eval_pairs.append((HGBR_NOES_NAME, fitted_noes))

    for m_name, m_obj in eval_pairs:
        yp_te = np.asarray(m_obj.predict(X_test), dtype=float)
        d_te = compute_regression_diagnostics(y_test, yp_te)
        low, high = rmse_confidence_interval(y_test, yp_te)
        test_results[m_name] = {**d_te, "rmse_ci_95": [low, high]}
        test_diag_parts.append(build_segment_diagnostics(X_test, y_test, yp_te, "test", m_name))
        LOGGER.info(
            "  TEST %-38s | RMSE=%.2f CI=[%.1f, %.1f] | MAE=%.2f | R2=%.4f | MAPE=%.1f%% | bias=%+.2f | neg=%d",
            m_name,
            d_te["rmse"],
            low,
            high,
            d_te["mae"],
            d_te["r2"],
            d_te["mape"],
            d_te["mean_bias"],
            d_te["n_negative_preds"],
        )

    test_diag_df = pd.concat(test_diag_parts, ignore_index=True)

    # Save CSVs & plots
    comp_path = BLEND_REPORT_DIR / "blend_comparison.csv"
    ws_path = BLEND_REPORT_DIR / "blend_weight_search.csv"
    lofo_path = BLEND_REPORT_DIR / "lofo_weight_stability.csv"
    seg_path = BLEND_REPORT_DIR / "segment_diagnostics.csv"

    comp_df.to_csv(comp_path, index=False)
    weight_search_df.to_csv(ws_path, index=False)
    lofo_df.to_csv(lofo_path, index=False)
    pd.concat([cv_diag_df, test_diag_df], ignore_index=True).to_csv(seg_path, index=False)

    plot_files = _generate_plots(comp_df, fold_metrics_map, cv_diag_df, test_diag_df, selected_name, BLEND_REPORT_DIR)

    # Save summary.json
    elapsed = time.perf_counter() - t0
    summary = {
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "elapsed_seconds": round(elapsed, 2),
        "protected_artifacts": [str(p) for p in sorted(PROTECTED_ARTIFACTS)],
        "saved_blend_model_path": str(saved_path),
        "reused_tuned_params_source": str(PREV_SUMMARY_PATH),
        "reused_tuned_params": tuned,
        "lofo_weight_stability": {
            "nested_mean_rmse_gap24": lofo_nested_rmse,
            "mean_weights_hgbr_cat_gbr": list(lofo_mean_w),
            "std_weights_hgbr_cat_gbr": list(lofo_std_w),
            "per_fold": lofo_rows,
        },
        "selection": {
            "selected_model": selected_name,
            "kind": selected_kind,
            "weights_hgbr_cat_gbr": None if sel_w is None else list(sel_w),
            "clip_non_negative": sel_clip,
            "criterion": "Lowest chronological TimeSeriesSplit(n_splits=5, gap=24) RMSE (never test score)",
            "metrics_cv_gap24": selected_row.to_dict(),
        },
        "final_test_evaluation": test_results,
        "outputs": {
            "blend_comparison_csv": str(comp_path),
            "blend_weight_search_csv": str(ws_path),
            "lofo_weight_stability_csv": str(lofo_path),
            "segment_diagnostics_csv": str(seg_path),
            "plots": plot_files,
        },
    }
    summary_path = BLEND_REPORT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")

    print("\n" + "=" * 76)
    print("BLEND & EARLY_STOPPING=FALSE EXPERIMENT COMPLETE")
    print("=" * 76)
    print(f"Selected (by CV gap=24): {selected_name}")
    print(f"LOFO nested RMSE       : {lofo_nested_rmse:.2f} | mean weights={tuple(round(x, 3) for x in lofo_mean_w)} | std={tuple(round(x, 3) for x in lofo_std_w)}")
    print(f"Saved candidate model  : {saved_path}")
    print(f"Saved reports          : {BLEND_REPORT_DIR}")
    print(f"Total runtime          : {elapsed:.1f}s")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    sys.exit(main())
