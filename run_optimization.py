"""Run Sheetal's end-to-end leakage-safe model optimization workflow.

Run from the repository root:

    python run_optimization.py

Creates outputs under ``reports/model_optimization/`` and saves the selected
candidate model to ``models/optimized_model.joblib`` without touching any
existing Tanisha file or ``models/model.joblib``.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.model_optimization import (
    BASELINE_NAME,
    DEFAULT_OPTIMIZED_MODEL_PATH,
    DEFAULT_REPORT_DIR,
    N_SPLITS,
    RANDOM_STATE,
    ClippedPipeline,
    build_baseline_pipeline,
    build_segment_diagnostics,
    build_tuned_estimator,
    compute_fold_wins,
    compute_recency_weights,
    evaluate_cv_folds,
    evaluate_final_model,
    generate_diagnostic_plots,
    get_candidate_models,
    get_optional_library_status,
    make_pipeline,
    prepare_dataset,
    save_optimized_model,
    tune_model_family,
)
from src.train import BEST_PARAMS, MODEL_PATH

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("run_optimization")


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


def _pair_summary(res_g0, res_g24, baseline_g0=None, baseline_g24=None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row = {
        "model": res_g24.model_name,
        "family": res_g24.family,
        "stage": res_g24.stage,
        "status": "ok",
        "error": "",
        "cv_rmse_gap0_mean": res_g0.summary["cv_rmse_mean"],
        "cv_rmse_gap0_std": res_g0.summary["cv_rmse_std"],
        "cv_mae_gap0_mean": res_g0.summary["cv_mae_mean"],
        "cv_mape_gap0_mean": res_g0.summary["cv_mape_mean"],
        "cv_r2_gap0_mean": res_g0.summary["cv_r2_mean"],
        "cv_neg_preds_gap0": res_g0.summary["cv_neg_preds_total"],
        "cv_rmse_gap24_mean": res_g24.summary["cv_rmse_mean"],
        "cv_rmse_gap24_std": res_g24.summary["cv_rmse_std"],
        "cv_mae_gap24_mean": res_g24.summary["cv_mae_mean"],
        "cv_mape_gap24_mean": res_g24.summary["cv_mape_mean"],
        "cv_r2_gap24_mean": res_g24.summary["cv_r2_mean"],
        "cv_bias_gap24_mean": res_g24.summary["cv_bias_mean"],
        "cv_neg_preds_gap24": res_g24.summary["cv_neg_preds_total"],
        "fit_time_gap24_s": res_g24.summary["total_fit_time_s"],
    }
    for i in range(1, N_SPLITS + 1):
        row[f"gap0_fold_{i}_rmse"] = res_g0.summary[f"fold_{i}_rmse"]
        row[f"gap24_fold_{i}_rmse"] = res_g24.summary[f"fold_{i}_rmse"]

    if baseline_g0 is not None and baseline_g24 is not None:
        w0, d0 = compute_fold_wins(res_g0.fold_metrics, baseline_g0.fold_metrics)
        w24, d24 = compute_fold_wins(res_g24.fold_metrics, baseline_g24.fold_metrics)
        row["delta_gap0_vs_baseline"] = res_g0.summary["cv_rmse_mean"] - baseline_g0.summary["cv_rmse_mean"]
        row["delta_gap24_vs_baseline"] = res_g24.summary["cv_rmse_mean"] - baseline_g24.summary["cv_rmse_mean"]
        row["folds_won_gap0"] = w0
        row["folds_won_gap24"] = w24
        row["fold_deltas_gap24"] = str(d24)
        row["fold_deltas_gap0"] = str(d0)
    else:
        row["delta_gap0_vs_baseline"] = 0.0
        row["delta_gap24_vs_baseline"] = 0.0
        row["folds_won_gap0"] = 0
        row["folds_won_gap24"] = 0
        row["fold_deltas_gap24"] = str([0.0] * N_SPLITS)
        row["fold_deltas_gap0"] = str([0.0] * N_SPLITS)

    if extra:
        row.update(extra)
    return row


def main() -> int:
    t_start = time.perf_counter()
    report_dir = DEFAULT_REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)

    opt_status = get_optional_library_status()
    LOGGER.info("Optional library status: %s", opt_status)
    LOGGER.info("Protected baseline artifact path (will NOT be touched): %s", MODEL_PATH)

    # Load data using exact existing Tanisha pipeline & chronological split
    train_df, test_df, X_train, y_train, X_test, y_test = prepare_dataset()
    LOGGER.info(
        "Dataset loaded: train=%d (%s -> %s) | test=%d (%s -> %s)",
        len(train_df),
        train_df["dteday"].min(),
        train_df["dteday"].max(),
        len(test_df),
        test_df["dteday"].min(),
        test_df["dteday"].max(),
    )

    comparison_rows: list[dict[str, Any]] = []
    cv_results_gap24: dict[str, Any] = {}
    cv_results_gap0: dict[str, Any] = {}
    all_fold_rows_gap24: list[pd.DataFrame] = []
    all_fold_rows_gap0: list[pd.DataFrame] = []
    fitted_pipelines_def: dict[str, tuple[str, Any, dict[str, Any]]] = {}
    failures: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # PHASE 1: Baseline Verification
    # ------------------------------------------------------------------
    LOGGER.info("=== PHASE 1: Baseline verification ===")
    baseline_pipe = build_baseline_pipeline()
    base_g0 = evaluate_cv_folds(
        BASELINE_NAME, "GradientBoosting", "phase1_baseline", baseline_pipe, X_train, y_train, gap=0
    )
    base_g24 = evaluate_cv_folds(
        BASELINE_NAME, "GradientBoosting", "phase1_baseline", baseline_pipe, X_train, y_train, gap=24
    )
    LOGGER.info(
        "Baseline reproduced | CV gap=0: %.2f +/- %.2f | CV gap=24: %.2f +/- %.2f",
        base_g0.summary["cv_rmse_mean"],
        base_g0.summary["cv_rmse_std"],
        base_g24.summary["cv_rmse_mean"],
        base_g24.summary["cv_rmse_std"],
    )
    comparison_rows.append(_pair_summary(base_g0, base_g24, base_g0, base_g24))
    cv_results_gap0[BASELINE_NAME] = base_g0
    cv_results_gap24[BASELINE_NAME] = base_g24
    all_fold_rows_gap0.append(base_g0.fold_metrics)
    all_fold_rows_gap24.append(base_g24.fold_metrics)
    fitted_pipelines_def[BASELINE_NAME] = ("GradientBoosting", baseline_pipe, BEST_PARAMS)

    # ------------------------------------------------------------------
    # PHASE 2: Model Benchmarking
    # ------------------------------------------------------------------
    LOGGER.info("=== PHASE 2: Model benchmarking (TimeSeriesSplit n_splits=5, gap=0 & gap=24) ===")
    family_best_gap24: dict[str, float] = {"GradientBoosting": base_g24.summary["cv_rmse_mean"]}

    for name, family, estimator in get_candidate_models(random_state=RANDOM_STATE):
        if name == BASELINE_NAME:
            continue
        try:
            pipe = make_pipeline(estimator)
            res_g0 = evaluate_cv_folds(name, family, "phase2_benchmark", pipe, X_train, y_train, gap=0)
            res_g24 = evaluate_cv_folds(name, family, "phase2_benchmark", pipe, X_train, y_train, gap=24)
            comparison_rows.append(_pair_summary(res_g0, res_g24, base_g0, base_g24))
            cv_results_gap0[name] = res_g0
            cv_results_gap24[name] = res_g24
            all_fold_rows_gap0.append(res_g0.fold_metrics)
            all_fold_rows_gap24.append(res_g24.fold_metrics)
            fitted_pipelines_def[name] = (family, pipe, estimator.get_params())

            prev = family_best_gap24.get(family, np.inf)
            if res_g24.summary["cv_rmse_mean"] < prev:
                family_best_gap24[family] = res_g24.summary["cv_rmse_mean"]

            LOGGER.info(
                "  %-40s | gap=0: %6.2f +/- %4.2f | gap=24: %6.2f +/- %4.2f | neg(g24)=%d",
                name,
                res_g0.summary["cv_rmse_mean"],
                res_g0.summary["cv_rmse_std"],
                res_g24.summary["cv_rmse_mean"],
                res_g24.summary["cv_rmse_std"],
                res_g24.summary["cv_neg_preds_total"],
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            LOGGER.error("  FAILED %-35s -> %s", name, err_msg)
            failures.append({"stage": "phase2_benchmark", "model": name, "error": err_msg})
            comparison_rows.append(
                {
                    "model": name,
                    "family": family,
                    "stage": "phase2_benchmark",
                    "status": "failed",
                    "error": err_msg,
                }
            )

    # ------------------------------------------------------------------
    # PHASE 3: Hyperparameter Tuning (Top 3 families by gap=24 CV RMSE)
    # ------------------------------------------------------------------
    LOGGER.info("=== PHASE 3: Hyperparameter tuning (RandomizedSearchCV, gap=24) ===")
    ranked_families = sorted(family_best_gap24.items(), key=lambda kv: kv[1])
    top_families = [fam for fam, _ in ranked_families[:3]]
    LOGGER.info("Selected top 3 families for tuning (by gap=24 CV RMSE): %s", ranked_families[:3])

    tuning_tables: list[pd.DataFrame] = []
    tuned_best_params: dict[str, dict[str, Any]] = {}

    for family in top_families:
        try:
            LOGGER.info("  Tuning family: %s ...", family)
            best_params, best_search_rmse, results_df = tune_model_family(
                family=family,
                X_train=X_train,
                y_train=y_train,
                n_splits=N_SPLITS,
                gap=24,
                random_state=RANDOM_STATE,
            )
            tuning_tables.append(results_df)
            tuned_best_params[family] = best_params
            tuned_name = f"{family} (tuned)"

            tuned_est = build_tuned_estimator(family, best_params, random_state=RANDOM_STATE)
            tuned_pipe = make_pipeline(tuned_est)
            res_g0 = evaluate_cv_folds(tuned_name, family, "phase3_tuned", tuned_pipe, X_train, y_train, gap=0)
            res_g24 = evaluate_cv_folds(tuned_name, family, "phase3_tuned", tuned_pipe, X_train, y_train, gap=24)

            comparison_rows.append(
                _pair_summary(
                    res_g0,
                    res_g24,
                    base_g0,
                    base_g24,
                    extra={"best_params": json.dumps(best_params, default=_json_default)},
                )
            )
            cv_results_gap0[tuned_name] = res_g0
            cv_results_gap24[tuned_name] = res_g24
            all_fold_rows_gap0.append(res_g0.fold_metrics)
            all_fold_rows_gap24.append(res_g24.fold_metrics)
            fitted_pipelines_def[tuned_name] = (family, tuned_pipe, best_params)

            w24, _ = compute_fold_wins(res_g24.fold_metrics, base_g24.fold_metrics)
            LOGGER.info(
                "  %-40s | search=%.2f | gap=0: %6.2f +/- %4.2f | gap=24: %6.2f +/- %4.2f | wins(g24)=%d/5",
                tuned_name,
                best_search_rmse,
                res_g0.summary["cv_rmse_mean"],
                res_g0.summary["cv_rmse_std"],
                res_g24.summary["cv_rmse_mean"],
                res_g24.summary["cv_rmse_std"],
                w24,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            LOGGER.error("  FAILED tuning %-20s -> %s", family, err_msg)
            failures.append({"stage": "phase3_tuning", "model": family, "error": err_msg})

    tuning_df = pd.concat(tuning_tables, ignore_index=True) if tuning_tables else pd.DataFrame()

    # ------------------------------------------------------------------
    # PHASE 6 (initial candidate ranking strictly by CV gap=24 + fold consistency)
    # ------------------------------------------------------------------
    comparison_df = pd.DataFrame(comparison_rows)
    valid_comp = comparison_df[comparison_df["status"] == "ok"].sort_values("cv_rmse_gap24_mean").reset_index(drop=True)

    # Prefer candidate with lowest gap=24 RMSE that beats baseline on >= 3/5 folds
    chosen_row = valid_comp.iloc[0]
    selection_note = "Lowest gap=24 CV RMSE"
    if chosen_row["model"] != BASELINE_NAME and int(chosen_row["folds_won_gap24"]) < 3:
        consistent = valid_comp[
            (valid_comp["model"] == BASELINE_NAME) | (valid_comp["folds_won_gap24"] >= 3)
        ]
        fallback_row = consistent.iloc[0]
        selection_note = (
            f"Top RMSE candidate {chosen_row['model']} won only {int(chosen_row['folds_won_gap24'])}/5 folds; "
            f"selected {fallback_row['model']} for fold consistency."
        )
        chosen_row = fallback_row

    base_model_name = str(chosen_row["model"])
    base_family, base_selected_pipe, base_selected_params = fitted_pipelines_def[base_model_name]
    LOGGER.info("Pre-Phase5 selected candidate: %s (gap=24=%.2f, wins=%s/5)", base_model_name, chosen_row["cv_rmse_gap24_mean"], chosen_row["folds_won_gap24"])

    # ------------------------------------------------------------------
    # PHASE 5: Controlled Experiments (Non-negative clipping & Recency weighting)
    # ------------------------------------------------------------------
    LOGGER.info("=== PHASE 5: Controlled experiments on %s ===", base_model_name)
    phase5_rows: list[dict[str, Any]] = []
    ref_g0 = cv_results_gap0[base_model_name]
    ref_g24 = cv_results_gap24[base_model_name]

    def _log_p5(label: str, g0_res, g24_res, clip_flag: bool, hl: float | None):
        w24, d24 = compute_fold_wins(g24_res.fold_metrics, ref_g24.fold_metrics)
        w0, _ = compute_fold_wins(g0_res.fold_metrics, ref_g0.fold_metrics)
        row = {
            "experiment": label,
            "base_model": base_model_name,
            "clip_non_negative": clip_flag,
            "sample_weight_half_life_days": hl,
            "cv_rmse_gap0_mean": g0_res.summary["cv_rmse_mean"],
            "cv_rmse_gap0_std": g0_res.summary["cv_rmse_std"],
            "cv_mape_gap0_mean": g0_res.summary["cv_mape_mean"],
            "cv_neg_preds_gap0": g0_res.summary["cv_neg_preds_total"],
            "cv_rmse_gap24_mean": g24_res.summary["cv_rmse_mean"],
            "cv_rmse_gap24_std": g24_res.summary["cv_rmse_std"],
            "cv_mape_gap24_mean": g24_res.summary["cv_mape_mean"],
            "cv_neg_preds_gap24": g24_res.summary["cv_neg_preds_total"],
            "delta_gap24_vs_unmodified": g24_res.summary["cv_rmse_mean"] - ref_g24.summary["cv_rmse_mean"],
            "delta_gap0_vs_unmodified": g0_res.summary["cv_rmse_mean"] - ref_g0.summary["cv_rmse_mean"],
            "folds_won_gap24_vs_unmodified": w24,
            "folds_won_gap0_vs_unmodified": w0,
            "fold_deltas_gap24": str(d24),
        }
        phase5_rows.append(row)
        LOGGER.info(
            "  %-32s | gap=0: %6.2f | gap=24: %6.2f (delta=%+.2f, wins=%d/5) | neg(g24)=%d",
            label,
            row["cv_rmse_gap0_mean"],
            row["cv_rmse_gap24_mean"],
            row["delta_gap24_vs_unmodified"],
            w24,
            row["cv_neg_preds_gap24"],
        )
        return row

    _log_p5("control (unmodified)", ref_g0, ref_g24, False, None)

    # 5a. Non-negative clipping (on raw CV predictions)
    clip_g0 = evaluate_cv_folds(
        f"{base_model_name} [clip>=0]", base_family, "phase5_clipping", base_selected_pipe, X_train, y_train, gap=0, clip_non_negative=True
    )
    clip_g24 = evaluate_cv_folds(
        f"{base_model_name} [clip>=0]", base_family, "phase5_clipping", base_selected_pipe, X_train, y_train, gap=24, clip_non_negative=True
    )
    clip_row = _log_p5("non-negative clipping (>=0)", clip_g0, clip_g24, True, None)

    # 5b. Recency-based exponential decay sample weighting
    best_hl = None
    best_hl_row = None
    best_hl_g0 = None
    best_hl_g24 = None
    for hl in [180, 365, 540, 730]:
        try:
            rw_g0 = evaluate_cv_folds(
                f"{base_model_name} [hl={hl}d]",
                base_family,
                "phase5_recency",
                base_selected_pipe,
                X_train,
                y_train,
                gap=0,
                sample_weight_half_life=float(hl),
            )
            rw_g24 = evaluate_cv_folds(
                f"{base_model_name} [hl={hl}d]",
                base_family,
                "phase5_recency",
                base_selected_pipe,
                X_train,
                y_train,
                gap=24,
                sample_weight_half_life=float(hl),
            )
            row = _log_p5(f"recency half_life={hl}d", rw_g0, rw_g24, False, float(hl))
            if best_hl_row is None or row["cv_rmse_gap24_mean"] < best_hl_row["cv_rmse_gap24_mean"]:
                best_hl = float(hl)
                best_hl_row = row
                best_hl_g0 = rw_g0
                best_hl_g24 = rw_g24
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            LOGGER.error("  FAILED recency hl=%dd -> %s", hl, err_msg)
            failures.append({"stage": "phase5_recency", "model": f"{base_model_name}[hl={hl}]", "error": err_msg})

    # Adopt clipping / recency ONLY if CV gap=24 improves consistently (>=3/5 folds) and gap=0 does not regress
    use_clip = (
        clip_row["delta_gap24_vs_unmodified"] < -1e-4
        and clip_row["delta_gap0_vs_unmodified"] <= 1e-4
        and clip_row["cv_neg_preds_gap24"] < ref_g24.summary["cv_neg_preds_total"]
    )
    use_half_life: float | None = None
    if (
        best_hl_row is not None
        and best_hl_row["delta_gap24_vs_unmodified"] < 0
        and best_hl_row["folds_won_gap24_vs_unmodified"] >= 3
        and best_hl_row["delta_gap0_vs_unmodified"] <= 0.1
    ):
        use_half_life = best_hl

    # Check combined if both qualified
    final_cv_g0 = ref_g0
    final_cv_g24 = ref_g24
    final_model_name = base_model_name
    if use_clip and use_half_life is not None:
        comb_g0 = evaluate_cv_folds(
            f"{base_model_name} [hl={int(use_half_life)}d, clip>=0]",
            base_family,
            "phase5_combined",
            base_selected_pipe,
            X_train,
            y_train,
            gap=0,
            clip_non_negative=True,
            sample_weight_half_life=use_half_life,
        )
        comb_g24 = evaluate_cv_folds(
            f"{base_model_name} [hl={int(use_half_life)}d, clip>=0]",
            base_family,
            "phase5_combined",
            base_selected_pipe,
            X_train,
            y_train,
            gap=24,
            clip_non_negative=True,
            sample_weight_half_life=use_half_life,
        )
        _log_p5(f"combined (hl={int(use_half_life)}d + clip>=0)", comb_g0, comb_g24, True, use_half_life)
        final_cv_g0, final_cv_g24 = comb_g0, comb_g24
        final_model_name = comb_g24.model_name
    elif use_half_life is not None and best_hl_g0 is not None and best_hl_g24 is not None:
        final_cv_g0, final_cv_g24 = best_hl_g0, best_hl_g24
        final_model_name = best_hl_g24.model_name
    elif use_clip:
        final_cv_g0, final_cv_g24 = clip_g0, clip_g24
        final_model_name = clip_g24.model_name

    # Append selected Phase 5 variant if it differs from base_model_name
    if final_model_name != base_model_name:
        comparison_rows.append(_pair_summary(final_cv_g0, final_cv_g24, base_g0, base_g24))
        cv_results_gap0[final_model_name] = final_cv_g0
        cv_results_gap24[final_model_name] = final_cv_g24
        all_fold_rows_gap0.append(final_cv_g0.fold_metrics)
        all_fold_rows_gap24.append(final_cv_g24.fold_metrics)

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        ["status", "cv_rmse_gap24_mean"], ascending=[True, True], na_position="last"
    ).reset_index(drop=True)
    phase5_df = pd.DataFrame(phase5_rows)

    LOGGER.info(
        "FINAL SELECTED MODEL (strictly by CV gap=24): %s | clip>=0=%s | half_life=%s | gap=24=%.2f +/- %.2f | gap=0=%.2f +/- %.2f",
        final_model_name,
        use_clip,
        use_half_life,
        final_cv_g24.summary["cv_rmse_mean"],
        final_cv_g24.summary["cv_rmse_std"],
        final_cv_g0.summary["cv_rmse_mean"],
        final_cv_g0.summary["cv_rmse_std"],
    )

    # ------------------------------------------------------------------
    # PHASE 4: Detailed Diagnostics (CV OOF gap=24 — Baseline & Selected)
    # ------------------------------------------------------------------
    LOGGER.info("=== PHASE 4: Detailed CV & segment diagnostics ===")
    cv_diag_parts = [
        build_segment_diagnostics(
            base_g24.oof_predictions,
            base_g24.oof_predictions["actual"],
            base_g24.oof_predictions["pred"],
            "cv_oof_gap24",
            BASELINE_NAME,
        ),
        build_segment_diagnostics(
            final_cv_g24.oof_predictions,
            final_cv_g24.oof_predictions["actual"],
            final_cv_g24.oof_predictions["pred"],
            "cv_oof_gap24",
            final_model_name,
        ),
    ]
    cv_diag_df = pd.concat(cv_diag_parts, ignore_index=True)

    # ------------------------------------------------------------------
    # PHASE 7: Single Final Evaluation on Untouched Test Set & Save Artifacts
    # ------------------------------------------------------------------
    LOGGER.info("=== PHASE 7: Single final evaluation on held-out test set ===")
    # Fit baseline on full train_df for exact apples-to-apples test comparison (do NOT save to models/model.joblib)
    baseline_fitted = build_baseline_pipeline()
    baseline_fitted.fit(X_train, y_train)
    baseline_test_metrics = evaluate_final_model(baseline_fitted, X_test, y_test)
    baseline_test_pred = baseline_fitted.predict(X_test)

    # Fit selected optimized model on full train_df
    from sklearn.base import clone as sk_clone

    final_pipe = sk_clone(base_selected_pipe)
    fit_params = {}
    if use_half_life is not None:
        fit_params["model__sample_weight"] = compute_recency_weights(X_train, use_half_life)
    final_pipe.fit(X_train, y_train, **fit_params)
    final_artifact: Any = ClippedPipeline(final_pipe, lower_bound=0.0) if use_clip else final_pipe

    selected_test_metrics = evaluate_final_model(final_artifact, X_test, y_test)
    selected_test_pred = final_artifact.predict(X_test)

    saved_path = save_optimized_model(final_artifact, DEFAULT_OPTIMIZED_MODEL_PATH)
    LOGGER.info("Saved optimized model artifact to: %s (baseline models/model.joblib untouched)", saved_path)

    test_diag_parts = [
        build_segment_diagnostics(X_test, y_test, baseline_test_pred, "test", BASELINE_NAME),
        build_segment_diagnostics(X_test, y_test, selected_test_pred, "test", final_model_name),
    ]
    test_diag_df = pd.concat(test_diag_parts, ignore_index=True)

    # Include per-fold CV diagnostics (gap=0 and gap=24) inside segment_diagnostics.csv
    fold_diag_rows: list[pd.DataFrame] = []
    for fdf, label in [
        (pd.concat(all_fold_rows_gap24, ignore_index=True), "cv_fold_gap24"),
        (pd.concat(all_fold_rows_gap0, ignore_index=True), "cv_fold_gap0"),
    ]:
        for model_filter in {BASELINE_NAME, final_model_name}:
            sub = fdf[fdf["model"] == model_filter].copy()
            if not sub.empty:
                sub["dataset"] = label
                sub["segment_group"] = "cv_fold"
                sub["segment"] = sub["fold"].apply(lambda k: f"fold_{int(k)}")
                fold_diag_rows.append(sub[cv_diag_df.columns.intersection(sub.columns)])

    segment_diagnostics_df = pd.concat([cv_diag_df, test_diag_df] + fold_diag_rows, ignore_index=True)

    # Write CSV outputs
    comparison_path = report_dir / "model_comparison.csv"
    tuning_path = report_dir / "tuning_results.csv"
    segment_path = report_dir / "segment_diagnostics.csv"

    comparison_df.to_csv(comparison_path, index=False)
    tuning_df.to_csv(tuning_path, index=False)
    segment_diagnostics_df.to_csv(segment_path, index=False)

    # Generate diagnostic plots
    fold_df_gap24 = pd.concat(all_fold_rows_gap24, ignore_index=True)
    plot_files = generate_diagnostic_plots(
        comparison_df=comparison_df,
        fold_df_gap24=fold_df_gap24,
        baseline_name=BASELINE_NAME,
        selected_name=final_model_name,
        cv_diag_df=cv_diag_df,
        test_diag_df=test_diag_df,
        cv_oof_selected=final_cv_g24.oof_predictions,
        phase5_df=phase5_df,
        output_dir=report_dir,
    )

    # Build summary.json
    wins_g24, deltas_g24 = compute_fold_wins(final_cv_g24.fold_metrics, base_g24.fold_metrics)
    wins_g0, deltas_g0 = compute_fold_wins(final_cv_g0.fold_metrics, base_g0.fold_metrics)
    total_elapsed = time.perf_counter() - t_start

    summary = {
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "elapsed_seconds": round(total_elapsed, 2),
        "optional_libraries": opt_status,
        "protected_baseline_model_path": str(MODEL_PATH),
        "saved_optimized_model_path": str(saved_path),
        "dataset": {
            "train_rows": int(len(train_df)),
            "train_range": f"{train_df['dteday'].min()} hr={train_df['hr'].iloc[0]} -> {train_df['dteday'].max()} hr={train_df['hr'].iloc[-1]}",
            "test_rows": int(len(test_df)),
            "test_range": f"{test_df['dteday'].min()} hr={test_df['hr'].iloc[0]} -> {test_df['dteday'].max()} hr={test_df['hr'].iloc[-1]}",
            "test_seasons": test_df["season"].value_counts().sort_index().to_dict(),
        },
        "baseline": {
            "model": BASELINE_NAME,
            "params": BEST_PARAMS,
            "cv_gap0": base_g0.summary,
            "cv_gap24": base_g24.summary,
            "test_metrics": baseline_test_metrics,
        },
        "top_families_tuned": top_families,
        "tuned_best_params": tuned_best_params,
        "phase5_experiments": phase5_rows,
        "selection": {
            "selected_model": final_model_name,
            "base_model": base_model_name,
            "family": base_family,
            "params": base_selected_params,
            "clip_non_negative": use_clip,
            "sample_weight_half_life_days": use_half_life,
            "selection_criterion": "Chronological TimeSeriesSplit(n_splits=5, gap=24) RMSE with fold consistency check",
            "selection_note": selection_note,
            "cv_gap0": final_cv_g0.summary,
            "cv_gap24": final_cv_g24.summary,
            "delta_cv_gap24_vs_baseline": final_cv_g24.summary["cv_rmse_mean"] - base_g24.summary["cv_rmse_mean"],
            "delta_cv_gap0_vs_baseline": final_cv_g0.summary["cv_rmse_mean"] - base_g0.summary["cv_rmse_mean"],
            "folds_won_gap24_vs_baseline": wins_g24,
            "fold_deltas_gap24_vs_baseline": deltas_g24,
            "folds_won_gap0_vs_baseline": wins_g0,
            "fold_deltas_gap0_vs_baseline": deltas_g0,
        },
        "final_test_evaluation": {
            "selected_model": final_model_name,
            "metrics": selected_test_metrics,
            "delta_rmse_vs_baseline": selected_test_metrics["rmse"] - baseline_test_metrics["rmse"],
            "delta_mae_vs_baseline": selected_test_metrics["mae"] - baseline_test_metrics["mae"],
            "delta_mape_vs_baseline": selected_test_metrics["mape"] - baseline_test_metrics["mape"],
            "delta_r2_vs_baseline": selected_test_metrics["r2"] - baseline_test_metrics["r2"],
        },
        "failures": failures,
        "outputs": {
            "model_comparison_csv": str(comparison_path),
            "tuning_results_csv": str(tuning_path),
            "segment_diagnostics_csv": str(segment_path),
            "summary_json": str(report_dir / "summary.json"),
            "plots": plot_files,
        },
    }

    summary_path = report_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")

    # Console summary
    print("\n" + "=" * 72)
    print("MODEL OPTIMIZATION SUMMARY (Chronological CV + Single Test Evaluation)")
    print("=" * 72)
    print(f"Baseline : {BASELINE_NAME}")
    print(f"  CV gap=0  : {base_g0.summary['cv_rmse_mean']:.2f} +/- {base_g0.summary['cv_rmse_std']:.2f}")
    print(f"  CV gap=24 : {base_g24.summary['cv_rmse_mean']:.2f} +/- {base_g24.summary['cv_rmse_std']:.2f}")
    print(
        f"  Test      : RMSE={baseline_test_metrics['rmse']:.2f} CI={np.round(baseline_test_metrics['rmse_ci_95'], 1).tolist()} "
        f"| MAE={baseline_test_metrics['mae']:.2f} | R2={baseline_test_metrics['r2']:.4f} | MAPE={baseline_test_metrics['mape']:.1f}%"
    )
    print("-" * 72)
    print(f"Selected : {final_model_name}")
    print(
        f"  CV gap=0  : {final_cv_g0.summary['cv_rmse_mean']:.2f} +/- {final_cv_g0.summary['cv_rmse_std']:.2f} "
        f"(delta={summary['selection']['delta_cv_gap0_vs_baseline']:+.2f}, wins={wins_g0}/5)"
    )
    print(
        f"  CV gap=24 : {final_cv_g24.summary['cv_rmse_mean']:.2f} +/- {final_cv_g24.summary['cv_rmse_std']:.2f} "
        f"(delta={summary['selection']['delta_cv_gap24_vs_baseline']:+.2f}, wins={wins_g24}/5)"
    )
    print(
        f"  Test      : RMSE={selected_test_metrics['rmse']:.2f} CI={np.round(selected_test_metrics['rmse_ci_95'], 1).tolist()} "
        f"| MAE={selected_test_metrics['mae']:.2f} | R2={selected_test_metrics['r2']:.4f} | MAPE={selected_test_metrics['mape']:.1f}%"
    )
    print(f"Saved optimized model : {saved_path}")
    print(f"Saved reports         : {report_dir}")
    print(f"Total runtime         : {total_elapsed:.1f}s")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
