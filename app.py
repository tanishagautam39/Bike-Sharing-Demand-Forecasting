"""Bike-Sharing Demand Forecasting — Modern Mobility & Analytics Dashboard.

Run from the repository root:

    streamlit run app.py
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_utils import (
    COLORS,
    FEATURE_DESCRIPTIONS,
    HUM_MAX_PCT,
    MODEL_SPEC_MAP,
    MODEL_SPECS,
    MONTH_NAMES,
    SEASON_MAP,
    SEASON_SHORT,
    TEMP_MAX_C,
    WEATHER_MAP,
    WEATHER_SHORT,
    WEEKDAY_NAMES,
    WINDSPEED_MAX_KMH,
    apply_plotly_theme,
    build_unified_model_table,
    compute_dataset_kpis,
    compute_weather_error_table,
    evaluate_loaded_model,
    extract_model_feature_importance,
    get_available_model_keys,
    get_best_recorded_headline,
    get_demand_thresholds,
    get_train_test_splits,
    infer_season_from_month,
    infer_uci_weekday,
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
from src.features import ACTIVE_LAG_COLS, ONEHOT_COLS, PASSTHROUGH_COLS, SCALE_COLS
from src.model_optimization import BASELINE_NAME, SEASON_LABELS

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bike Sharing Demand Forecasting",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Executive Overview",
    "Exploratory Data Analysis",
    "Interactive Demand Forecasting",
    "Model Performance Comparison",
    "Residual & Error Analysis",
    "Feature Importance",
]

PAGE_ICONS = {
    "Executive Overview": "🏠",
    "Exploratory Data Analysis": "📊",
    "Interactive Demand Forecasting": "🔮",
    "Model Performance Comparison": "📈",
    "Residual & Error Analysis": "🔍",
    "Feature Importance": "🧠",
}

NAV_LABELS = [f"{PAGE_ICONS[p]}  {p}" for p in PAGES]
LABEL_TO_PAGE = {f"{PAGE_ICONS[p]}  {p}": p for p in PAGES}


# ---------------------------------------------------------------------------
# Custom CSS — Modern Bike Mobility & Analytics Theme
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
        /* Main canvas */
        .stApp {{
            background-color: {COLORS["bg"]};
            color: {COLORS["text"]};
            font-family: "Inter", "Segoe UI", Roboto, -apple-system, sans-serif;
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }}

        /* Typography */
        h1, h2, h3, h4 {{
            color: {COLORS["navy"]} !important;
            letter-spacing: -0.015em;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {COLORS["navy"]} 0%, #163756 100%);
            border-right: 1px solid #0B1E30;
        }}
        /* Sidebar text (targeted so input widgets keep high contrast) */
        section[data-testid="stSidebar"] .stMarkdown p,
        section[data-testid="stSidebar"] .stMarkdown span,
        section[data-testid="stSidebar"] .stCaption,
        section[data-testid="stSidebar"] .stCaption p,
        section[data-testid="stSidebar"] div[role="radiogroup"] p,
        section[data-testid="stSidebar"] button[kind="header"] svg,
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg {{
            color: #E6EEF6;
            fill: #E6EEF6;
        }}
        section[data-testid="stSidebar"] .stRadio > label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #9FB3C8 !important;
            font-weight: 600;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background: transparent;
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            margin-bottom: 0.25rem;
            border: 1px solid transparent;
            transition: background 0.15s ease, border-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background: rgba(255, 255, 255, 0.08);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background: rgba(0, 184, 148, 0.22);
            border-color: {COLORS["teal"]};
            font-weight: 600;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
            color: #FFFFFF !important;
            font-weight: 600;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{
            display: none;
        }}
        /* Sidebar selectbox: crisp navy text on white card */
        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {{
            background-color: #FFFFFF !important;
            border: 1.5px solid {COLORS["teal"]} !important;
            border-radius: 10px !important;
            color: {COLORS["navy"]} !important;
        }}
        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] span,
        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] div,
        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] input {{
            color: {COLORS["navy"]} !important;
            -webkit-text-fill-color: {COLORS["navy"]} !important;
            background-color: transparent !important;
        }}
        section[data-testid="stSidebar"] .stSelectbox svg {{
            fill: {COLORS["navy"]} !important;
            color: {COLORS["navy"]} !important;
        }}
        /* Dropdown popover menu (high-contrast navy text on white) */
        div[data-baseweb="popover"] ul[role="listbox"] {{
            background-color: #FFFFFF !important;
        }}
        div[data-baseweb="popover"] li[role="option"] {{
            color: {COLORS["navy"]} !important;
            background-color: #FFFFFF !important;
        }}
        div[data-baseweb="popover"] li[role="option"]:hover,
        div[data-baseweb="popover"] li[aria-selected="true"] {{
            background-color: #E6F7F3 !important;
            color: {COLORS["navy"]} !important;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: rgba(255, 255, 255, 0.14);
        }}

        /* Hero / Page Header */
        .page-hero {{
            background: {COLORS["card"]};
            border: 1px solid {COLORS["border"]};
            border-left: 5px solid {COLORS["teal"]};
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 2px 10px rgba(16, 42, 67, 0.05);
        }}
        .page-hero .eyebrow {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: {COLORS["teal_dark"]};
            margin-bottom: 0.25rem;
        }}
        .page-hero h1 {{
            font-size: 1.65rem;
            margin: 0 0 0.25rem 0;
            color: {COLORS["navy"]};
            font-weight: 750;
        }}
        .page-hero p {{
            margin: 0;
            color: {COLORS["muted"]};
            font-size: 0.94rem;
            line-height: 1.45;
        }}

        /* KPI Cards */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.9rem;
            margin-bottom: 1.1rem;
        }}
        .kpi-card {{
            background: {COLORS["card"]};
            border: 1px solid {COLORS["border"]};
            border-top: 3px solid {COLORS["teal"]};
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 2px 8px rgba(16, 42, 67, 0.04);
        }}
        .kpi-card.accent-navy {{ border-top-color: {COLORS["navy"]}; }}
        .kpi-card.accent-orange {{ border-top-color: {COLORS["orange"]}; }}
        .kpi-card.accent-slate {{ border-top-color: {COLORS["slate"]}; }}
        .kpi-label {{
            font-size: 0.73rem;
            font-weight: 650;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {COLORS["muted"]};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.6rem;
            font-weight: 750;
            color: {COLORS["navy"]};
            line-height: 1.15;
            margin-bottom: 0.25rem;
        }}
        .kpi-sub {{
            font-size: 0.8rem;
            color: {COLORS["muted"]};
            line-height: 1.3;
        }}

        /* Surface / Insight Cards */
        .surface-card {{
            background: {COLORS["card"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 8px rgba(16, 42, 67, 0.04);
        }}
        .insight-card {{
            background: {COLORS["card"]};
            border: 1px solid {COLORS["border"]};
            border-left: 4px solid {COLORS["orange"]};
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.75rem;
            height: 100%;
            box-shadow: 0 1px 6px rgba(16, 42, 67, 0.03);
        }}
        .insight-card.teal {{ border-left-color: {COLORS["teal"]}; }}
        .insight-card.navy {{ border-left-color: {COLORS["navy"]}; }}
        .insight-title {{
            font-weight: 700;
            font-size: 0.92rem;
            color: {COLORS["navy"]};
            margin-bottom: 0.25rem;
        }}
        .insight-body {{
            font-size: 0.85rem;
            color: {COLORS["text"]};
            line-height: 1.45;
        }}

        /* Prediction Result Hero */
        .pred-card {{
            background: linear-gradient(135deg, {COLORS["navy"]} 0%, #194164 100%);
            border-radius: 16px;
            padding: 1.5rem 1.6rem;
            color: #FFFFFF;
            box-shadow: 0 6px 20px rgba(16, 42, 67, 0.16);
            margin-bottom: 1rem;
        }}
        .pred-card .pred-eyebrow {{
            font-size: 0.74rem;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #9FB3C8;
            font-weight: 650;
        }}
        .pred-card .pred-number {{
            font-size: 3.1rem;
            font-weight: 800;
            line-height: 1.05;
            margin: 0.3rem 0;
            color: #FFFFFF;
        }}
        .pred-card .pred-unit {{
            font-size: 1rem;
            color: #CBD5E1;
            font-weight: 500;
        }}
        .badge {{
            display: inline-block;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }}
        .badge-teal {{ background: rgba(0, 184, 148, 0.16); color: {COLORS["teal_dark"]}; border: 1px solid rgba(0, 184, 148, 0.4); }}
        .badge-orange {{ background: rgba(255, 181, 71, 0.2); color: #9C5A00; border: 1px solid rgba(255, 181, 71, 0.55); }}
        .badge-navy {{ background: rgba(16, 42, 67, 0.1); color: {COLORS["navy"]}; border: 1px solid rgba(16, 42, 67, 0.25); }}
        .badge-muted {{ background: #E6EEF6; color: {COLORS["muted"]}; border: 1px solid {COLORS["border"]}; }}

        /* Sidebar brand & status pill */
        .sb-brand {{
            padding: 0.3rem 0 0.9rem 0;
            border-bottom: 1px solid rgba(255,255,255,0.14);
            margin-bottom: 0.9rem;
        }}
        .sb-brand .sb-title {{
            font-size: 1.15rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0;
            line-height: 1.2;
        }}
        .sb-brand .sb-sub {{
            font-size: 0.76rem;
            color: #9FB3C8;
            margin-top: 0.2rem;
        }}
        .sb-pill {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            margin-top: 0.35rem;
        }}
        .sb-pill-ok {{ background: rgba(0,184,148,0.22); color: #7DF5DC; border: 1px solid {COLORS["teal"]}; }}
        .sb-pill-warn {{ background: rgba(255,181,71,0.18); color: #FFD996; border: 1px solid {COLORS["orange"]}; }}

        /* Clean Tabs */
        button[data-baseweb="tab"] {{
            font-weight: 600 !important;
            color: {COLORS["muted"]} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {COLORS["navy"]} !important;
            border-bottom-color: {COLORS["teal"]} !important;
        }}

        /* Subtle chrome hide (keeps sidebar toggle intact) */
        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}
        .stDeployButton,
        [data-testid="stDeployButton"],
        [data-testid="stAppDeployButton"] {{
            display: none !important;
        }}

        /* Mobile responsiveness */
        @media (max-width: 768px) {{
            .block-container {{ padding: 1rem 0.85rem; }}
            .page-hero h1 {{ font-size: 1.35rem; }}
            .kpi-value {{ font-size: 1.35rem; }}
            .pred-card .pred-number {{ font-size: 2.3rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# UI helper components
# ---------------------------------------------------------------------------
def render_hero(eyebrow: str, title: str, subtitle: str, badge_html: str = "") -> None:
    badge_block = f"<div style='margin-top:0.55rem'>{badge_html}</div>" if badge_html else ""
    html = (
        f'<div class="page-hero">'
        f'<div class="eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1>'
        f'<p>{subtitle}</p>'
        f'{badge_block}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_grid(items: list[dict[str, str]]) -> None:
    cards = []
    for item in items:
        accent = item.get("accent", "teal")
        cls = f"kpi-card accent-{accent}" if accent != "teal" else "kpi-card"
        cards.append(
            f'<div class="{cls}">'
            f'<div class="kpi-label">{item["label"]}</div>'
            f'<div class="kpi-value">{item["value"]}</div>'
            f'<div class="kpi-sub">{item.get("sub", "")}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_insight_card(title: str, body: str, accent: str = "teal") -> None:
    html = (
        f'<div class="insight-card {accent}">'
        f'<div class="insight-title">{title}</div>'
        f'<div class="insight-body">{body}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_missing_models_callout() -> None:
    statuses = list_model_status()
    rows_md = "\n".join(
        f"- **`{s['rel_path']}`** — {s['display_name']}: run `{s['repro_command']}` *({s['runtime_note']})*"
        for s in statuses
    )
    st.warning(
        "No trained `.joblib` model artifacts were found in `models/` (model binaries are excluded from git "
        "via `.gitignore`). Pages that need recorded evaluation reports remain fully functional; to enable live "
        "forecasting, row-level residuals, and feature importance, generate an artifact locally:\n\n"
        + rows_md
    )


# ---------------------------------------------------------------------------
# Cached data & model loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_full_dataset() -> pd.DataFrame:
    return load_full_dataset()


@st.cache_data(show_spinner=False)
def cached_lag_dataset() -> pd.DataFrame:
    return load_lag_dataset()


@st.cache_data(show_spinner=False)
def cached_splits():
    return get_train_test_splits(cached_lag_dataset())


@st.cache_data(show_spinner=False)
def cached_reports() -> dict[str, Any]:
    return load_report_artifacts()


@st.cache_resource(show_spinner="Loading trained model artifact...")
def cached_load_model(model_key: str) -> tuple[Any | None, str | None]:
    return load_model_artifact(model_key)


@st.cache_data(show_spinner="Evaluating loaded model on held-out test set...")
def cached_live_eval(model_key: str) -> tuple[dict[str, Any] | None, pd.DataFrame | None, pd.DataFrame | None, str | None]:
    model, err = cached_load_model(model_key)
    if model is None:
        return None, None, None, err
    _, test_df, _, _, X_test, y_test = cached_splits()
    metrics, pred_df, seg_df = evaluate_loaded_model(model, test_df, X_test, y_test)
    return metrics, pred_df, seg_df, None


@st.cache_data(show_spinner="Computing feature importances...")
def cached_feature_importance(model_key: str, n_repeats: int = 5) -> tuple[dict[str, Any] | None, str | None]:
    model, err = cached_load_model(model_key)
    if model is None:
        return None, err
    _, _, _, _, X_test, y_test = cached_splits()
    res = extract_model_feature_importance(model, X_test, y_test, n_repeats=n_repeats, random_state=42)
    return res, None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> tuple[str, str | None]:
    with st.sidebar:
        st.markdown(
            '<div class="sb-brand">'
            '<div class="sb-title">🚲 Bike Demand Analytics</div>'
            '<div class="sb-sub">Capital Bikeshare · Washington D.C.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        selected_label = st.radio("Navigation", NAV_LABELS, index=0)
        page = LABEL_TO_PAGE[selected_label]

        st.markdown("---")
        available_keys = get_available_model_keys()
        st.markdown(
            "<div style='font-size:0.72rem;text-transform:uppercase;letter-spacing:0.08em;"
            "color:#9FB3C8;font-weight:600;margin-bottom:0.35rem'>Active Model Artifact</div>",
            unsafe_allow_html=True,
        )
        if available_keys:
            selected_key = st.selectbox(
                "Select model artifact",
                options=available_keys,
                format_func=lambda k: MODEL_SPEC_MAP[k].display_name,
                label_visibility="collapsed",
            )
            st.markdown(
                f"<span class='sb-pill sb-pill-ok'>● Loaded: {MODEL_SPEC_MAP[selected_key].path.name}</span>",
                unsafe_allow_html=True,
            )
        else:
            selected_key = None
            st.markdown(
                "<span class='sb-pill sb-pill-warn'>○ No .joblib artifact found</span>",
                unsafe_allow_html=True,
            )
            st.caption("Showing verified recorded reports. Generate a local model for live forecasting.")

        st.markdown("---")
        st.markdown(
            '<div style="font-size:0.76rem;color:#9FB3C8;line-height:1.5">'
            '<strong style="color:#E6EEF6">Pipeline Summary</strong><br>'
            '• Forecast horizon: 24h-ahead<br>'
            '• Features: 35 active (lag-safe)<br>'
            '• Validation: Chronological 5-fold<br>'
            '• Test split: Most recent 20%'
            '</div>',
            unsafe_allow_html=True,
        )
    return page, selected_key


# ---------------------------------------------------------------------------
# PAGE 1: Executive Overview
# ---------------------------------------------------------------------------
def page_executive_overview(df: pd.DataFrame, reports: dict[str, Any], active_model_key: str | None) -> None:
    kpis = compute_dataset_kpis(df)
    headline = get_best_recorded_headline(reports)

    badge = (
        '<span class="badge badge-teal">Capital Bikeshare 2011–2012</span> '
        '<span class="badge badge-navy">24h-Ahead Leakage-Safe Pipeline</span> '
        '<span class="badge badge-orange">Fleet Planning & Rebalancing</span>'
    )
    render_hero(
        "Executive Overview",
        "Bike-Sharing Hourly Demand Forecasting",
        (
            "An end-to-end time-series regression platform forecasting hourly bike rentals in Washington D.C. "
            "to support proactive fleet allocation, rebalancing truck scheduling, and capacity planning."
        ),
        badge_html=badge,
    )

    render_kpi_grid(
        [
            {
                "label": "Total Hourly Records",
                "value": f"{kpis['total_records']:,}",
                "sub": f"{kpis['null_count']} nulls · {kpis['missing_hours']} missing hours handled",
                "accent": "teal",
            },
            {
                "label": "Total Bike Rentals",
                "value": f"{kpis['total_rentals'] / 1e6:.2f}M",
                "sub": f"{kpis['total_rentals']:,} cumulative rides",
                "accent": "navy",
            },
            {
                "label": "Avg Hourly Demand",
                "value": f"{kpis['avg_hourly']:.1f}",
                "sub": f"Median: {kpis['median_hourly']:.0f} bikes/hr",
                "accent": "teal",
            },
            {
                "label": "Peak Hourly Demand",
                "value": f"{kpis['max_hourly']:,}",
                "sub": f"Min observed: {kpis['min_hourly']} bike/hr",
                "accent": "orange",
            },
            {
                "label": "Date Coverage",
                "value": "2 Years",
                "sub": f"{kpis['date_start']} → {kpis['date_end']}",
                "accent": "navy",
            },
        ]
    )

    # Model performance summary (clearly distinguishing recorded vs. live)
    st.subheader("Overall Model Performance Summary")
    if headline:
        ci = headline.get("test_rmse_ci_95") or [np.nan, np.nan]
        delta_test = (
            f"−{headline['baseline_test_rmse'] - headline['test_rmse']:.1f} vs baseline"
            if headline.get("baseline_test_rmse") and headline.get("test_rmse")
            else "CV-selected best model"
        )
        st.markdown(
            f"<span class='badge badge-muted'>Source: {headline['source']}</span> "
            f"&nbsp; **Selected Model:** `{headline['model_name']}`",
            unsafe_allow_html=True,
        )
        st.write("")
        render_kpi_grid(
            [
                {
                    "label": "CV RMSE (gap=24)",
                    "value": f"{headline['cv_rmse_gap24']:.2f}",
                    "sub": f"± {headline['cv_rmse_std']:.2f} across 5 folds",
                    "accent": "navy",
                },
                {
                    "label": "Test RMSE",
                    "value": f"{headline['test_rmse']:.2f}",
                    "sub": f"95% CI: [{ci[0]:.1f}, {ci[1]:.1f}] · {delta_test}",
                    "accent": "teal",
                },
                {
                    "label": "Test R² Score",
                    "value": f"{headline['test_r2']:.3f}",
                    "sub": "Share of variance explained",
                    "accent": "teal",
                },
                {
                    "label": "Test MAE",
                    "value": f"{headline['test_mae']:.2f}",
                    "sub": "Mean absolute error (bikes/hr)",
                    "accent": "navy",
                },
                {
                    "label": "Test MAPE",
                    "value": f"{headline['test_mape']:.1f}%",
                    "sub": "Inflated by low-demand night hours",
                    "accent": "orange",
                },
            ]
        )
    else:
        st.info("No precomputed report summaries found under `reports/`.")

    # Charts row
    col_l, col_r = st.columns(2)
    with col_l:
        monthly = df.groupby(["year_label", "mnth"], as_index=False)["cnt"].mean()
        monthly["month_name"] = monthly["mnth"].map(MONTH_NAMES)
        fig_m = px.line(
            monthly,
            x="month_name",
            y="cnt",
            color="year_label",
            markers=True,
            color_discrete_map={"2011": COLORS["navy"], "2012": COLORS["teal"]},
            category_orders={"month_name": list(MONTH_NAMES.values())},
            labels={"month_name": "Month", "cnt": "Avg Bikes / Hour", "year_label": "Year"},
        )
        fig_m.update_traces(line=dict(width=2.8), marker=dict(size=7))
        apply_plotly_theme(fig_m, "Monthly Demand Growth (2011 vs. 2012)", height=360)
        st.plotly_chart(fig_m, width="stretch")

    with col_r:
        hourly_dt = df.groupby(["hr", "day_type"], as_index=False)["cnt"].mean()
        fig_h = px.line(
            hourly_dt,
            x="hr",
            y="cnt",
            color="day_type",
            markers=True,
            color_discrete_map={
                "Working Day": COLORS["navy"],
                "Weekend": COLORS["teal"],
                "Holiday": COLORS["orange"],
            },
            labels={"hr": "Hour of Day", "cnt": "Avg Bikes / Hour", "day_type": "Day Type"},
        )
        fig_h.update_traces(line=dict(width=2.5), marker=dict(size=5.5))
        fig_h.update_xaxes(dtick=2)
        apply_plotly_theme(fig_h, "Average Hourly Demand by Day Type", height=360)
        st.plotly_chart(fig_h, width="stretch")

    # Business insights
    st.subheader("Key Business Insights")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_insight_card(
            "Bimodal Commuter Peaks",
            "Working days surge at <strong>8 AM</strong> and <strong>5–6 PM</strong>, whereas weekends follow a broad leisure curve from <strong>11 AM–5 PM</strong>.",
            accent="navy",
        )
    with c2:
        yoy_growth = (
            (df.loc[df["yr"] == 1, "cnt"].mean() / df.loc[df["yr"] == 0, "cnt"].mean() - 1) * 100
        )
        render_insight_card(
            "Strong System Growth",
            f"Average hourly demand rose <strong>+{yoy_growth:.0f}%</strong> from 2011 to 2012 — a key reason <code>days_since_start</code> and temporal splits matter.",
            accent="teal",
        )
    with c3:
        clear_mean = df.loc[df["weathersit"] == 1, "cnt"].mean()
        rain_mean = df.loc[df["weathersit"] == 3, "cnt"].mean()
        drop_pct = (1 - rain_mean / clear_mean) * 100
        render_insight_card(
            "Weather Sensitivity",
            f"Light rain/snow cuts average rentals by <strong>{drop_pct:.0f}%</strong> compared to clear skies ({rain_mean:.0f} vs. {clear_mean:.0f} bikes/hr).",
            accent="orange",
        )
    with c4:
        render_insight_card(
            "Honest Evaluation Caveats",
            "Test set excludes <strong>Summer (<code>season=2</code>)</strong>, so seasonal comparisons rely on 5-fold CV OOF results. Zero negative preds in Poisson/blend models.",
            accent="navy",
        )

    # Model artifact readiness table
    with st.expander("Model Artifact Readiness & Reproduction Commands", expanded=active_model_key is None):
        status_rows = list_model_status()
        status_df = pd.DataFrame(
            [
                {
                    "Model": s["display_name"],
                    "Artifact Path": s["rel_path"],
                    "Status": "✅ Available" if s["exists"] else "⚠️ Missing",
                    "Size (MB)": f"{s['size_mb']:.2f}" if s["size_mb"] is not None else "—",
                    "Reproduce Command": s["repro_command"],
                    "Notes": s["runtime_note"],
                }
                for s in status_rows
            ]
        )
        st.dataframe(status_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 2: Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------
def page_eda(df: pd.DataFrame) -> None:
    render_hero(
        "Exploratory Data Analysis",
        "Interactive Demand & Pattern Explorer",
        "Slice the full 2011–2012 hourly dataset by year, season, weather, and day type to inspect temporal, calendar, and environmental drivers.",
    )

    with st.container(border=True):
        st.markdown("**Filters**")
        fc1, fc2, fc3, fc4 = st.columns([1.0, 1.3, 1.4, 1.3])
        year_opt = fc1.selectbox("Year", ["All (2011–2012)", "2011", "2012"])
        seasons_sel = fc2.multiselect(
            "Season",
            options=[1, 2, 3, 4],
            default=[1, 2, 3, 4],
            format_func=lambda s: SEASON_SHORT[s],
        )
        weather_sel = fc3.multiselect(
            "Weather",
            options=[1, 2, 3, 4],
            default=[1, 2, 3, 4],
            format_func=lambda w: WEATHER_SHORT[w],
        )
        day_types_sel = fc4.multiselect(
            "Day Type",
            options=["Working Day", "Weekend", "Holiday"],
            default=["Working Day", "Weekend", "Holiday"],
        )

    mask = (
        df["season"].isin(seasons_sel)
        & df["weathersit"].isin(weather_sel)
        & df["day_type"].isin(day_types_sel)
    )
    if year_opt in ("2011", "2012"):
        mask &= df["year_label"] == year_opt
    fdf = df.loc[mask].copy()

    if fdf.empty:
        st.warning("No rows match the selected filters. Adjust one or more filter selections.")
        return

    render_kpi_grid(
        [
            {"label": "Filtered Hours", "value": f"{len(fdf):,}", "sub": f"{len(fdf)/len(df)*100:.1f}% of dataset", "accent": "navy"},
            {"label": "Avg Demand", "value": f"{fdf['cnt'].mean():.1f}", "sub": "bikes / hour", "accent": "teal"},
            {"label": "Median Demand", "value": f"{fdf['cnt'].median():.0f}", "sub": f"IQR: {fdf['cnt'].quantile(0.25):.0f}–{fdf['cnt'].quantile(0.75):.0f}", "accent": "teal"},
            {"label": "Peak Demand", "value": f"{fdf['cnt'].max():,}", "sub": "max hourly count", "accent": "orange"},
            {"label": "Avg Temp", "value": f"{fdf['temp_c'].mean():.1f}°C", "sub": f"Avg Humidity: {fdf['hum_pct'].mean():.0f}%", "accent": "navy"},
        ]
    )

    tab1, tab2, tab3 = st.tabs(["⏱️ Temporal & Trends", "📅 Calendar & Day Types", "🌦️ Weather & Environment"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            hr_avg = fdf.groupby("hr", as_index=False)["cnt"].mean()
            fig_hr = px.area(
                hr_avg,
                x="hr",
                y="cnt",
                labels={"hr": "Hour of Day", "cnt": "Avg Bikes / Hour"},
                color_discrete_sequence=[COLORS["teal"]],
            )
            fig_hr.update_traces(line=dict(width=2.6, color=COLORS["navy"]), fillcolor="rgba(0, 184, 148, 0.22)")
            fig_hr.update_xaxes(dtick=2)
            apply_plotly_theme(fig_hr, "Average Hourly Rental Demand", height=360)
            st.plotly_chart(fig_hr, width="stretch")

        with c2:
            monthly_avg = fdf.groupby(["year_label", "mnth"], as_index=False)["cnt"].mean()
            monthly_avg["month_name"] = monthly_avg["mnth"].map(MONTH_NAMES)
            fig_mo = px.bar(
                monthly_avg,
                x="month_name",
                y="cnt",
                color="year_label",
                barmode="group",
                color_discrete_map={"2011": COLORS["navy"], "2012": COLORS["teal"]},
                category_orders={"month_name": list(MONTH_NAMES.values())},
                labels={"month_name": "Month", "cnt": "Avg Bikes / Hour", "year_label": "Year"},
            )
            apply_plotly_theme(fig_mo, "Monthly Average Demand Trend", height=360)
            st.plotly_chart(fig_mo, width="stretch")

        daily = fdf.groupby("date", as_index=False)["cnt"].sum().sort_values("date")
        daily["rolling_7d"] = daily["cnt"].rolling(7, min_periods=1).mean()
        fig_d = go.Figure()
        fig_d.add_trace(
            go.Scatter(
                x=daily["date"], y=daily["cnt"], mode="lines",
                name="Daily Total", line=dict(color="rgba(130, 154, 177, 0.45)", width=1.1),
            )
        )
        fig_d.add_trace(
            go.Scatter(
                x=daily["date"], y=daily["rolling_7d"], mode="lines",
                name="7-Day Moving Avg", line=dict(color=COLORS["teal"], width=2.6),
            )
        )
        fig_d.update_xaxes(title_text="Date")
        fig_d.update_yaxes(title_text="Total Bikes / Day")
        apply_plotly_theme(fig_d, "Daily Total Rentals & 7-Day Moving Average", height=360)
        st.plotly_chart(fig_d, width="stretch")

        fig_box = px.box(
            fdf, x="hr", y="cnt",
            color_discrete_sequence=[COLORS["navy"]],
            labels={"hr": "Hour of Day", "cnt": "Hourly Rentals (cnt)"},
            points=False,
        )
        fig_box.update_traces(fillcolor="rgba(0, 184, 148, 0.35)", line=dict(color=COLORS["navy"], width=1.2))
        fig_box.update_xaxes(dtick=1)
        apply_plotly_theme(fig_box, "Hour-Wise Demand Distribution (IQR & Range)", height=390)
        st.plotly_chart(fig_box, width="stretch")

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            wk_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            wd_df = fdf.groupby("weekday_name", as_index=False)["cnt"].mean()
            wd_df["kind"] = np.where(wd_df["weekday_name"].isin(["Saturday", "Sunday"]), "Weekend", "Weekday")
            fig_wd = px.bar(
                wd_df,
                x="weekday_name",
                y="cnt",
                color="kind",
                category_orders={"weekday_name": wk_order},
                color_discrete_map={"Weekday": COLORS["navy"], "Weekend": COLORS["orange"]},
                labels={"weekday_name": "Day of Week", "cnt": "Avg Bikes / Hour", "kind": ""},
            )
            apply_plotly_theme(fig_wd, "Weekday vs. Weekend Average Demand", height=360)
            st.plotly_chart(fig_wd, width="stretch")

        with c2:
            wday_cmp = fdf.groupby(["hr", "day_type"], as_index=False)["cnt"].mean()
            fig_wday = px.line(
                wday_cmp, x="hr", y="cnt", color="day_type", markers=True,
                color_discrete_map={
                    "Working Day": COLORS["navy"],
                    "Weekend": COLORS["teal"],
                    "Holiday": COLORS["orange"],
                },
                labels={"hr": "Hour of Day", "cnt": "Avg Bikes / Hour", "day_type": "Day Type"},
            )
            fig_wday.update_xaxes(dtick=2)
            apply_plotly_theme(fig_wday, "Working Day vs. Non-Working Day Hourly Profile", height=360)
            st.plotly_chart(fig_wday, width="stretch")

        c3, c4 = st.columns([1.0, 1.3])
        with c3:
            seas_df = fdf.groupby(["season_label", "hr"], as_index=False)["cnt"].mean()
            fig_s = px.line(
                seas_df, x="hr", y="cnt", color="season_label",
                color_discrete_map={
                    "Spring": COLORS["teal"],
                    "Summer": COLORS["orange"],
                    "Fall": COLORS["navy"],
                    "Winter": COLORS["slate"],
                },
                labels={"hr": "Hour of Day", "cnt": "Avg Bikes / Hour", "season_label": "Season"},
            )
            fig_s.update_traces(line=dict(width=2.4))
            fig_s.update_xaxes(dtick=2)
            apply_plotly_theme(fig_s, "Seasonal Hourly Demand Patterns", height=370)
            st.plotly_chart(fig_s, width="stretch")

        with c4:
            hm_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            piv = fdf.pivot_table(index="weekday_name", columns="hr", values="cnt", aggfunc="mean").reindex(hm_order)
            fig_hm = go.Figure(
                data=go.Heatmap(
                    z=piv.values,
                    x=list(piv.columns),
                    y=list(piv.index),
                    colorscale=[[0.0, "#F4F7FA"], [0.35, "#7ADCCB"], [0.7, COLORS["teal"]], [1.0, COLORS["navy"]]],
                    colorbar=dict(title="Avg cnt"),
                    hovertemplate="Day: %{y}<br>Hour: %{x}:00<br>Avg Demand: %{z:.1f}<extra></extra>",
                )
            )
            fig_hm.update_xaxes(title_text="Hour of Day", dtick=2)
            fig_hm.update_yaxes(autorange="reversed")
            apply_plotly_theme(fig_hm, "Weekday × Hour Demand Heatmap", height=370)
            st.plotly_chart(fig_hm, width="stretch")

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            w_df = fdf.groupby("weathersit", as_index=False).agg(mean_cnt=("cnt", "mean"), count=("cnt", "size"))
            w_df["label"] = w_df["weathersit"].map(WEATHER_SHORT)
            fig_w = px.bar(
                w_df,
                x="label",
                y="mean_cnt",
                text=w_df.apply(lambda r: f"{r['mean_cnt']:.0f}<br>(n={int(r['count']):,})", axis=1),
                color="label",
                color_discrete_sequence=[COLORS["teal"], COLORS["navy"], COLORS["orange"], COLORS["danger"]],
                labels={"label": "Weather Situation", "mean_cnt": "Avg Bikes / Hour"},
            )
            fig_w.update_traces(textposition="outside", showlegend=False)
            fig_w.update_yaxes(range=[0, w_df["mean_cnt"].max() * 1.24])
            apply_plotly_theme(fig_w, "Weather Condition Impact on Rentals", height=370)
            st.plotly_chart(fig_w, width="stretch")
            if 4 in w_df["weathersit"].values:
                st.caption("Note: `Severe Weather (weathersit=4)` has only 3 records in the entire dataset (all in the training split).")

        with c2:
            # Temp x Humidity interaction heatmap (motivates temp_x_hum engineered feature)
            th = fdf.copy()
            th["temp_bin"] = pd.cut(th["temp_c"], bins=8).astype(str)
            th["hum_bin"] = pd.cut(th["hum_pct"], bins=6).astype(str)
            piv_th = th.pivot_table(index="hum_bin", columns="temp_bin", values="cnt", aggfunc="mean")
            fig_th = go.Figure(
                data=go.Heatmap(
                    z=piv_th.values,
                    x=list(piv_th.columns),
                    y=list(piv_th.index),
                    colorscale=[[0.0, "#EDF2F7"], [0.4, "#FFD996"], [0.75, COLORS["teal"]], [1.0, COLORS["navy"]]],
                    colorbar=dict(title="Avg cnt"),
                    hovertemplate="Temp: %{x}°C<br>Humidity: %{y}%<br>Avg cnt: %{z:.0f}<extra></extra>",
                )
            )
            fig_th.update_xaxes(title_text="Temperature Bin (°C)", tickangle=-25)
            fig_th.update_yaxes(title_text="Humidity Bin (%)")
            apply_plotly_theme(fig_th, "Temperature × Humidity Demand Interaction", height=370)
            st.plotly_chart(fig_th, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            sample_n = min(len(fdf), 2500)
            sdf = fdf.sample(n=sample_n, random_state=42)
            fig_sc1 = px.scatter(
                sdf, x="temp_c", y="cnt", color="season_label", opacity=0.45,
                color_discrete_map={
                    "Spring": COLORS["teal"],
                    "Summer": COLORS["orange"],
                    "Fall": COLORS["navy"],
                    "Winter": COLORS["slate"],
                },
                labels={"temp_c": "Temperature (°C)", "cnt": "Hourly Rentals", "season_label": "Season"},
            )
            apply_plotly_theme(fig_sc1, f"Temperature vs. Rentals (n={sample_n:,} sample)", height=350)
            st.plotly_chart(fig_sc1, width="stretch")

        with c4:
            fig_sc2 = px.scatter(
                sdf, x="hum_pct", y="cnt", color="weather_label", opacity=0.45,
                color_discrete_map={
                    "Clear": COLORS["teal"],
                    "Mist / Cloudy": COLORS["navy"],
                    "Light Rain/Snow": COLORS["orange"],
                    "Severe": COLORS["danger"],
                },
                labels={"hum_pct": "Humidity (%)", "cnt": "Hourly Rentals", "weather_label": "Weather"},
            )
            apply_plotly_theme(fig_sc2, f"Humidity vs. Rentals (n={sample_n:,} sample)", height=350)
            st.plotly_chart(fig_sc2, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 3: Interactive Demand Forecasting
# ---------------------------------------------------------------------------
def page_forecasting(df: pd.DataFrame, df_lag: pd.DataFrame, active_model_key: str | None) -> None:
    render_hero(
        "Interactive Forecasting",
        "24-Hour-Ahead Bike Demand Predictor",
        (
            "Generate real model predictions using the repository's exact 35-feature preprocessing pipeline "
            "and strictly leakage-safe historical lags (observations >= 24 hours prior)."
        ),
    )

    if active_model_key is None:
        render_missing_models_callout()
        return

    model, err = cached_load_model(active_model_key)
    if model is None:
        st.error(err or "Unable to load selected model artifact.")
        return

    train_df, test_df, X_train, _, _, _ = cached_splits()
    thresholds = get_demand_thresholds(train_df)
    spec = MODEL_SPEC_MAP[active_model_key]

    left, right = st.columns([1.05, 1.0], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### Prediction Controls")
            mode = st.radio(
                "Input mode",
                ["Historical Day Scenario (2011–2012)", "Custom Date / What-If"],
                horizontal=True,
            )

            default_test_mid = pd.Timestamp(test_df["dteday"].iloc[len(test_df) // 2]).date()
            min_date = dt.date(2011, 1, 1)
            max_date = dt.date(2012, 12, 31) if mode.startswith("Historical") else dt.date(2013, 12, 31)

            c_d, c_h = st.columns(2)
            target_date = c_d.date_input(
                "Date",
                value=default_test_mid,
                min_value=min_date,
                max_value=max_date,
            )
            hour = c_h.slider("Hour of Day", 0, 23, 17, format="%d:00")

            # Auto-fill weather defaults from historical row if available
            hist_match = df[(df["dteday"] == target_date.strftime("%Y-%m-%d")) & (df["hr"] == hour)]
            has_hist_weather = not hist_match.empty

            if has_hist_weather and mode.startswith("Historical"):
                hr_row = hist_match.iloc[0]
                def_season = int(hr_row["season"])
                def_weather = int(hr_row["weathersit"])
                def_temp_c = float(round(hr_row["temp"] * TEMP_MAX_C, 1))
                def_hum_pct = int(round(hr_row["hum"] * HUM_MAX_PCT))
                def_wind_kmh = float(round(hr_row["windspeed"] * WINDSPEED_MAX_KMH, 1))
                def_holiday = int(hr_row["holiday"])
                def_workingday = int(hr_row["workingday"])
            else:
                py_wd = target_date.weekday()
                def_season = infer_season_from_month(target_date.month)
                def_weather = 1
                def_temp_c = 20.0
                def_hum_pct = 55
                def_wind_kmh = 12.0
                def_holiday = 0
                def_workingday = 1 if py_wd < 5 else 0

            c_s, c_w = st.columns(2)
            season = c_s.selectbox(
                "Season",
                options=[1, 2, 3, 4],
                index=def_season - 1,
                format_func=lambda s: SEASON_MAP[s],
            )
            weathersit = c_w.selectbox(
                "Weather Condition",
                options=[1, 2, 3, 4],
                index=def_weather - 1,
                format_func=lambda w: WEATHER_MAP[w],
            )
            if weathersit == 4:
                st.caption("⚠️ Severe weather (`class 4`) occurs only 3 times in training; predictions carry higher uncertainty.")

            temp_c = st.slider("Temperature (°C)", min_value=0.0, max_value=41.0, value=float(np.clip(def_temp_c, 0.0, 41.0)), step=0.5)
            c_hu, c_wi = st.columns(2)
            hum_pct = c_hu.slider("Humidity (%)", min_value=0, max_value=100, value=int(np.clip(def_hum_pct, 0, 100)))
            wind_kmh = c_wi.slider("Wind Speed (km/h)", min_value=0.0, max_value=57.0, value=float(np.clip(def_wind_kmh, 0.0, 57.0)), step=0.5)

            c_wd, c_hol = st.columns(2)
            holiday = int(c_hol.checkbox("Public Holiday", value=bool(def_holiday)))
            workingday_raw = int(c_wd.checkbox("Working Day", value=bool(def_workingday)))
            if holiday == 1 and workingday_raw == 1:
                st.warning("A public holiday cannot also be a working day — setting **Working Day = 0** for valid input.")
                workingday = 0
            else:
                workingday = workingday_raw

            uci_wd = infer_uci_weekday(target_date)
            st.caption(
                f"Calendar context: **{WEEKDAY_NAMES[uci_wd]}** · Normalized model inputs → "
                f"`temp={temp_c / TEMP_MAX_C:.3f}`, `hum={hum_pct / HUM_MAX_PCT:.2f}`, "
                f"`windspeed={wind_kmh / WINDSPEED_MAX_KMH:.3f}`"
            )

        # Resolve strictly leakage-safe historical lags
        lag_info = resolve_historical_lags(df_lag, target_date, hour)
        with st.container(border=True):
            st.markdown("#### Historical Lag Inputs (Strictly `≤ t − 24h`)")
            l1, l2 = st.columns(2)
            if lag_info["has_exact_lag_168h"]:
                l1.metric("lag_168h (7 days ago)", f"{lag_info['lag_168h']:.0f} bikes", help="Observed exact timestamp t - 168h")
            else:
                l1.metric("lag_168h (7 days ago)", "NaN (missing)", help="Unavailable in history — imputed inside pipeline by training median.")
            if lag_info["has_rolling_24h"]:
                l2.metric(
                    "rolling_mean_24h",
                    f"{lag_info['rolling_mean_24h']:.1f} bikes",
                    help=f"Mean of {lag_info['rolling_24h_obs_count']} valid observations in [t-47h, t-24h].",
                )
            else:
                l2.metric("rolling_mean_24h", "NaN (missing)", help="No historical observations in [t-47h, t-24h] — imputed by training median.")
            st.caption(
                "No target value from the forecast timestamp or the prior 23 hours is ever used. "
                "When a lag is missing in history (`2011-01-01`–`2012-12-31`), it stays `NaN` and is imputed by the fitted pipeline's `SimpleImputer(strategy='median')`."
            )

    # Validate & predict
    try:
        feature_row = prepare_prediction_row(
            target_date=target_date,
            hour=hour,
            season=season,
            weathersit=weathersit,
            temp_norm=float(np.clip(temp_c / TEMP_MAX_C, 0.0, 1.0)),
            hum_norm=float(np.clip(hum_pct / HUM_MAX_PCT, 0.0, 1.0)),
            windspeed_norm=float(np.clip(wind_kmh / WINDSPEED_MAX_KMH, 0.0, 1.0)),
            workingday=workingday,
            holiday=holiday,
            lag_values=lag_info,
            reference_columns=list(X_train.columns),
        )
        pred_res = predict_demand(model, feature_row, thresholds)
    except Exception as exc:
        with right:
            st.error(f"Prediction failed: {exc}")
        return

    with right:
        cat = pred_res["category"]
        actual_html = ""
        if lag_info["actual_cnt"] is not None:
            actual_val = lag_info["actual_cnt"]
            err_val = pred_res["prediction"] - actual_val
            actual_html = (
                f"<div style='margin-top:0.85rem;padding-top:0.75rem;border-top:1px solid rgba(255,255,255,0.16);"
                f"display:flex;justify-content:space-between;font-size:0.9rem;'>"
                f"<span>Historical Actual (evaluation reference): <strong>{actual_val:.0f} bikes</strong></span>"
                f"<span>Error (pred − actual): <strong>{err_val:+.0f}</strong></span>"
                f"</div>"
            )
        pred_html = (
            f'<div class="pred-card">'
            f'<div class="pred-eyebrow">Predicted Hourly Rental Demand · {target_date.strftime("%Y-%m-%d")} at {hour:02d}:00</div>'
            f'<div class="pred-number">{pred_res["rounded_prediction"]:,} <span class="pred-unit">bikes / hour</span></div>'
            f'<div style="margin-top:0.45rem;">'
            f'<span style="display:inline-block;padding:0.25rem 0.7rem;border-radius:999px;font-size:0.78rem;font-weight:700;background:{cat["color"]};color:#FFFFFF;">{cat["label"]}</span>'
            f'<span style="font-size:0.82rem;color:#CBD5E1;margin-left:0.55rem;">{cat["note"]}</span>'
            f'</div>'
            f'{actual_html}'
            f'</div>'
        )
        st.markdown(pred_html, unsafe_allow_html=True)

        if pred_res["was_negative_raw"]:
            st.warning(
                f"The selected model produced a raw negative prediction ({pred_res['raw_prediction']:.1f} bikes/hr), "
                "which is floored at `0` for operational display. Use the clipped blend or Poisson HGBR model to eliminate negative outputs."
            )

        st.caption(
            f"**Model used:** `{spec.display_name}` (`{spec.path.name}`) · "
            f"Thresholds from training-set quantiles (`Low < {thresholds['low_max']:.0f}`, "
            f"`Moderate {thresholds['low_max']:.0f}–{thresholds['moderate_max']-1:.0f}`, "
            f"`High {thresholds['moderate_max']:.0f}–{thresholds['peak_min']-1:.0f}`, "
            f"`Peak ≥ {thresholds['peak_min']:.0f}`)."
        )

        # Day profile chart (if historical day exists in dataset)
        day_profile = predict_day_profile(model, df_lag, target_date)
        if not day_profile.empty:
            fig_day = go.Figure()
            fig_day.add_trace(
                go.Scatter(
                    x=day_profile["hr"], y=day_profile["actual"], mode="lines+markers",
                    name="Actual Demand", line=dict(color=COLORS["navy"], width=2.4), marker=dict(size=6),
                )
            )
            fig_day.add_trace(
                go.Scatter(
                    x=day_profile["hr"], y=day_profile["predicted"], mode="lines+markers",
                    name="24h-Ahead Forecast", line=dict(color=COLORS["teal"], width=2.4, dash="dash"), marker=dict(size=6),
                )
            )
            fig_day.add_trace(
                go.Scatter(
                    x=[hour], y=[pred_res["prediction"]], mode="markers",
                    name="Your Scenario", marker=dict(color=COLORS["orange"], size=13, line=dict(color=COLORS["navy"], width=1.5)),
                )
            )
            fig_day.update_xaxes(title_text="Hour of Day", dtick=2)
            fig_day.update_yaxes(title_text="Bikes / Hour")
            apply_plotly_theme(fig_day, f"Full-Day Forecast vs. Actual ({target_date.strftime('%Y-%m-%d')})", height=345)
            st.plotly_chart(fig_day, width="stretch")

            total_act = day_profile["actual"].sum()
            total_pred = day_profile["predicted"].sum()
            st.info(
                f"**Day Total:** Predicted **{total_pred:,.0f}** bikes vs. Actual **{total_act:,.0f}** bikes "
                f"(difference: **{total_pred - total_act:+,.0f}**, {(total_pred - total_act) / max(total_act, 1) * 100:+.1f}%)."
            )
        else:
            # What-if temperature sensitivity curve at the chosen date & hour
            temps_c = np.linspace(0.0, 41.0, 22)
            sens_preds = []
            for tc in temps_c:
                r = prepare_prediction_row(
                    target_date=target_date,
                    hour=hour,
                    season=season,
                    weathersit=weathersit,
                    temp_norm=float(tc / TEMP_MAX_C),
                    hum_norm=float(hum_pct / HUM_MAX_PCT),
                    windspeed_norm=float(wind_kmh / WINDSPEED_MAX_KMH),
                    workingday=workingday,
                    holiday=holiday,
                    lag_values=lag_info,
                    reference_columns=list(X_train.columns),
                )
                sens_preds.append(max(0.0, float(np.asarray(model.predict(r), dtype=float).ravel()[0])))
            fig_sens = go.Figure()
            fig_sens.add_trace(
                go.Scatter(
                    x=temps_c, y=sens_preds, mode="lines",
                    name="Predicted Demand", line=dict(color=COLORS["teal"], width=2.8),
                )
            )
            fig_sens.add_trace(
                go.Scatter(
                    x=[temp_c], y=[pred_res["prediction"]], mode="markers",
                    name="Selected Temp", marker=dict(color=COLORS["orange"], size=12, line=dict(color=COLORS["navy"], width=1.5)),
                )
            )
            fig_sens.update_xaxes(title_text="Temperature (°C)")
            fig_sens.update_yaxes(title_text="Predicted Bikes / Hour")
            apply_plotly_theme(fig_sens, "Temperature Sensitivity Curve (Holding Other Inputs Fixed)", height=345)
            st.plotly_chart(fig_sens, width="stretch")

            if target_date > dt.date(2012, 12, 31):
                st.warning(
                    "Note: Dates after `2012-12-31` extrapolate `days_since_start` beyond the two-year training window; "
                    "tree-based models cap trend splits at the maximum training date."
                )


# ---------------------------------------------------------------------------
# PAGE 4: Model Performance Comparison
# ---------------------------------------------------------------------------
def page_model_performance(reports: dict[str, Any], active_model_key: str | None) -> None:
    render_hero(
        "Model Performance",
        "Benchmark & Cross-Validation Comparison",
        (
            "Compare baseline, tuned gradient-boosting families, and weighted ensembles using chronological "
            "5-fold TimeSeriesSplit CV (primary: gap=24) and single held-out test evaluation."
        ),
        badge_html='<span class="badge badge-muted">Recorded Experiment Reports</span> <span class="badge badge-teal">Zero Retraining Claimed</span>',
    )

    unified = build_unified_model_table(reports)
    opt_comp = reports.get("opt_model_comparison")
    blend_comp = reports.get("blend_comparison")
    lofo_df = reports.get("blend_lofo")
    headline = get_best_recorded_headline(reports)

    if unified.empty:
        st.warning("No report CSV/JSON files were found in `reports/`.")
        return

    if headline:
        ci = headline.get("test_rmse_ci_95") or [np.nan, np.nan]
        render_kpi_grid(
            [
                {"label": "Best Model (by CV)", "value": "Blend", "sub": headline["model_name"], "accent": "teal"},
                {"label": "CV RMSE (gap=24)", "value": f"{headline['cv_rmse_gap24']:.2f}", "sub": f"± {headline['cv_rmse_std']:.2f} (wins 5/5 folds vs baseline)", "accent": "navy"},
                {"label": "Test RMSE", "value": f"{headline['test_rmse']:.2f}", "sub": f"95% CI: [{ci[0]:.1f}, {ci[1]:.1f}]", "accent": "teal"},
                {"label": "Test R² / MAE", "value": f"{headline['test_r2']:.3f}", "sub": f"MAE: {headline['test_mae']:.2f} bikes/hr", "accent": "navy"},
                {"label": "Test MAPE", "value": f"{headline['test_mape']:.1f}%", "sub": f"Neg. preds: {headline['neg_preds']}", "accent": "orange"},
            ]
        )

    st.info(
        "**Provenance & MAPE Note:** Metrics below are loaded directly from existing recorded experiment outputs "
        "(`reports/model_optimization/` and `reports/blend_experiment/`) — no experiments were rerun. "
        "Global **MAPE** is heavily inflated by low-demand overnight hours (0–5h); rely on **RMSE**, **MAE**, and **R²** "
        "alongside segment diagnostics for operational decisions."
    )

    # Optional live check card if a model is loaded
    if active_model_key is not None:
        live_metrics, _, _, live_err = cached_live_eval(active_model_key)
        if live_metrics:
            ci = live_metrics["rmse_ci_95"]
            st.success(
                f"**Live Loaded Model Check (`{MODEL_SPEC_MAP[active_model_key].path.name}` evaluated on test set, n={live_metrics['n']:,}):** "
                f"RMSE **{live_metrics['rmse']:.2f}** (95% CI [{ci[0]:.1f}, {ci[1]:.1f}]) · "
                f"MAE **{live_metrics['mae']:.2f}** · R² **{live_metrics['r2']:.4f}** · "
                f"MAPE **{live_metrics['mape']:.1f}%** · Neg. preds **{live_metrics['n_negative_preds']}**."
            )
        elif live_err:
            st.warning(live_err)

    # Charts
    col1, col2 = st.columns(2)
    with col1:
        cv_plot_df = unified.dropna(subset=["CV RMSE (gap=24)"]).sort_values("CV RMSE (gap=24)")
        fig_cv = go.Figure()
        fig_cv.add_trace(
            go.Bar(
                y=cv_plot_df["Model"], x=cv_plot_df["CV RMSE (gap=24)"], orientation="h",
                name="CV gap=24 (primary)", marker_color=COLORS["teal"],
                text=cv_plot_df["CV RMSE (gap=24)"].round(2), textposition="outside",
            )
        )
        fig_cv.add_trace(
            go.Bar(
                y=cv_plot_df["Model"], x=cv_plot_df["CV RMSE (gap=0)"], orientation="h",
                name="CV gap=0", marker_color=COLORS["navy"], opacity=0.72,
            )
        )
        fig_cv.update_layout(barmode="group")
        fig_cv.update_yaxes(autorange="reversed")
        fig_cv.update_xaxes(title_text="Mean CV RMSE (bikes/hour, lower is better)", range=[0, cv_plot_df["CV RMSE (gap=24)"].max() * 1.18])
        apply_plotly_theme(fig_cv, "Cross-Validation RMSE Comparison (All Models)", height=470)
        st.plotly_chart(fig_cv, width="stretch")

    with col2:
        tested_df = unified.dropna(subset=["Test RMSE"]).sort_values("Test RMSE")
        err_hi = tested_df["Test CI High"] - tested_df["Test RMSE"]
        err_lo = tested_df["Test RMSE"] - tested_df["Test CI Low"]
        fig_te = go.Figure()
        fig_te.add_trace(
            go.Bar(
                x=tested_df["Model"],
                y=tested_df["Test RMSE"],
                error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color=COLORS["navy"], thickness=1.8),
                marker_color=[COLORS["teal"] if i == 0 else COLORS["navy"] if i == 1 else COLORS["orange"] if i == 2 else COLORS["slate"] for i in range(len(tested_df))],
                text=tested_df["Test RMSE"].round(2),
                textposition="outside",
                name="Test RMSE",
            )
        )
        fig_te.update_yaxes(title_text="Test RMSE (bikes/hour)", range=[0, tested_df["Test CI High"].max() * 1.18])
        fig_te.update_xaxes(tickangle=-15)
        apply_plotly_theme(fig_te, "Held-Out Test RMSE with 95% Bootstrap CI", height=470)
        st.plotly_chart(fig_te, width="stretch")

    # Fold-by-fold consistency + LOFO weight stability
    c3, c4 = st.columns([1.25, 1.0])
    with c3:
        if blend_comp is not None and not blend_comp.empty:
            show_models = [
                BASELINE_NAME,
                "HGBR (tuned, poisson, es='auto')",
                "HGBR (tuned, poisson, es=False)",
                "CV-Best Blend clip>=0 (0.5, 0.1, 0.4)",
            ]
            sub_b = blend_comp[blend_comp["model"].isin(show_models)]
            fig_f = go.Figure()
            palette_map = {
                BASELINE_NAME: COLORS["slate"],
                "HGBR (tuned, poisson, es='auto')": COLORS["orange"],
                "HGBR (tuned, poisson, es=False)": COLORS["navy"],
                "CV-Best Blend clip>=0 (0.5, 0.1, 0.4)": COLORS["teal"],
            }
            for r in sub_b.to_dict("records"):
                ys = [r.get(f"fold_{k}_rmse_g24") for k in range(1, 6)]
                fig_f.add_trace(
                    go.Scatter(
                        x=[f"Fold {k}" for k in range(1, 6)],
                        y=ys,
                        mode="lines+markers",
                        name=r["model"],
                        line=dict(
                            color=palette_map.get(r["model"], COLORS["navy"]),
                            width=3.0 if "Blend" in r["model"] else 2.0,
                            dash="dash" if r["model"] == BASELINE_NAME else "solid",
                        ),
                        marker=dict(size=7),
                    )
                )
            fig_f.update_yaxes(title_text="Validation RMSE (bikes/hour)")
            apply_plotly_theme(fig_f, "Fold-by-Fold RMSE Consistency (TimeSeriesSplit gap=24)", height=365)
            st.plotly_chart(fig_f, width="stretch")

    with c4:
        if lofo_df is not None and not lofo_df.empty:
            fig_lw = go.Figure()
            fig_lw.add_trace(go.Bar(x=[f"Fold {i}" for i in lofo_df["held_out_fold"]], y=lofo_df["w_hgbr_noes"], name="HGBR (es=False)", marker_color=COLORS["teal"]))
            fig_lw.add_trace(go.Bar(x=[f"Fold {i}" for i in lofo_df["held_out_fold"]], y=lofo_df["w_gbr_tuned"], name="GBR (tuned)", marker_color=COLORS["navy"]))
            fig_lw.add_trace(go.Bar(x=[f"Fold {i}" for i in lofo_df["held_out_fold"]], y=lofo_df["w_catboost"], name="CatBoost", marker_color=COLORS["orange"]))
            fig_lw.update_layout(barmode="stack")
            fig_lw.update_yaxes(title_text="Optimal Inner-Fold Weight", range=[0, 1.05])
            apply_plotly_theme(fig_lw, "LOFO Nested Blend Weight Stability", height=365)
            st.plotly_chart(fig_lw, width="stretch")

    # Full unified comparison table
    st.subheader("Detailed Metrics Table")
    fmt_df = unified.copy()
    st.dataframe(
        fmt_df.style.format(
            {
                "CV RMSE (gap=24)": "{:.2f}",
                "CV Std (gap=24)": "{:.2f}",
                "CV RMSE (gap=0)": "{:.2f}",
                "Test RMSE": "{:.2f}",
                "Test CI Low": "{:.1f}",
                "Test CI High": "{:.1f}",
                "Test MAE": "{:.2f}",
                "Test R²": "{:.4f}",
                "Test MAPE (%)": "{:.1f}%",
                "Test Bias": "{:+.2f}",
                "Neg. Preds (Test)": "{:.0f}",
            },
            na_rep="—",
        ),
        width="stretch",
        hide_index=True,
    )

    if opt_comp is not None and not opt_comp.empty:
        with st.expander("View Raw Optimization Benchmark CSV (11 runs)"):
            st.dataframe(opt_comp, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 5: Residual & Error Analysis
# ---------------------------------------------------------------------------
def page_residual_analysis(reports: dict[str, Any], active_model_key: str | None) -> None:
    render_hero(
        "Residual & Error Analysis",
        "Diagnostics Across Time, Seasons & Segments",
        (
            "Diagnose where predictions excel or struggle — including hourly bias, weekday vs. weekend "
            "behavior, seasonal generalization, and weather-condition errors."
        ),
    )

    st.warning(
        "**Important Seasonal Limitation:** The held-out chronological test set (`2012-08-07` → `2012-12-31`, `3,475` rows) "
        "contains **zero Summer (`season=2`) observations**. Therefore, all seasonal comparisons below default to **5-Fold CV Out-of-Fold (`gap=24`)**, "
        "which covers all 4 seasons honestly."
    )

    seg_all = reports.get("blend_segment_diagnostics")
    if seg_all is None or seg_all.empty:
        seg_all = reports.get("opt_segment_diagnostics")

    # Section A: Live Row-Level Residuals (if a model artifact is loaded)
    st.subheader("1. Actual vs. Predicted & Residual Plots")
    if active_model_key is not None:
        live_metrics, pred_df, _, live_err = cached_live_eval(active_model_key)
        if pred_df is not None and live_metrics is not None:
            st.markdown(
                f"<span class='badge badge-teal'>Live Test Predictions · {MODEL_SPEC_MAP[active_model_key].display_name}</span>",
                unsafe_allow_html=True,
            )
            st.write("")
            render_kpi_grid(
                [
                    {"label": "Residual Mean (Bias)", "value": f"{live_metrics['res_mean']:+.2f}", "sub": "actual − pred (bikes/hr)", "accent": "navy"},
                    {"label": "Residual Median", "value": f"{live_metrics['res_median']:+.2f}", "sub": f"IQR: {live_metrics['res_iqr']:.1f}", "accent": "teal"},
                    {"label": "5th–95th Pct", "value": f"[{live_metrics['res_q05']:.0f}, {live_metrics['res_q95']:.0f}]", "sub": "90% error band (bikes)", "accent": "navy"},
                    {"label": "Max Abs Error", "value": f"{live_metrics['max_abs_error']:.0f}", "sub": "Worst single hour", "accent": "orange"},
                    {"label": "Negative Preds", "value": f"{live_metrics['n_negative_preds']}", "sub": f"{live_metrics['pct_negative_preds']:.2f}% of test hours", "accent": "orange"},
                ]
            )
            c1, c2 = st.columns(2)
            with c1:
                lim = float(max(pred_df["actual"].max(), pred_df["pred"].max())) * 1.03
                fig_ap = px.scatter(
                    pred_df, x="actual", y="pred", color="day_type", opacity=0.45,
                    color_discrete_map={"Working Day": COLORS["navy"], "Weekend": COLORS["teal"], "Holiday": COLORS["orange"]},
                    labels={"actual": "Actual Demand (cnt)", "pred": "Predicted Demand", "day_type": "Day Type"},
                )
                fig_ap.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfect Fit (y = x)", line=dict(color=COLORS["danger"], dash="dash", width=1.6)))
                apply_plotly_theme(fig_ap, "Actual vs. Predicted Demand (Test Set)", height=390)
                st.plotly_chart(fig_ap, width="stretch")

            with c2:
                fig_rvp = px.scatter(
                    pred_df, x="pred", y="residual", color="day_type", opacity=0.42,
                    color_discrete_map={"Working Day": COLORS["navy"], "Weekend": COLORS["teal"], "Holiday": COLORS["orange"]},
                    labels={"pred": "Predicted Demand", "residual": "Residual (actual − pred)", "day_type": "Day Type"},
                )
                fig_rvp.add_hline(y=0, line_dash="dash", line_color=COLORS["danger"], line_width=1.5)
                apply_plotly_theme(fig_rvp, "Residuals vs. Predicted Values", height=390)
                st.plotly_chart(fig_rvp, width="stretch")

            c3, c4 = st.columns([1.0, 1.35])
            with c3:
                fig_hist = px.histogram(
                    pred_df, x="residual", nbins=60,
                    color_discrete_sequence=[COLORS["teal"]],
                    labels={"residual": "Residual (actual − pred, bikes/hr)", "count": "Hours"},
                )
                fig_hist.add_vline(x=0, line_dash="dash", line_color=COLORS["navy"], line_width=1.6)
                fig_hist.add_vline(x=live_metrics["res_mean"], line_color=COLORS["orange"], line_width=2.0)
                apply_plotly_theme(fig_hist, "Residual Distribution (Test Set)", height=350)
                st.plotly_chart(fig_hist, width="stretch")

            with c4:
                w_err = compute_weather_error_table(pred_df)
                fig_we = px.bar(
                    w_err, x="weather_label", y="rmse",
                    text=w_err.apply(lambda r: f"{r['rmse']:.1f} (n={int(r['n']):,})", axis=1),
                    color_discrete_sequence=[COLORS["navy"]],
                    labels={"weather_label": "Weather Condition", "rmse": "Test RMSE (bikes/hr)"},
                )
                fig_we.update_traces(textposition="outside", marker_color=[COLORS["teal"], COLORS["navy"], COLORS["orange"]][:len(w_err)])
                fig_we.update_yaxes(range=[0, w_err["rmse"].max() * 1.25])
                apply_plotly_theme(fig_we, "Error by Weather Condition (Test Set)", height=350)
                st.plotly_chart(fig_we, width="stretch")

            # Time-window actual vs predicted series
            min_ts, max_ts = pred_df["timestamp"].min().date(), pred_df["timestamp"].max().date()
            win_start = st.date_input("Inspect 14-day test window starting", value=min_ts + dt.timedelta(days=30), min_value=min_ts, max_value=max_ts)
            win_end = pd.Timestamp(win_start) + pd.Timedelta(days=14)
            ts_sub = pred_df[(pred_df["timestamp"] >= pd.Timestamp(win_start)) & (pred_df["timestamp"] <= win_end)]
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(x=ts_sub["timestamp"], y=ts_sub["actual"], mode="lines", name="Actual", line=dict(color=COLORS["navy"], width=2.0)))
            fig_ts.add_trace(go.Scatter(x=ts_sub["timestamp"], y=ts_sub["pred"], mode="lines", name="Predicted", line=dict(color=COLORS["teal"], width=2.0, dash="dash")))
            fig_ts.update_xaxes(title_text="Timestamp")
            fig_ts.update_yaxes(title_text="Bikes / Hour")
            apply_plotly_theme(fig_ts, "Hourly Actual vs. Predicted Time Series", height=330)
            st.plotly_chart(fig_ts, width="stretch")
        elif live_err:
            st.info(live_err)
    else:
        st.info(
            "Row-level scatter plots (Actual vs. Predicted, Residuals vs. Predicted, Weather Error) require a loaded `.joblib` model artifact. "
            "Run `python reproduce.py` locally to enable them — **all recorded segment diagnostics below are already available!**"
        )

    # Section B: Recorded Segment Diagnostics (works with or without .joblib!)
    st.subheader("2. Segment Diagnostics (Recorded Reports)")
    if seg_all is None or seg_all.empty:
        st.warning("No segment diagnostics CSV found under `reports/`.")
        return

    avail_models = seg_all["model"].unique().tolist()
    default_m_idx = next((i for i, m in enumerate(avail_models) if "Blend" in m), 0)
    sc1, sc2 = st.columns([1.4, 1.0])
    chosen_model = sc1.selectbox("Model (from recorded diagnostics)", avail_models, index=default_m_idx)
    eval_split = sc2.radio(
        "Evaluation Dataset",
        ["cv_oof_gap24", "test"],
        format_func=lambda s: "5-Fold CV OOF gap=24 (All 4 seasons)" if s == "cv_oof_gap24" else "Held-Out Test (No Summer)",
        horizontal=True,
    )

    ddf = seg_all[(seg_all["model"] == chosen_model) & (seg_all["dataset"] == eval_split)].copy()
    cv_ddf = seg_all[(seg_all["model"] == chosen_model) & (seg_all["dataset"] == "cv_oof_gap24")].copy()

    # Hour RMSE & Bias
    hr_df = ddf[ddf["segment_group"] == "hour"].copy()
    hr_df["hr"] = hr_df["segment"].str.replace("hr_", "").astype(int)
    hr_df = hr_df.sort_values("hr")

    c1, c2 = st.columns(2)
    with c1:
        fig_hrmse = px.bar(
            hr_df, x="hr", y="rmse",
            color_discrete_sequence=[COLORS["navy"]],
            labels={"hr": "Hour of Day", "rmse": "RMSE (bikes/hr)"},
        )
        fig_hrmse.add_vrect(x0=-0.5, x1=5.5, fillcolor=COLORS["orange"], opacity=0.12, line_width=0, annotation_text="Night (0–5h)", annotation_position="top left")
        fig_hrmse.update_xaxes(dtick=2)
        apply_plotly_theme(fig_hrmse, "Error by Hour — RMSE", height=350)
        st.plotly_chart(fig_hrmse, width="stretch")

    with c2:
        fig_hbias = go.Figure()
        bar_colors = [COLORS["teal"] if b >= 0 else COLORS["orange"] for b in hr_df["mean_bias"]]
        fig_hbias.add_trace(go.Bar(x=hr_df["hr"], y=hr_df["mean_bias"], marker_color=bar_colors, name="Mean Bias"))
        fig_hbias.add_hline(y=0, line_color=COLORS["navy"], line_width=1.4, line_dash="dot")
        fig_hbias.update_xaxes(title_text="Hour of Day", dtick=2)
        fig_hbias.update_yaxes(title_text="Mean Bias (pred − actual)")
        apply_plotly_theme(fig_hbias, "Error by Hour — Mean Bias (pred − actual)", height=350)
        st.plotly_chart(fig_hbias, width="stretch")

    # Seasonal (ALWAYS CV OOF for complete 4-season fairness!) & Weekday/Weekend
    c3, c4 = st.columns(2)
    with c3:
        seas_df = cv_ddf[cv_ddf["segment_group"] == "season"].copy()
        fig_seas = px.bar(
            seas_df, x="segment", y="rmse",
            text=seas_df.apply(lambda r: f"{r['rmse']:.1f}<br>(n={int(r['n']):,})", axis=1),
            color_discrete_sequence=[COLORS["teal"]],
            labels={"segment": "Season (CV OOF gap=24)", "rmse": "RMSE (bikes/hr)"},
        )
        fig_seas.update_traces(textposition="outside", marker_color=[COLORS["teal"], COLORS["orange"], COLORS["navy"], COLORS["slate"]][:len(seas_df)])
        fig_seas.update_yaxes(range=[0, seas_df["rmse"].max() * 1.25])
        apply_plotly_theme(fig_seas, "Error by Season — 5-Fold CV OOF (All 4 Seasons)", height=370)
        st.plotly_chart(fig_seas, width="stretch")

    with c4:
        dt_segs = [
            ("working_day", "day_type", "Working Day"),
            ("weekend_all", "day_type", "Weekend (All)"),
            ("saturday", "weekend_day", "Saturday"),
            ("sunday", "weekend_day", "Sunday"),
            ("holiday_non_weekend", "day_type", "Holiday"),
        ]
        dt_rows = []
        for seg_name, grp_name, disp in dt_segs:
            match = ddf[(ddf["segment_group"] == grp_name) & (ddf["segment"] == seg_name)]
            if not match.empty:
                r = match.iloc[0]
                dt_rows.append({"Segment": disp, "RMSE": r["rmse"], "MAE": r["mae"], "Bias": r["mean_bias"], "n": int(r["n"])})
        dt_plot = pd.DataFrame(dt_rows)
        if not dt_plot.empty:
            fig_dt = px.bar(
                dt_plot, x="Segment", y="RMSE",
                text=dt_plot.apply(lambda r: f"{r['RMSE']:.1f}", axis=1),
                color="Segment",
                color_discrete_sequence=[COLORS["navy"], COLORS["teal"], COLORS["orange"], "#E69524", COLORS["danger"]],
                labels={"RMSE": "RMSE (bikes/hr)"},
            )
            fig_dt.update_traces(textposition="outside", showlegend=False)
            fig_dt.update_yaxes(range=[0, dt_plot["RMSE"].max() * 1.22])
            apply_plotly_theme(fig_dt, "Weekday, Weekend & Holiday Error", height=370)
            st.plotly_chart(fig_dt, width="stretch")

    # Residual quantile summary table for key segments
    with st.expander("View Segment Residual Quantiles & Negative Prediction Audit"):
        show_cols = ["segment_group", "segment", "n", "mean_demand", "rmse", "mae", "mape", "mean_bias", "res_q05", "res_median", "res_q95", "res_iqr", "n_negative_preds"]
        keep = [c for c in show_cols if c in ddf.columns]
        st.dataframe(ddf[keep].sort_values(["segment_group", "segment"]), width="stretch", hide_index=True)

    # Static existing report plot preview (optional, no duplication)
    plot_path = Path(__file__).resolve().parent / "reports" / "blend_experiment" / "peak_vs_night_tradeoff.png"
    if plot_path.is_file():
        with st.expander("Reference Plot from Blend Experiment (Peak vs. Night Tradeoff)"):
            st.image(str(plot_path), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 6: Feature Importance
# ---------------------------------------------------------------------------
def page_feature_importance(active_model_key: str | None) -> None:
    render_hero(
        "Feature Importance",
        "What Drives Hourly Bike Demand?",
        "Understand which temporal, weather, calendar, and 24h-ahead lag features drive model predictions — with transparent method labeling.",
    )

    # Lag & rolling feature explanation (always helpful & accurate)
    c1, c2 = st.columns(2)
    with c1:
        render_insight_card(
            "lag_168h — Weekly Demand Anchor",
            "Captures the exact rental count from the <strong>same hour, 7 days earlier</strong> (<code>t − 168h</code>). "
            "Anchored overnight &amp; commuting baselines, cutting CV RMSE by <strong>~3 bikes/hr</strong> and slashing low-demand MAPE.",
            accent="teal",
        )
    with c2:
        render_insight_card(
            "rolling_mean_24h — Recent Daily Level",
            "Average hourly demand across the prior 24h window strictly shifted by <strong>≥ 24h</strong> (<code>t − 47h</code> to <code>t − 24h</code>). "
            "Computed on a continuous hourly grid (<code>freq='h'</code>) so all <strong>165 missing timestamps stay <code>NaN</code></strong> (never zero-filled).",
            accent="orange",
        )

    if active_model_key is None:
        render_missing_models_callout()
        st.subheader("Active 35-Feature Pipeline Architecture")
        arch_rows = (
            [{"Group": "One-Hot Encoded (14 cols out)", "Features": ", ".join(ONEHOT_COLS), "Transform": "OneHotEncoder(handle_unknown='ignore')"},
             {"Group": "Passthrough (18 cols)", "Features": ", ".join(PASSTHROUGH_COLS), "Transform": "Passed unchanged"},
             {"Group": "Scaled Trend (1 col)", "Features": ", ".join(SCALE_COLS), "Transform": "StandardScaler()"},
             {"Group": "Active 24h-Ahead Lags (2 cols)", "Features": ", ".join(ACTIVE_LAG_COLS), "Transform": "SimpleImputer(strategy='median')"}]
        )
        st.dataframe(pd.DataFrame(arch_rows), width="stretch", hide_index=True)
        st.caption(
            "Live feature importance bars are intentionally withheld when no model artifact is loaded (no fabricated values). "
            "Run `python reproduce.py` to generate `models/model.joblib` and unlock live importance plots."
        )
        return

    res, err = cached_feature_importance(active_model_key, n_repeats=5)
    if res is None:
        st.error(err or "Could not compute feature importances.")
        return

    st.markdown(
        f"<span class='badge badge-teal'>Method: {res['method']}</span> "
        f"&nbsp; <span class='badge badge-navy'>Model: {MODEL_SPEC_MAP[active_model_key].path.name}</span>",
        unsafe_allow_html=True,
    )
    st.caption(res["note"])

    imp_df = res["table"]
    top_n = st.slider("Number of top features to display", min_value=5, max_value=min(35, len(imp_df)), value=min(15, len(imp_df)))
    sub = imp_df.head(top_n).copy()

    use_col = "share_pct" if "Built-in" in res["method"] else "importance"
    x_label = "Relative Importance (%)" if use_col == "share_pct" else res["unit"]

    fig = go.Figure()
    bar_colors = [
        COLORS["teal"] if f in ("lag_168h", "rolling_mean_24h") else COLORS["orange"] if "hr" in f else COLORS["navy"]
        for f in sub["feature"]
    ]
    err_kw = dict(type="data", array=sub["std"], color=COLORS["slate"], thickness=1.4) if "std" in sub.columns else None
    fig.add_trace(
        go.Bar(
            y=sub["feature"],
            x=sub[use_col],
            orientation="h",
            marker_color=bar_colors,
            error_x=err_kw,
            text=sub[use_col].map(lambda v: f"{v:.1f}%" if use_col == "share_pct" else f"{v:.2f}"),
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Score: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text=x_label, range=[0, max(sub[use_col].max() * 1.22, 1.0)])
    apply_plotly_theme(fig, f"Top {top_n} Contributing Features", height=max(380, top_n * 27 + 90))
    st.plotly_chart(fig, width="stretch")

    st.caption("Color guide: **Teal** = 24h-ahead lag/rolling features · **Orange** = hour-of-day features · **Navy** = weather/trend/calendar features.")

    # Optional component-level built-in importances for VotingRegressor blend
    components = res.get("components") or {}
    if components:
        st.subheader("Blend Component-Level Built-In Importances")
        tabs = st.tabs([f"{k}" for k in components.keys()])
        for tab, (comp_name, cdf) in zip(tabs, components.items()):
            with tab:
                c_top = cdf.head(15)
                fig_c = px.bar(
                    c_top, x="share_pct", y="feature", orientation="h",
                    color_discrete_sequence=[COLORS["navy"]],
                    labels={"share_pct": "Relative Share (%)", "feature": ""},
                )
                fig_c.update_yaxes(autorange="reversed")
                apply_plotly_theme(fig_c, f"Component Importance: {comp_name} (Top 15 transformed features)", height=420)
                st.plotly_chart(fig_c, width="stretch")

    with st.expander("Full Feature Importance Table with Plain-English Explanations"):
        disp = imp_df.copy()
        st.dataframe(disp, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    page, active_model_key = render_sidebar()

    try:
        df = cached_full_dataset()
        reports = cached_reports()
    except Exception as exc:
        st.error(f"Failed to load dataset or reports: {exc}")
        st.stop()

    if page == "Executive Overview":
        page_executive_overview(df, reports, active_model_key)
    elif page == "Exploratory Data Analysis":
        page_eda(df)
    elif page == "Interactive Demand Forecasting":
        page_forecasting(df, cached_lag_dataset(), active_model_key)
    elif page == "Model Performance Comparison":
        page_model_performance(reports, active_model_key)
    elif page == "Residual & Error Analysis":
        page_residual_analysis(reports, active_model_key)
    elif page == "Feature Importance":
        page_feature_importance(active_model_key)


if __name__ == "__main__":
    main()
