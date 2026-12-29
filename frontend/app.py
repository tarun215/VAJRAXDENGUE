"""
VAJRAXDENGUE — Karnataka Dengue District Intelligence Dashboard
================================================================
Dataset-only XGBoost forecasting & risk dashboard.

Run from the repository root:
    python -m streamlit run frontend/app.py
Or double-click run_dashboard.bat at the repository root.
"""

from __future__ import annotations

import html
import importlib
import sys
from pathlib import Path

# Make the repository root importable so `backend` resolves regardless of cwd.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
FRONTEND_DIR = Path(__file__).resolve().parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backend.data_pipeline as _data_pipeline
import ui_helpers as _ui_helpers

# Streamlit Cloud soft-updates re-execute app.py inside the existing Python process.
# Reload local modules explicitly so backend and UI code never mix across commits.
importlib.reload(_data_pipeline)
importlib.reload(_ui_helpers)

from backend.data_pipeline import (
    MONTH_FULL_NAMES,
    MONTH_NAMES,
    RISK_COLORS,
    build_artifacts,
    title_name,
)
from ui_helpers import (
    BORDER,
    MUTED,
    NAVY,
    TEAL,
    delta_badge,
    fmt_int,
    fmt_num,
    kpi_card,
    make_actual_vs_pred_figure,
    make_cases_rain_forecast_fig,
    make_map_figure,
    make_seasonality_fig,
    period_options_for_year,
    resolve_period,
    risk_pill,
)

st.set_page_config(
    page_title="Karnataka Dengue · XGBoost District Intelligence",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Streamlit's Markdown parser turns blank lines inside HTML blocks into new blocks and
# treats any line indented by 4+ spaces as an indented code block (rendering raw "<div ...>" text).
# Collapse every HTML markdown payload into single-spaced non-indented text before rendering.
_ST_MARKDOWN_RAW = st.markdown


def _markdown_clean_html(body, *args, **kwargs):
    if kwargs.get("unsafe_allow_html") and isinstance(body, str) and "<" in body:
        body = " ".join(line.strip() for line in body.splitlines() if line.strip())
    return _ST_MARKDOWN_RAW(body, *args, **kwargs)


st.markdown = _markdown_clean_html

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    .stApp {
        background-color: #f4f7f6;
        color: #0f172a;
    }
    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 3rem;
        max-width: 1560px;
    }

    /* Card containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border: 1px solid #e3ebe8 !important;
        border-radius: 14px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.035);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #eaf1ef;
        padding: 5px;
        border-radius: 12px;
        width: fit-content;
        border: 1px solid #dce7e3;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 8px 18px;
        font-weight: 600;
        font-size: 13.5px;
        color: #475569;
        background: transparent;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        color: #0f766e !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
    }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {
        display: none;
    }

    .eyebrow {
        font-size: 11.5px;
        font-weight: 700;
        letter-spacing: 0.12em;
        color: #0f766e;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .page-title {
        font-size: 30px;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.02em;
        line-height: 1.2;
        margin: 0 0 6px 0;
    }
    .page-subtitle {
        font-size: 13.5px;
        color: #475569;
        max-width: 900px;
        line-height: 1.5;
        margin-bottom: 10px;
    }
    .top-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 999px;
        padding: 5px 11px;
        font-size: 11.5px;
        font-weight: 600;
        color: #334155;
        margin: 3px 4px 0 0;
    }
    .dot {
        width: 8px; height: 8px; border-radius: 50%; display: inline-block;
    }

    .kpi-card {
        background: #ffffff;
        border: 1px solid #e3ebe8;
        border-radius: 14px;
        padding: 13px 13px;
        height: 150px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.035);
        overflow: hidden;
    }
    .delta-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 600;
        white-space: nowrap;
    }
    .card-title {
        font-size: 15.5px;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 2px;
    }
    .card-sub {
        font-size: 12px;
        color: #64748b;
        margin-bottom: 8px;
        line-height: 1.4;
    }

    /* Tables */
    .dash-table-wrap {
        max-height: 580px;
        overflow-y: auto;
        border: 1px solid #e8efec;
        border-radius: 10px;
        margin-top: 8px;
    }
    table.dash-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 12.5px;
        background: #ffffff;
    }
    table.dash-table thead th {
        position: sticky;
        top: 0;
        background: #f8fbfa;
        color: #475569;
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 11px 12px;
        text-align: left;
        border-bottom: 1px solid #e2e8f0;
        z-index: 2;
        white-space: nowrap;
    }
    table.dash-table tbody td {
        padding: 9px 12px;
        border-bottom: 1px solid #f1f5f9;
        color: #0f172a;
        white-space: nowrap;
    }
    table.dash-table tbody tr:hover {
        background: #f8fafc;
    }
    table.dash-table tbody tr.picked-row td {
        background: #f0fdfa !important;
        border-top: 1px solid #99f6e4;
        border-bottom: 1px solid #99f6e4;
    }

    /* Alert cards grid */
    .alert-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(168px, 1fr));
        gap: 10px;
        margin-top: 10px;
    }
    .alert-card {
        background: #ffffff;
        border: 1px solid #e8efec;
        border-radius: 11px;
        padding: 11px 12px;
        border-top: 3px solid #16a34a;
    }
    .banner-info {
        background: #f0fdfa;
        border: 1px solid #99f6e4;
        color: #115e59;
        border-radius: 12px;
        padding: 12px 16px;
        font-size: 13px;
        line-height: 1.5;
        margin-bottom: 12px;
    }
    .mini-label {
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.07em;
        color: #64748b;
        text-transform: uppercase;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading XGBoost models & dataset…")
def load_artifacts_cached(fill_missing_zero: bool, retrain_counter: int) -> dict:
    return build_artifacts(fill_missing_zero=fill_missing_zero, force=False, cache_nonce=retrain_counter)


PNG_MATCHED_PATH = ROOT_DIR / "frontend" / "data" / "Actual_vs_Predicted_Dengue_XGBoost.png"
PNG_ORIGINAL_PATH = ROOT_DIR / "frontend" / "data" / "Actual_vs_Predicted_Dengue_XGBoost_original.png"


def render_actual_vs_pred_png_block(art: dict, key_prefix: str) -> None:
    """Show the Actual vs XGBoost Predicted figure matching the attached test CSV,
    plus the untouched original notebook PNG in an expander."""
    m = art["metrics"]
    st.image(
        str(PNG_MATCHED_PATH),
        caption=(
            f"Karnataka Dengue Cases: Actual vs XGBoost Predicted — plotted from {art.get('test_source_file', 'XGBoost_Test_Predictions.csv')} "
            f"({art['test_start'].strftime('%b %Y')} – {art['test_end'].strftime('%b %Y')}, 18 statewide monthly points). "
            f"Test CSV totals: Actual = {m['actual_total']:,.0f}, XGBoost Predicted = {m['predicted_total']:,.0f}, "
            f"district-month MAE = {m['mae']:.2f}."
        ),
        width="stretch",
    )
    st.download_button(
        "Download this Actual vs Predicted image (matches CSV)",
        data=PNG_MATCHED_PATH.read_bytes(),
        file_name="Actual_vs_Predicted_Dengue_XGBoost.png",
        mime="image/png",
        key=f"{key_prefix}_dl_png_matched",
    )
    with st.expander("View original notebook PNG export (Actual_vs_Predicted_Dengue_XGBoost.png)", expanded=False):
        st.image(
            str(PNG_ORIGINAL_PATH),
            caption="Original attached notebook export (Actual_vs_Predicted_Dengue_XGBoost.png), unmodified.",
            width="stretch",
        )
        st.caption(
            "Why the predicted curve differs slightly: the attached PNG was saved in Colab when XGBoost_Test_Predictions.csv "
            "held an earlier model run's Predicted_Cases (its orange curve matches that run to 0.3 px, and its blue Actual line "
            "matches the attached CSV on all 18 months). To make sure every number matches your attached dataset, the main image "
            "above is rendered with the exact notebook cell-9 plotting code from your attached XGBoost_Test_Predictions.csv "
            "(Actual sum 27,538, Predicted sum 17,224, MAE 32.14)."
        )


# Session defaults
if "fill_zero" not in st.session_state:
    st.session_state["fill_zero"] = True
if "retrain_counter" not in st.session_state:
    st.session_state["retrain_counter"] = 0

# Sidebar: model & data controls
with st.sidebar:
    st.markdown("### VAJRAXDENGUE")
    st.caption("Karnataka Dengue Intelligence · XGBoost only")
    st.divider()
    st.markdown("**Model settings**")
    st.checkbox(
        "Unreported district-months = 0 cases",
        key="fill_zero",
        help=(
            "Controls live XGBoost auxiliary models (in-sample fit, Sep-Dec 2024 bridge, "
            "P10-P90 quantile band, feature importance). Held-out test metrics always come "
            "verbatim from XGBoost_Test_Predictions.csv and 2025 point forecasts from "
            "Karnataka_Dengue_2025_XGBoost_Forecast.csv."
        ),
    )
    if st.button("Re-train XGBoost from dataset", type="primary", use_container_width=True):
        st.session_state["retrain_counter"] += 1
        st.toast("Re-training XGBoost on dataset…", icon="⚡")

    st.divider()
    st.markdown("**Dataset & forecast facts**")
    st.markdown(
        "- **Observed cases:** `ka-dengue-rainfall-merged-sorted-2017-2024.csv` (daily `daily.positive.total` summed per month)\n"
        "- **Actual vs Predicted (test):** `XGBoost_Test_Predictions.csv`\n"
        "- **2025 XGB forecast:** `Karnataka_Dengue_2025_XGBoost_Forecast.csv` + `Karnataka_Dengue_2025_Statewide_Summary.csv`\n"
        "- **Model:** XGBoost `count:poisson`\n"
        "- **External data:** None (100% repository files)"
    )
    st.info(
        "**Note on 2025:** The repository contains observed records only through "
        "**August 2024**. Therefore every 2025 value in this dashboard is an "
        "**XGBoost forecast**, not an observed actual.",
        icon="ℹ️",
    )

art = load_artifacts_cached(st.session_state["fill_zero"], st.session_state["retrain_counter"])

obs = art["obs"]
fc = art["forecast"]
tp = art["timeline_pred"]
districts = art["districts"]
last_obs_date = art["last_observed_date"]
test_start = art["test_start"]
split_date = art["split_date"]
metrics = art["metrics"]
cls = art["cls_metrics"]

# Global district selectors
DS_LABEL_TO_CODE = {title_name(d): d for d in districts}
DS_CODE_TO_LABEL = {d: title_name(d) for d in districts}

# District pick (separate picker outside map + clickable map polygons/dots)
PICK_ALL = "ALL"
PICK_ALL_LABEL = "All districts (statewide)"
PICK_BOX_OPTIONS = [PICK_ALL_LABEL] + sorted(DS_LABEL_TO_CODE.keys(), key=str.lower)
PICK_PILL_LABELS = ["All"] + sorted(DS_LABEL_TO_CODE.keys(), key=str.lower)


def _label_for_pick(pick_val: str) -> str:
    if not pick_val or pick_val == PICK_ALL:
        return PICK_ALL_LABEL
    return DS_CODE_TO_LABEL.get(pick_val, PICK_ALL_LABEL)


def _pill_for_pick(pick_val: str) -> str:
    if not pick_val or pick_val == PICK_ALL:
        return "All"
    lbl = DS_CODE_TO_LABEL.get(pick_val, "")
    return lbl if lbl in PICK_PILL_LABELS else "All"


def _apply_pending_pick_sync():
    """Apply queued widget-value updates BEFORE picker widgets are instantiated."""
    cur = st.session_state.get("ov_picked_district")
    if cur not in districts and cur != PICK_ALL:
        st.session_state["ov_picked_district"] = PICK_ALL
    cur = st.session_state["ov_picked_district"]
    if "ov_district_picker_box" not in st.session_state:
        st.session_state["ov_district_picker_box"] = _label_for_pick(cur)
    if "ov_district_pills" not in st.session_state:
        st.session_state["ov_district_pills"] = _pill_for_pick(cur)
    if "ov_pick_box_sync" in st.session_state:
        st.session_state["ov_district_picker_box"] = st.session_state.pop("ov_pick_box_sync")
    if "ov_pick_pills_sync" in st.session_state:
        st.session_state["ov_district_pills"] = st.session_state.pop("ov_pick_pills_sync")
    if "ov_avp_scope_sync" in st.session_state:
        st.session_state["ov_avp_scope"] = st.session_state.pop("ov_avp_scope_sync")


def _commit_pick(pick_val: str):
    """Set canonical picked district and queue dependent widget syncs."""
    if pick_val != PICK_ALL and pick_val not in districts:
        return
    st.session_state["ov_picked_district"] = pick_val
    st.session_state["ov_pick_box_sync"] = _label_for_pick(pick_val)
    st.session_state["ov_pick_pills_sync"] = _pill_for_pick(pick_val)
    st.session_state["ov_avp_scope_sync"] = _label_for_pick(pick_val)


def _on_pick_box_change():
    val = st.session_state.get("ov_district_picker_box", PICK_ALL_LABEL)
    _commit_pick(PICK_ALL if val == PICK_ALL_LABEL else DS_LABEL_TO_CODE[val])


def _on_pick_pills_change():
    val = st.session_state.get("ov_district_pills") or "All"
    code = DS_LABEL_TO_CODE.get(val, PICK_ALL)
    _commit_pick(code)


def _on_pick_clear():
    _commit_pick(PICK_ALL)


def _extract_clicked_district(point: dict) -> str | None:
    if not isinstance(point, dict):
        return None
    cd = point.get("customdata")
    if isinstance(cd, (list, tuple)) and cd:
        first = cd[0]
        if isinstance(first, str):
            if first.upper() in districts:
                return first.upper()
            if first in DS_LABEL_TO_CODE:
                return DS_LABEL_TO_CODE[first]
    elif isinstance(cd, str):
        if cd.upper() in districts:
            return cd.upper()
        if cd in DS_LABEL_TO_CODE:
            return DS_LABEL_TO_CODE[cd]
    loc = point.get("location")
    if isinstance(loc, str):
        rev_geo = {m["geo_name"]: code for code, m in art["label_meta"].items() if m.get("geo_name")}
        if loc in rev_geo:
            return rev_geo[loc]
    return None

# Shared forecast months (Sep 2024 - Dec 2025)
FC_DATES = sorted(fc["Date"].unique().tolist())
FC_TS_TO_LABEL = {
    pd.Timestamp(d): f"{MONTH_FULL_NAMES[pd.Timestamp(d).month - 1]} {pd.Timestamp(d).year}"
    for d in FC_DATES
}
FC_LABEL_TO_TS = {v: k for k, v in FC_TS_TO_LABEL.items()}


def forecast_month_statewide(ts: pd.Timestamp) -> tuple[int, int, int]:
    sub = fc[fc["Date"] == ts]
    return (
        int(sub["Predicted_Cases"].sum()),
        int(sub["Lower_Bound"].sum()),
        int(sub["Upper_Bound"].sum()),
    )


def same_month_prev_year_comparison(ts: pd.Timestamp) -> tuple[float, str]:
    prev_ts = ts - pd.DateOffset(years=1)
    lbl = f"{MONTH_NAMES[ts.month - 1]} '{str(prev_ts.year)[2:]}"
    if prev_ts in set(obs["Date"].unique()):
        val = float(obs[obs["Date"] == prev_ts]["Dengue_Cases"].sum())
        return val, lbl
    sub = fc[fc["Date"] == prev_ts]
    if not sub.empty:
        return float(sub["Predicted_Cases"].sum()), lbl
    return 0.0, lbl


# ======================= GLOBAL HEADER =======================
st.markdown('<div class="eyebrow">District Intelligence · 2017–2024 Observed · 2025 XGBoost Forecast</div>', unsafe_allow_html=True)
st.markdown('<h1 class="page-title">Dengue risk & forecast across Karnataka</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-subtitle">Explore monthly case burden with rainfall and temperature drivers. '
    'Risk labels combine case levels, rainfall and temperature suitability. Every prediction on this dashboard '
    'is produced by <b>XGBoost</b> trained only on the VAJRAXDENGUE repository dataset.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    f"""
    <div style="margin-bottom:12px;">
      <span class="top-pill"><span class="dot" style="background:#16a34a;"></span>Observed: Jan 2017 – Aug 2024</span>
      <span class="top-pill"><span class="dot" style="background:#0f766e;"></span>XGBoost Forecast: Sep 2024 – Dec 2025</span>
      <span class="top-pill"><span class="dot" style="background:#64748b;"></span>{len(districts)} districts · {art['source_file']}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_overview, tab_2025, tab_model = st.tabs(
    [
        "District Intelligence",
        "2025 XGBoost vs Actual / Predicted",
        "XGBoost Model & Validation",
    ]
)


# ==============================================================================
# TAB 1: DISTRICT INTELLIGENCE (matches the reference single-page dashboard)
# ==============================================================================
with tab_overview:
    _apply_pending_pick_sync()
    # Filters card
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.0, 1.6, 1.0, 1.5])
        with f1:
            sel_year = st.selectbox(
                "YEAR",
                options=list(range(2017, 2026)),
                index=6,  # 2023 default like reference
                format_func=lambda y: "2025 (XGBoost)" if y == 2025 else str(y),
                key="ov_year",
            )
        popts = period_options_for_year(obs, sel_year)
        with f2:
            sel_pidx = st.selectbox(
                "PERIOD",
                options=list(range(len(popts))),
                format_func=lambda i: popts[i][0],
                key=f"ov_period_{sel_year}",
            )
        with f3:
            map_layer = st.selectbox("MAP LAYER", ["Risk", "Cases", "Rainfall"], key="ov_map_layer")
        with f4:
            p_months, p_label = popts[sel_pidx][1], popts[sel_pidx][2]
            res = resolve_period(art, sel_year, p_months, label=p_label)
            if res["is_pure_forecast"]:
                mode_html = '<span class="dot" style="background:#0f766e;"></span> XGBoost Forecast'
                mode_bg = "#f0fdfa"
            elif res["has_forecast"]:
                mode_html = '<span class="dot" style="background:#d97706;"></span> Actual + XGBoost'
                mode_bg = "#fffbeb"
            else:
                mode_html = '<span class="dot" style="background:#16a34a;"></span> Observed Actuals'
                mode_bg = "#f0fdf4"
            st.markdown(
                f'<div style="font-size:11px;font-weight:700;color:#64748b;letter-spacing:0.05em;margin-bottom:4px;">DATA BASIS</div>'
                f'<div style="background:{mode_bg};border:1px solid #e2e8f0;border-radius:9px;padding:9px 12px;'
                f'font-size:13px;font-weight:600;color:#0f172a;">{mode_html}</div>',
                unsafe_allow_html=True,
            )

    # Comparison period (same months in previous year)
    prev_year = sel_year - 1
    prev_label_str = str(prev_year) if len(p_months) > 1 else f"{MONTH_NAMES[p_months[0]-1]} '{str(prev_year)[2:]}"
    prev_res = resolve_period(art, prev_year, p_months)

    # Forecast month shared by KPI card 5 and Forecast panel (default Sep 2024)
    fc_sel_label = st.session_state.get("ov_fc_month", FC_TS_TO_LABEL[pd.Timestamp("2024-09-01")])
    if fc_sel_label not in FC_LABEL_TO_TS:
        fc_sel_label = FC_TS_TO_LABEL[pd.Timestamp("2024-09-01")]
    fc_ts_kpi = FC_LABEL_TO_TS[fc_sel_label]
    fc_tot_kpi, fc_lo_kpi, fc_hi_kpi = forecast_month_statewide(fc_ts_kpi)
    fc_prev_val, fc_prev_lbl = same_month_prev_year_comparison(fc_ts_kpi)
    fc_short = f"{MONTH_NAMES[fc_ts_kpi.month - 1]} '{str(fc_ts_kpi.year)[2:]}"

    # KPI cards (5 in a row)
    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    with k1:
        c_sub = "XGBoost (no actuals)" if res["is_pure_forecast"] else (f"Actual+XGB ({res['n_period_months']} mo)" if res["has_forecast"] else f"{res['n_period_months']} mo · {res['n_with_data']} dist.")
        st.markdown(
            kpi_card(
                "Total cases",
                fmt_int(res["total_cases"]),
                "",
                delta_badge(res["total_cases"], prev_res["total_cases"], prev_label_str, invert=True),
                c_sub,
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            kpi_card(
                "High-risk districts",
                str(res["high_count"]),
                f"/ {res['n_with_data']}",
                delta_badge(res["high_count"], prev_res["high_count"], prev_label_str, mode="int", invert=True),
                f"of {res['n_with_data']} districts (≥60)",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            kpi_card(
                "Avg. rainfall",
                fmt_num(res["avg_rain"], 0),
                "mm",
                delta_badge(res["avg_rain"], prev_res["avg_rain"], prev_label_str, neutral=True),
                "Mean district monthly rain",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            kpi_card(
                "Avg. max temp",
                fmt_num(res["avg_tmax"], 1),
                "°C",
                delta_badge(res["avg_tmax"], prev_res["avg_tmax"], prev_label_str, mode="abs", neutral=True),
                "State-wide gridded avg",
            ),
            unsafe_allow_html=True,
        )
    with k5:
        st.markdown(
            kpi_card(
                f"Forecast · {fc_short}",
                fmt_int(fc_tot_kpi),
                "",
                delta_badge(fc_tot_kpi, fc_prev_val, fc_prev_lbl, invert=True),
                f"XGB cases ({fc_lo_kpi:,}–{fc_hi_kpi:,})",
            ),
            unsafe_allow_html=True,
        )

    # Main grid: Map + charts on left, Risk summary + Forecast card on right
    col_left, col_right = st.columns([1.78, 1.0], gap="medium")

    with col_left:
        picked_code = st.session_state.get("ov_picked_district")
        if picked_code == PICK_ALL or picked_code not in districts:
            picked_code = None

        with st.container(border=True):
            sub_map = (
                "Coloured polygons = risk band · dot colours = risk band · click any polygon or dot to pick that district"
                if map_layer == "Risk"
                else f"Polygons shaded by {map_layer.lower()} · dot colour = risk band · click any polygon or dot to pick that district"
            )
            if picked_code:
                sub_map += f" · <b>Selected: {html.escape(DS_CODE_TO_LABEL[picked_code])}</b>"
            st.markdown(
                f'<div class="card-title">Karnataka · {map_layer.lower() if map_layer != "Risk" else "risk"} by district</div>'
                f'<div class="card-sub">{html.escape(res["label"])} · {sub_map}</div>',
                unsafe_allow_html=True,
            )
            map_fig = make_map_figure(art, res, map_layer, selected_district=picked_code)
            map_event = st.plotly_chart(
                map_fig,
                width="stretch",
                config={"displayModeBar": False, "scrollZoom": False},
                on_select="rerun",
                selection_mode="points",
                key="ov_map",
            )
            clicked_pts = []
            try:
                clicked_pts = list(map_event.selection.points or [])
            except Exception:
                clicked_pts = []
            if clicked_pts:
                d_clicked = _extract_clicked_district(clicked_pts[-1])
                if d_clicked and d_clicked != picked_code:
                    _commit_pick(d_clicked)
                    st.rerun()

            st.caption(
                "Click any district on the map (or use the separate District pick panel beside it) to focus on that district. "
                "Outlines are 2011 Census district boundaries; Vijayanagar (in data from Jan 2023) is the teal dot west of Ballari. "
                "Risk score (0–100) = 45% case burden + 40% rainfall suitability + 15% temperature suitability. "
                "Bands: High ≥ 60, Medium 35–59, Low < 35."
            )

        if picked_code is not None:
            with st.container(border=True):
                hd1, hd2 = st.columns([3.2, 1.0])
                with hd1:
                    st.markdown(
                        f'<div class="card-title">Picked district · {html.escape(DS_CODE_TO_LABEL[picked_code])}</div>'
                        f'<div class="card-sub">Monthly profile for {html.escape(res["label"])} · bars = actual or XGB period cases · dashed line = XGBoost predicted</div>',
                        unsafe_allow_html=True,
                    )
                with hd2:
                    st.button(
                        "Show all districts",
                        key="ov_clear_pick_below_map",
                        on_click=_on_pick_clear,
                        use_container_width=True,
                    )
                u_d = res["unified"][res["unified"]["District"] == picked_code].sort_values("Date")
                tp_by_date = tp[tp["District"] == picked_code].groupby("Date")["Predicted_Cases"].sum()
                fc_by_date = fc[fc["District"] == picked_code].groupby("Date")["Predicted_Cases"].sum()
                x_dates, bar_y, bar_col, line_y = [], [], [], []
                for ts, grp in u_d.groupby("Date"):
                    x_dates.append(ts)
                    bar_y.append(float(grp["Cases_Val"].sum()))
                    is_f = bool(grp["Is_Forecast"].iloc[0])
                    bar_col.append("#14b8a6" if is_f else "#64748b")
                    if ts > last_obs_date and ts in fc_by_date.index:
                        line_y.append(float(fc_by_date.loc[ts]))
                    elif ts in tp_by_date.index:
                        line_y.append(float(tp_by_date.loc[ts]))
                    else:
                        line_y.append(None)
                fig_pick = go.Figure()
                fig_pick.add_trace(
                    go.Bar(
                        x=x_dates, y=bar_y, name="Cases (bar)",
                        marker=dict(color=bar_col), opacity=0.85,
                        hovertemplate="%{x|%b %Y}: %{y:,.0f} cases<extra></extra>",
                    )
                )
                fig_pick.add_trace(
                    go.Scatter(
                        x=x_dates, y=line_y, mode="lines+markers",
                        name="XGBoost predicted (same months)",
                        line=dict(color="#0f172a", width=2, dash="dash"),
                        marker=dict(size=6),
                        hovertemplate="XGB predicted: %{y:,.1f}<extra></extra>",
                    )
                )
                fig_pick.update_layout(
                    height=255,
                    margin=dict(l=10, r=10, t=40, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=10.5)),
                    xaxis=dict(gridcolor="#eef2f1", tickformat="%b %Y"),
                    yaxis=dict(gridcolor="#eef2f1", zeroline=False, title="Cases"),
                    font=dict(family="Inter, Segoe UI, sans-serif", size=11),
                )
                st.plotly_chart(fig_pick, width="stretch", config={"displayModeBar": False}, key="ov_pick_monthly_fig")

        with st.container(border=True):
            hcol1, hcol2 = st.columns([2.4, 1.0])
            with hcol1:
                st.markdown('<div class="card-title">Cases, rainfall & forecast</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="card-sub">Statewide cases and mean district rainfall · shaded zone is the XGBoost forecast horizon</div>',
                    unsafe_allow_html=True,
                )
            with hcol2:
                ts_choice = st.pills(
                    "Window",
                    options=["2022–25", "2023–25", "2024–25", "All"],
                    default="2022–25",
                    label_visibility="collapsed",
                    key="ov_ts_window",
                )
            ts_start_year = {"2022–25": 2022, "2023–25": 2023, "2024–25": 2024, "All": 2017}.get(ts_choice or "2022–25", 2022)
            st.plotly_chart(
                make_cases_rain_forecast_fig(art, start_year=ts_start_year),
                width="stretch",
                config={"displaylogo": False},
                key="ov_cases_rain",
            )

    with col_right:
        # Separate District pick card (independent of clicking the map, but synced with it)
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">District pick</div>'
                '<div class="card-sub">Separate from the map — choose from the dropdown, click any district chip below, or click a district on the map</div>',
                unsafe_allow_html=True,
            )
            st.selectbox(
                "Pick a district",
                options=PICK_BOX_OPTIONS,
                key="ov_district_picker_box",
                on_change=_on_pick_box_change,
            )
            st.pills(
                "Click a district to pick it",
                options=PICK_PILL_LABELS,
                selection_mode="single",
                key="ov_district_pills",
                on_change=_on_pick_pills_change,
                wrap=True,
                label_visibility="visible",
            )

            if picked_code is not None:
                g_d = res["district_df"]
                if picked_code in g_d.index:
                    pr = g_d.loc[picked_code]
                    cases_lbl = "XGB predicted" if res["is_pure_forecast"] else ("Cases (incl. XGB)" if res["has_forecast"] else "Observed cases")
                    st.markdown(
                        f"""
                        <div style="margin-top:10px;padding:11px 12px;border-radius:11px;background:#f8fbfa;border:1px solid #e3ebe8;">
                          <div style="display:flex;justify-content:space-between;align-items:center;">
                            <b style="font-size:13.5px;color:#0f172a;">{html.escape(DS_CODE_TO_LABEL[picked_code])}</b>
                            {risk_pill(pr['Risk'], score=int(pr['Risk_Score']), short=True)}
                          </div>
                          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:9px;">
                            <div style="background:#ffffff;border-radius:8px;padding:7px 9px;border:1px solid #eef2f1;">
                              <div style="font-size:10px;color:#64748b;font-weight:600;">{html.escape(cases_lbl)}</div>
                              <div style="font-size:18px;font-weight:800;color:#0f172a;">{fmt_int(pr['Cases'])}</div>
                            </div>
                            <div style="background:#ffffff;border-radius:8px;padding:7px 9px;border:1px solid #eef2f1;">
                              <div style="font-size:10px;color:#64748b;font-weight:600;">XGB pred (same months)</div>
                              <div style="font-size:18px;font-weight:800;color:#0f766e;">{fmt_int(pr['XGB_Pred'])}</div>
                            </div>
                            <div style="background:#ffffff;border-radius:8px;padding:7px 9px;border:1px solid #eef2f1;">
                              <div style="font-size:10px;color:#64748b;font-weight:600;">Rainfall (total)</div>
                              <div style="font-size:16px;font-weight:700;color:#0f172a;">{pr['Rainfall']:,.0f} mm</div>
                            </div>
                            <div style="background:#ffffff;border-radius:8px;padding:7px 9px;border:1px solid #eef2f1;">
                              <div style="font-size:10px;color:#64748b;font-weight:600;">Max temp (avg)</div>
                              <div style="font-size:16px;font-weight:700;color:#0f172a;">{pr['TMax']:.1f} °C</div>
                            </div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.info(f"{DS_CODE_TO_LABEL[picked_code]} has no records in {res['label']}.")
                st.button(
                    "Reset to All districts",
                    key="ov_pick_clear_btn",
                    on_click=_on_pick_clear,
                    use_container_width=True,
                )
            else:
                st.caption(f"Showing all {len(districts)} districts. Pick any district above or on the map to see its details.")

        # Risk summary card
        with st.container(border=True):
            n_r = max(res["n_with_data"], 1)
            hp = round(100 * res["high_count"] / n_r)
            mp = round(100 * res["med_count"] / n_r)
            lp = max(0, 100 - hp - mp)
            st.markdown(
                f"""
                <div class="card-title">Risk summary</div>
                <div class="card-sub">{html.escape(res["label"])}</div>
                <div style="display:flex;height:10px;border-radius:999px;overflow:hidden;background:#f1f5f9;margin:10px 0 16px 0;">
                  <div style="width:{(100*res['high_count']/n_r):.2f}%;background:#ef4444;"></div>
                  <div style="width:{(100*res['med_count']/n_r):.2f}%;background:#f59e0b;"></div>
                  <div style="width:{(100*res['low_count']/n_r):.2f}%;background:#22c55e;"></div>
                </div>
                <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;">
                  <div style="background:#fef2f2;border-radius:10px;padding:10px;">
                    <div class="mini-label" style="color:#b91c1c;">High risk</div>
                    <div style="font-size:25px;font-weight:800;color:#0f172a;margin:3px 0;">{res['high_count']}</div>
                    <div style="font-size:11px;color:#b91c1c;font-weight:600;">{hp}%</div>
                  </div>
                  <div style="background:#fffbeb;border-radius:10px;padding:10px;">
                    <div class="mini-label" style="color:#b45309;">Med risk</div>
                    <div style="font-size:25px;font-weight:800;color:#0f172a;margin:3px 0;">{res['med_count']}</div>
                    <div style="font-size:11px;color:#b45309;font-weight:600;">{mp}%</div>
                  </div>
                  <div style="background:#f0fdf4;border-radius:10px;padding:10px;">
                    <div class="mini-label" style="color:#15803d;">Low risk</div>
                    <div style="font-size:25px;font-weight:800;color:#0f172a;margin:3px 0;">{res['low_count']}</div>
                    <div style="font-size:11px;color:#15803d;font-weight:600;">{lp}%</div>
                  </div>
                </div>
                <div style="font-size:11.5px;color:#64748b;margin-top:11px;">
                  <b>{res['n_with_data']}</b> of 31 districts with records in selected period
                </div>
                """,
                unsafe_allow_html=True,
            )

        # XGBoost Forecast card
        with st.container(border=True):
            st.markdown('<div class="mini-label">Forecast · XGBoost</div>', unsafe_allow_html=True)
            if "ov_fc_month" not in st.session_state or st.session_state["ov_fc_month"] not in FC_TS_TO_LABEL.values():
                st.session_state["ov_fc_month"] = FC_TS_TO_LABEL[pd.Timestamp("2024-09-01")]
            sel_fc_label = st.selectbox(
                "Forecast month",
                options=list(FC_TS_TO_LABEL.values()),
                key="ov_fc_month",
                label_visibility="visible",
            )
            fc_ts = FC_LABEL_TO_TS[sel_fc_label]
            tot_p, lo_p, hi_p = forecast_month_statewide(fc_ts)
            prev_val, prev_lbl = same_month_prev_year_comparison(fc_ts)
            f_sub_m = fc[fc["Date"] == fc_ts].copy().sort_values("Predicted_Cases", ascending=False)

            st.markdown(
                f"""
                <div style="margin-top:2px;">
                  <div style="font-size:13px;font-weight:700;color:{TEAL};">{MONTH_NAMES[fc_ts.month-1].upper()} {fc_ts.year} · XGBoost prediction</div>
                  <div style="font-size:32px;font-weight:800;color:#0f172a;line-height:1.2;margin-top:3px;">
                    {tot_p:,} <span style="font-size:13px;font-weight:500;color:#64748b;">cases</span>
                  </div>
                  <div style="font-size:12px;color:#475569;margin-top:2px;">Range {lo_p:,} – {hi_p:,} cases</div>
                  <div style="margin-top:7px;">{delta_badge(tot_p, prev_val, prev_lbl, invert=True)}</div>
                  <div style="font-size:11px;font-weight:700;color:#64748b;letter-spacing:0.05em;margin-top:12px;text-transform:uppercase;">
                    Highest predicted districts
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            max_d_p = max(float(f_sub_m["Predicted_Cases"].max()), 1.0)
            bars_html = '<div style="margin-top:6px;">'
            for _, r in f_sub_m.head(5).iterrows():
                pct_w = max(4.0, 100.0 * r["Predicted_Cases"] / max_d_p)
                bars_html += f"""
                <div style="margin-bottom:9px;">
                  <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;margin-bottom:3px;">
                    <span style="font-weight:600;color:#1e293b;">{html.escape(title_name(r['District']))}</span>
                    <span style="display:flex;align-items:center;gap:7px;">
                      <b style="font-size:12px;">{int(r['Predicted_Cases']):,}</b>
                      {risk_pill(r['Risk'], short=True)}
                    </span>
                  </div>
                  <div style="height:5px;background:#f1f5f9;border-radius:99px;overflow:hidden;">
                    <div style="height:100%;width:{pct_w:.1f}%;background:{RISK_COLORS[r['Risk']]};border-radius:99px;"></div>
                  </div>
                </div>
                """
            bars_html += "</div>"
            st.markdown(bars_html, unsafe_allow_html=True)
            st.caption(
                "XGBoost (count:poisson, 700 trees, max depth 5) recursive forecast from Aug 2024 data using lagged cases, "
                "climatological weather lags and seasonality. Range is indicative P10–P90 from XGBoost quantile models, not a confidence interval."
            )

        # 2025 quick look card
        f25_all = fc[fc["Year"] == 2025]
        f25_total = int(f25_all["Predicted_Cases"].sum())
        f25_by_m = f25_all.groupby("Month")["Predicted_Cases"].sum()
        peak_m = int(f25_by_m.idxmax())
        peak_val = int(f25_by_m.loc[peak_m])
        f25_by_d = f25_all.groupby("District")["Predicted_Cases"].sum().sort_values(ascending=False)
        top_d25 = f25_by_d.index[0]
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="mini-label" style="color:{TEAL};">2025 at a glance · XGBoost</div>
                <div style="display:flex;justify-content:space-between;align-items:baseline;margin-top:6px;">
                  <div style="font-size:24px;font-weight:800;color:#0f172a;">{f25_total:,}</div>
                  <div style="font-size:12px;color:#64748b;">predicted cases in 2025</div>
                </div>
                <div style="font-size:12px;color:#334155;margin-top:8px;line-height:1.55;">
                  Peak month: <b>{MONTH_FULL_NAMES[peak_m-1]} 2025</b> ({peak_val:,})<br>
                  Highest district: <b>{html.escape(title_name(top_d25))}</b> ({int(f25_by_d.iloc[0]):,})<br>
                  See <b>“2025 XGBoost vs Actual / Predicted”</b> tab for year-by-year comparisons.
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Seasonality + district burden comparison
    row2_l, row2_r = st.columns([1.08, 1.0], gap="medium")
    with row2_l:
        with st.container(border=True):
            c1, c2 = st.columns([2.3, 1.0])
            with c1:
                st.markdown('<div class="card-title">Seasonality</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="card-sub">Monthly cases vs mean maximum temperature</div>',
                    unsafe_allow_html=True,
                )
            with c2:
                ov25 = st.checkbox("Overlay 2025 XGB", value=True, key="ov_seas_25")
            st.plotly_chart(
                make_seasonality_fig(art, res, overlay_2025=ov25),
                width="stretch",
                config={"displayModeBar": False},
                key="ov_seasonality",
            )

    with row2_r:
        with st.container(border=True):
            st.markdown('<div class="card-title">2025 XGBoost vs selected period · districts</div>', unsafe_allow_html=True)
            if sel_year == 2025:
                st.markdown(
                    '<div class="card-sub">2025 XGBoost predicted (full year) vs 2024 actual (Jan–Aug observed)</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="card-sub">2025 XGBoost predicted (same {res["n_period_months"]} month(s)) vs selected period</div>',
                    unsafe_allow_html=True,
                )
            topn_opt = st.pills("Districts", ["Top 10", "Top 15", "All 31"], default="Top 10", key="ov_burden_topn", label_visibility="collapsed")

            if sel_year == 2025:
                cmp_a = f25_by_d.copy()  # 2025 Jan-Dec
                cmp_b = obs[obs["Year"] == 2024].groupby("District")["Dengue_Cases"].sum()
                name_a, name_b = "2025 XGBoost (Jan–Dec)", "2024 actual (Jan–Aug)"
            else:
                cmp_a = fc[fc["Month"].isin(res["months"])].groupby("District")["Predicted_Cases"].sum()
                cmp_b = res["district_df"]["Cases"]
                name_a, name_b = f"2025 XGB ({res['n_period_months']} mo)", f"{res['label']}"

            union_d = sorted(set(cmp_a.index) | set(cmp_b.index))
            comp_df = pd.DataFrame(
                {"A": [float(cmp_a.get(d, 0)) for d in union_d], "B": [float(cmp_b.get(d, 0)) for d in union_d]},
                index=union_d,
            )
            n_top = {"Top 10": 10, "Top 15": 15, "All 31": 31}.get(topn_opt or "Top 10", 10)
            comp_df["Total_AB"] = comp_df["A"] + comp_df["B"]
            comp_df = comp_df.sort_values("Total_AB", ascending=True).tail(n_top)

            fig_burden = go.Figure()
            fig_burden.add_trace(
                go.Bar(
                    y=[title_name(d) for d in comp_df.index],
                    x=comp_df["B"],
                    orientation="h",
                    name=name_b,
                    marker=dict(color="#94a3b8"),
                    hovertemplate="%{y}<br>" + name_b + ": %{x:,.0f}<extra></extra>",
                )
            )
            fig_burden.add_trace(
                go.Bar(
                    y=[title_name(d) for d in comp_df.index],
                    x=comp_df["A"],
                    orientation="h",
                    name=name_a,
                    marker=dict(color=TEAL),
                    hovertemplate="%{y}<br>" + name_a + ": %{x:,.0f}<extra></extra>",
                )
            )
            fig_burden.update_layout(
                barmode="group",
                height=410 if n_top <= 10 else 520,
                margin=dict(l=10, r=10, t=45, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=11)),
                xaxis=dict(title="Cases", gridcolor="#e8efed", tickformat="~s", zeroline=False),
                yaxis=dict(tickfont=dict(size=11, color=NAVY)),
                font=dict(family="Inter, Segoe UI, sans-serif"),
            )
            st.plotly_chart(fig_burden, width="stretch", config={"displayModeBar": False}, key="ov_burden_bar")
            st.caption(
                f"2025 XGB bars from `{art.get('forecast_2025_source_file', 'Karnataka_Dengue_2025_XGBoost_Forecast.csv')}` · "
                f"grey bars from observed monthly sums of `daily.positive.total` in `{art['source_file']}`."
            )

    # Actual vs XGBoost Predicted section on main page
    with st.container(border=True):
        st.markdown('<div class="card-title">Actual vs XGBoost Predicted</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-sub">Held-out out-of-sample XGBoost predictions on Mar 2023 – Aug 2024 (from XGBoost_Test_Predictions.csv), plus XGBoost forecast into 2025</div>',
            unsafe_allow_html=True,
        )
        render_actual_vs_pred_png_block(art, "ov_avp_png")
        ac1, ac2 = st.columns([1.3, 1.7])
        with ac1:
            scope_lbl = st.selectbox(
                "Geography",
                options=["Statewide (all 31 districts)"] + [title_name(d) for d in districts],
                key="ov_avp_scope",
            )
        with ac2:
            win_lbl = st.selectbox(
                "Window",
                options=[
                    "Test (Mar 2023 – Aug 2024) + 2025 forecast",
                    "Held-out test only (Mar 2023 – Aug 2024)",
                    "Full model timeline (train fit + test + forecast)",
                ],
                key="ov_avp_window",
            )
        ds_code = None if scope_lbl.startswith("Statewide") else DS_LABEL_TO_CODE[scope_lbl]
        mode_map = {
            "Test (Mar 2023 – Aug 2024) + 2025 forecast": "forecast",
            "Held-out test only (Mar 2023 – Aug 2024)": "test",
            "Full model timeline (train fit + test + forecast)": "full",
        }
        st.plotly_chart(
            make_actual_vs_pred_figure(art, district=ds_code, mode=mode_map[win_lbl]),
            width="stretch",
            config={"displaylogo": False},
            key="ov_avp_chart",
        )

        # Test metrics for the selected geography on held-out test window
        tr = art["test_results"]
        tr_s = tr if ds_code is None else tr[tr["District"] == ds_code]
        if not tr_s.empty:
            if ds_code is None:
                st_grp = tr_s.groupby("Date")[["Actual_Cases", "Predicted_Cases"]].sum()
                a_vals, p_vals = st_grp["Actual_Cases"].to_numpy(), st_grp["Predicted_Cases"].to_numpy()
            else:
                a_vals, p_vals = tr_s["Actual_Cases"].to_numpy(), tr_s["Predicted_Raw"].to_numpy()
            m_mae = float(np.mean(np.abs(a_vals - p_vals)))
            m_rmse = float(np.sqrt(np.mean((a_vals - p_vals) ** 2)))
            ss_res = float(np.sum((a_vals - p_vals) ** 2))
            ss_tot = float(np.sum((a_vals - a_vals.mean()) ** 2))
            m_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Held-out MAE", f"{m_mae:,.1f}", help="Mean absolute error on monthly totals (Mar 2023 – Aug 2024)")
            m2.metric("Held-out RMSE", f"{m_rmse:,.1f}")
            m3.metric("Held-out R²", f"{m_r2:.3f}")
            m4.metric("Actual test total", f"{a_vals.sum():,.0f}", delta=f"Pred: {p_vals.sum():,.0f}", delta_color="off")
        st.caption(
            f"Held-out test (Mar 2023 – Aug 2024): `{art.get('test_source_file', 'XGBoost_Test_Predictions.csv')}` "
            f"({len(tr_s):,} district-months, Actual and XGBoost Predicted verbatim from CSV) · "
            f"2025 predicted: `{art.get('forecast_2025_source_file', 'Karnataka_Dengue_2025_XGBoost_Forecast.csv')}` · "
            "Sep–Dec 2024 bridge: live XGBoost."
        )

    # Dengue risk alerts by district (forecast cards grid)
    with st.container(border=True):
        st.markdown('<div class="card-title">Dengue risk alerts by district (numbers = XGBoost forecast cases)</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-sub">Forecast made from Aug 2024 data using XGBoost · select a forecast month (Sep 2024 – Dec 2025)</div>',
            unsafe_allow_html=True,
        )

        alert_opts = list(FC_TS_TO_LABEL.keys())
        default_alert = pd.Timestamp("2024-09-01")
        sel_alert_ts = st.pills(
            "Forecast month",
            options=alert_opts,
            default=default_alert,
            format_func=lambda d: f"{MONTH_NAMES[pd.Timestamp(d).month - 1]} '{str(pd.Timestamp(d).year)[2:]}",
            key="ov_alert_month",
            wrap=True,
            label_visibility="collapsed",
        )
        alert_ts = pd.Timestamp(sel_alert_ts if sel_alert_ts is not None else default_alert)

        sub_al = fc[fc["Date"] == alert_ts].copy()
        srt_col, leg_col = st.columns([1.2, 2.8])
        with srt_col:
            alert_sort = st.selectbox(
                "Sort alerts by",
                ["Predicted cases", "Risk score", "District A–Z"],
                key="ov_alert_sort",
                label_visibility="collapsed",
            )
        with leg_col:
            st.markdown(
                '<div style="display:flex;gap:16px;justify-content:flex-end;align-items:center;height:100%;font-size:12px;color:#475569;padding-top:4px;">'
                '<span><span class="dot" style="background:#dc2626;"></span> High risk</span>'
                '<span><span class="dot" style="background:#d97706;"></span> Amber / Med</span>'
                '<span><span class="dot" style="background:#16a34a;"></span> Low risk</span>'
                '<span style="color:#94a3b8;">Grey = no forecast (none)</span>'
                '</div>',
                unsafe_allow_html=True,
            )

        if alert_sort == "District A–Z":
            sub_al = sub_al.sort_values("District")
        elif alert_sort == "Risk score":
            sub_al = sub_al.sort_values(["Risk_Score", "Predicted_Cases"], ascending=False)
        else:
            sub_al = sub_al.sort_values("Predicted_Cases", ascending=False)

        border_top_map = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#22c55e"}
        bg_map = {"High": "#fffafa", "Medium": "#fffdf5", "Low": "#fbfefc"}
        grid_html = '<div class="alert-grid">'
        for _, r in sub_al.iterrows():
            rk = r["Risk"]
            grid_html += f"""
            <div class="alert-card" style="border-top-color:{border_top_map[rk]};background:{bg_map[rk]};">
              <div style="font-size:12px;font-weight:600;color:#334155;min-height:18px;">{html.escape(title_name(r['District']))}</div>
              <div style="display:flex;align-items:baseline;gap:5px;margin-top:5px;">
                <span style="font-size:23px;font-weight:800;color:#0f172a;">{int(r['Predicted_Cases']):,}</span>
                <span style="font-size:10.5px;color:#64748b;">cases</span>
              </div>
              <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;">
                {risk_pill(rk, short=True)}
                <span style="font-size:10.5px;color:#64748b;">score {int(r['Risk_Score'])}</span>
              </div>
            </div>
            """
        grid_html += "</div>"
        st.markdown(grid_html, unsafe_allow_html=True)

    # District detail table
    with st.container(border=True):
        st.markdown('<div class="card-title">District detail</div>', unsafe_allow_html=True)
        sub_note = (
            f"{html.escape(res['label'])} · cases and rainfall are period totals; max temp is the period average"
            if not res["is_pure_forecast"]
            else f"{html.escape(res['label'])} · cases are XGBoost predicted totals; rainfall and max temp are historical monthly climatology from the dataset"
        )
        st.markdown(f'<div class="card-sub">{sub_note}</div>', unsafe_allow_html=True)

        t1, t2, t3 = st.columns([1.6, 1.2, 1.0])
        with t1:
            q = st.text_input("Search district", placeholder="Search district...", key="ov_dtable_search", label_visibility="visible")
        with t2:
            sort_by = st.selectbox(
                "Sort table by",
                ["Cases", "XGBoost predicted", "Risk score", "Rainfall", "District name"],
                key="ov_dtable_sort",
            )
        with t3:
            pass

        g = res["district_df"].copy()
        if not g.empty:
            g.index.name = "District"
            g_out = g.reset_index()
            g_out["District_Name"] = g_out["District"].map(title_name)
        else:
            g_out = pd.DataFrame(columns=["District", "District_Name", "Cases", "XGB_Pred", "Rainfall", "TMax", "Risk_Score", "Risk"])

        n_with_data = len(g_out)
        if q.strip():
            g_out = g_out[g_out["District_Name"].str.lower().str.contains(q.strip().lower(), regex=False)]

        sort_map = {
            "Cases": ("Cases", False),
            "XGBoost predicted": ("XGB_Pred", False),
            "Risk score": ("Risk_Score", False),
            "Rainfall": ("Rainfall", False),
            "District name": ("District_Name", True),
        }
        s_col, s_asc = sort_map[sort_by]
        g_out = g_out.sort_values(s_col, ascending=s_asc)

        # CSV download for displayed table
        csv_df = g_out[["District_Name", "Cases", "XGB_Pred", "Rainfall", "TMax", "Risk_Score", "Risk"]].rename(
            columns={
                "District_Name": "District",
                "Cases": "Predicted_Cases_XGB" if res["is_pure_forecast"] else "Observed_Cases",
                "XGB_Pred": "XGBoost_Predicted_Same_Period",
                "Rainfall": "Rainfall_mm_Total",
                "TMax": "Max_Temp_C_Avg",
            }
        )
        with t3:
            st.download_button(
                "Download CSV",
                data=csv_df.to_csv(index=False).encode("utf-8"),
                file_name=f"karnataka_district_detail_{sel_year}.csv",
                mime="text/csv",
                key="ov_dtable_dl",
            )

        cases_col_label = "PREDICTED (XGB)" if res["is_pure_forecast"] else ("CASES (ACTUAL + XGB)" if res["has_forecast"] else "CASES (PERIOD)")
        st.markdown(
            f'<div style="font-size:12px;color:#64748b;margin:4px 0 2px 0;"><b>{len(g_out)}</b> of <b>{n_with_data}</b> districts with data '
            + ("(out of 31 state districts)" if n_with_data < 31 else "(of 31 districts)") + "</div>",
            unsafe_allow_html=True,
        )

        rows_html = ""
        for _, r in g_out.iterrows():
            pred_txt = fmt_int(r["XGB_Pred"])
            is_picked_row = picked_code is not None and r["District"] == picked_code
            tr_attr = ' class="picked-row"' if is_picked_row else ""
            badge = ' <span style="font-size:10px;color:#0f766e;font-weight:700;">(picked)</span>' if is_picked_row else ""
            rows_html += f"""
            <tr{tr_attr}>
              <td style="font-weight:600;">{html.escape(r['District_Name'])}{badge}</td>
              <td style="font-weight:700;">{fmt_int(r['Cases'])}</td>
              <td style="color:#0f766e;font-weight:600;">{pred_txt}</td>
              <td>{r['Rainfall']:,.0f}</td>
              <td>{r['TMax']:.1f}</td>
              <td>
                <div style="display:flex;align-items:center;gap:8px;">
                  <span style="width:26px;font-weight:700;">{int(r['Risk_Score'])}</span>
                  <div style="width:60px;height:6px;background:#f1f5f9;border-radius:99px;overflow:hidden;">
                    <div style="width:{int(r['Risk_Score'])}%;height:100%;background:{RISK_COLORS[r['Risk']]};"></div>
                  </div>
                </div>
              </td>
              <td>{risk_pill(r['Risk'])}</td>
            </tr>
            """
        if not rows_html:
            rows_html = '<tr><td colspan="7" style="text-align:center;color:#64748b;padding:24px;">No districts match your search or selected period.</td></tr>'

        table_html = f"""
        <div class="dash-table-wrap">
          <table class="dash-table">
            <thead>
              <tr>
                <th>District</th>
                <th>{cases_col_label}</th>
                <th>XGBoost (same months)</th>
                <th>Rainfall (mm, total)</th>
                <th>Max temp (°C avg)</th>
                <th>Risk score</th>
                <th>Risk</th>
              </tr>
            </thead>
            <tbody>{rows_html}</tbody>
          </table>
        </div>
        """
        st.markdown(table_html, unsafe_allow_html=True)
        st.caption(
            f"Observed cases are monthly sums of `daily.positive.total` from `{art['source_file']}`. "
            "“XGBoost (same months)” shows XGBoost predictions for the exact same months (test CSV predictions on Mar 2023 – Aug 2024, "
            "train fit on earlier months, forecast CSV on 2025 months). Districts without original monthly records are omitted from "
            "observed period totals (shown in count above). Max temperature is the monthly weather-table average."
        )


# ==============================================================================
# TAB 2: 2025 XGBOOST VS ACTUAL / PREDICTED
# ==============================================================================
with tab_2025:
    st.markdown(
        '<div class="banner-info">'
        '<b>Dataset boundary — 2025 is a pure XGBoost forecast:</b> Observed records in '
        f'<code>{html.escape(art["source_file"])}</code> end on <b>{last_obs_date.strftime("%B %Y")}</b>. '
        'The repository contains <b>no observed 2025 actual cases</b>. All 2025 point forecasts below come directly from '
        f'<code>{html.escape(art.get("forecast_2025_source_file", "Karnataka_Dengue_2025_XGBoost_Forecast.csv"))}</code> '
        '(cross-checked with <code>Karnataka_Dengue_2025_Statewide_Summary.csv</code>) and are compared against observed historical actuals '
        '(or 2024 with an XGBoost bridge for Sep–Dec). P10–P90 bands and the Sep–Dec 2024 bridge use live XGBoost quantile/recursive models.'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.3, 1.2, 1.0])
        with c1:
            cmp_years = st.multiselect(
                "Compare 2025 XGBoost against historical actual years",
                options=list(range(2017, 2025)),
                default=[2024, 2023],
                key="t2_cmp_years",
            )
        with c2:
            t2_scope_lbl = st.selectbox(
                "Geography",
                options=["Statewide (all 31 districts)"] + [title_name(d) for d in districts],
                key="t2_scope",
            )
        with c3:
            bridge_2024 = st.checkbox(
                "Bridge Sep–Dec 2024 with XGBoost",
                value=True,
                key="t2_bridge_2024",
                help="2024 has observed records only for Jan–Aug. When enabled, Sep–Dec 2024 XGBoost predictions are drawn dashed so 2024 spans 12 months.",
            )

    t2_ds = None if t2_scope_lbl.startswith("Statewide") else DS_LABEL_TO_CODE[t2_scope_lbl]
    f25_scope = fc[fc["Year"] == 2025]
    if t2_ds:
        f25_scope = f25_scope[f25_scope["District"] == t2_ds]
        obs_scope = obs[obs["District"] == t2_ds]
    else:
        obs_scope = obs

    s25 = f25_scope.groupby("Month")[["Predicted_Cases", "Lower_Bound", "Upper_Bound"]].sum().reindex(range(1, 13), fill_value=0)
    tot25 = int(s25["Predicted_Cases"].sum())
    peak_m25 = int(s25["Predicted_Cases"].idxmax())
    low_m25 = int(s25["Predicted_Cases"].idxmin())
    by_d25 = fc[fc["Year"] == 2025].groupby("District")["Predicted_Cases"].sum().sort_values(ascending=False)
    top_d25_name = title_name(by_d25.index[0])
    top_d25_val = int(by_d25.iloc[0])

    # KPI cards for 2025
    tk1, tk2, tk3, tk4 = st.columns(4)
    anchor_yr = 2024 if 2024 in cmp_years else (cmp_years[0] if cmp_years else 2023)
    anchor_months = list(range(1, 13)) if (anchor_yr != 2024 or bridge_2024) else list(range(1, 9))
    anchor_cases_df = obs_scope[obs_scope["Year"] == anchor_yr]
    anchor_tot = float(anchor_cases_df[anchor_cases_df["Month"].isin(anchor_months)]["Dengue_Cases"].sum())
    if anchor_yr == 2024 and bridge_2024:
        f24_b = fc[(fc["Year"] == 2024) & (fc["Month"] >= 9)]
        if t2_ds:
            f24_b = f24_b[f24_b["District"] == t2_ds]
        anchor_tot += float(f24_b["Predicted_Cases"].sum())
        anchor_lbl = "2024 (XGB-br)"
    elif anchor_yr == 2024:
        anchor_lbl = "2024 Jan–Aug"
    else:
        anchor_lbl = f"{anchor_yr}"

    with tk1:
        st.markdown(
            kpi_card(
                "2025 XGB predicted",
                fmt_int(tot25),
                "",
                delta_badge(tot25, anchor_tot, anchor_lbl, invert=True),
                "cases · vs " + anchor_lbl,
            ),
            unsafe_allow_html=True,
        )
    with tk2:
        share_peak = 100 * s25.loc[peak_m25, "Predicted_Cases"] / max(tot25, 1)
        st.markdown(
            kpi_card(
                "Peak 2025 forecast month",
                MONTH_NAMES[peak_m25 - 1],
                f"{int(s25.loc[peak_m25, 'Predicted_Cases']):,} cases",
                f'<span class="delta-badge" style="color:#0f766e;background:#ccfbf1;">{share_peak:.1f}% of 2025 total</span>',
                "Highest monthly XGBoost prediction",
            ),
            unsafe_allow_html=True,
        )
    with tk3:
        share_low = 100 * s25.loc[low_m25, "Predicted_Cases"] / max(tot25, 1)
        st.markdown(
            kpi_card(
                "Lowest 2025 forecast month",
                MONTH_NAMES[low_m25 - 1],
                f"{int(s25.loc[low_m25, 'Predicted_Cases']):,} cases",
                f'<span class="delta-badge" style="color:#475569;background:#f1f5f9;">{share_low:.1f}% of 2025 total</span>',
                "Lowest monthly XGBoost prediction",
            ),
            unsafe_allow_html=True,
        )
    with tk4:
        st.markdown(
            kpi_card(
                "Highest-burden district in 2025",
                title_name(by_d25.index[0])[:18],
                "",
                f'<span class="delta-badge" style="color:#0f766e;background:#ccfbf1;">{top_d25_val:,} XGB cases ({100*top_d25_val/max(int(by_d25.sum()),1):.1f}%)</span>',
                "Statewide district ranking (XGBoost 2025)",
            ),
            unsafe_allow_html=True,
        )

    # Chart 1: Monthly trajectory 2025 vs selected years
    with st.container(border=True):
        st.markdown('<div class="card-title">Monthly cases: 2025 XGBoost forecast vs historical actuals</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="card-sub">{html.escape(t2_scope_lbl)} · solid lines are observed actuals from the dataset; '
            '2025 is XGBoost predicted with shaded P10–P90 band</div>',
            unsafe_allow_html=True,
        )
        x_labels = [MONTH_NAMES[m - 1] for m in range(1, 13)]
        fig25 = go.Figure()
        fig25.add_trace(
            go.Scatter(
                x=x_labels, y=s25["Upper_Bound"].astype(float).tolist(),
                mode="lines", line=dict(width=0), name="2025 XGB P10–P90", showlegend=False, hoverinfo="skip",
            )
        )
        fig25.add_trace(
            go.Scatter(
                x=x_labels, y=s25["Lower_Bound"].astype(float).tolist(),
                mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(15,118,110,0.14)",
                name="2025 P10–P90 range", hoverinfo="skip", showlegend=True,
            )
        )
        fig25.add_trace(
            go.Scatter(
                x=x_labels, y=s25["Predicted_Cases"].astype(float).tolist(),
                mode="lines+markers", name="2025 (XGBoost forecast)",
                line=dict(color=TEAL, width=3.4), marker=dict(size=7, color=TEAL, line=dict(color="white", width=1.5)),
            )
        )

        palette = ["#1e293b", "#2563eb", "#f59e0b", "#8b5cf6", "#ec4899", "#16a34a", "#dc2626", "#64748b"]
        for i, yr in enumerate(sorted(cmp_years, reverse=True)):
            color = palette[i % len(palette)]
            sub_y = obs_scope[obs_scope["Year"] == yr]
            gm = sub_y.groupby("Month")["Dengue_Cases"].sum()
            ms = sorted(gm.index.tolist())
            lbl = f"{yr} actual" + (" (Jan–Aug)" if len(ms) < 12 else "")
            fig25.add_trace(
                go.Scatter(
                    x=[MONTH_NAMES[m - 1] for m in ms],
                    y=[float(gm.loc[m]) for m in ms],
                    mode="lines+markers", name=lbl,
                    line=dict(color=color, width=2.2), marker=dict(size=5),
                )
            )
            if yr == 2024 and bridge_2024 and 8 in ms:
                f24m = fc[(fc["Year"] == 2024) & (fc["Month"] >= 9)]
                if t2_ds:
                    f24m = f24m[f24m["District"] == t2_ds]
                f24g = f24m.groupby("Month")["Predicted_Cases"].sum()
                bridge_x = [MONTH_NAMES[7]] + [MONTH_NAMES[m - 1] for m in f24g.index]
                bridge_y = [float(gm.loc[8])] + [float(v) for v in f24g.values]
                fig25.add_trace(
                    go.Scatter(
                        x=bridge_x, y=bridge_y, mode="lines+markers",
                        name="2024 Sep–Dec (XGB bridge)", line=dict(color=color, width=2, dash="dot"),
                        marker=dict(size=5, symbol="circle-open"),
                    )
                )

        fig25.update_layout(
            height=440,
            margin=dict(l=10, r=10, t=50, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=11)),
            xaxis=dict(showgrid=False, title="Month", tickfont=dict(size=11, color=NAVY)),
            yaxis=dict(title="Cases", rangemode="tozero", gridcolor="#e8efed", tickformat="~s"),
            font=dict(family="Inter, Segoe UI, sans-serif"),
        )
        st.plotly_chart(fig25, width="stretch", config={"displaylogo": False}, key="t2_monthly_comp")

    # Chart 2: Continuous observed-to-forecast trajectory
    with st.container(border=True):
        st.markdown('<div class="card-title">Observed → XGBoost continuous trajectory into 2025</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-sub">Out-of-sample XGBoost test predictions on Mar 2023 – Aug 2024 connect into the recursive '
            'XGBoost forecast horizon (Sep 2024 – Dec 2025)</div>',
            unsafe_allow_html=True,
        )
        w_mode = st.pills(
            "Span",
            ["Test + forecast", "Full timeline"],
            default="Test + forecast",
            key="t2_traj_mode",
            label_visibility="collapsed",
        )
        st.plotly_chart(
            make_actual_vs_pred_figure(art, district=t2_ds, mode="forecast" if w_mode != "Full timeline" else "full"),
            width="stretch",
            config={"displaylogo": False},
            key="t2_traj_chart",
        )

    # District heatmap
    with st.container(border=True):
        st.markdown('<div class="card-title">2025 XGBoost forecast heatmap · all 31 districts × 12 months</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-sub">Predicted monthly dengue cases per district in 2025 (XGBoost only)</div>', unsafe_allow_html=True)

        piv = fc[fc["Year"] == 2025].pivot_table(
            index="District", columns="Month", values="Predicted_Cases", aggfunc="sum"
        ).reindex(columns=range(1, 13), fill_value=0)
        piv = piv.loc[piv.sum(axis=1).sort_values(ascending=True).index]  # largest on top
        hm_text = piv.astype(int).astype(str).values

        fig_hm = go.Figure(
            go.Heatmap(
                z=piv.values,
                x=x_labels,
                y=[title_name(d) for d in piv.index],
                colorscale=[[0, "#f0fdfa"], [0.25, "#99f6e4"], [0.55, "#14b8a6"], [0.8, "#0f766e"], [1, "#134e4a"]],
                hovertemplate="%{y} · %{x} 2025<br>XGBoost predicted: %{z} cases<extra></extra>",
                colorbar=dict(title="Cases", thickness=12),
                text=hm_text if piv.values.max() < 400 else None,
            )
        )
        fig_hm.update_layout(
            height=720,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(side="top", tickfont=dict(size=11, color=NAVY)),
            yaxis=dict(tickfont=dict(size=11, color=NAVY), automargin=True),
            font=dict(family="Inter, Segoe UI, sans-serif"),
        )
        st.plotly_chart(fig_hm, width="stretch", config={"displayModeBar": False}, key="t2_heatmap")

    # Monthly comparison table + downloads
    with st.container(border=True):
        st.markdown('<div class="card-title">Month-by-month 2025 XGBoost forecast vs actuals</div>', unsafe_allow_html=True)
        tbl = pd.DataFrame(
            {
                "Month": x_labels,
                "2025 XGB Predicted": s25["Predicted_Cases"].astype(int).values,
                "P10 Low": s25["Lower_Bound"].astype(int).values,
                "P90 High": s25["Upper_Bound"].astype(int).values,
            }
        )
        for yr in sorted(cmp_years):
            sub_y = obs_scope[obs_scope["Year"] == yr]
            gm = sub_y.groupby("Month")["Dengue_Cases"].sum()
            col_vals = [int(gm.loc[m]) if m in gm.index else None for m in range(1, 13)]
            col_name = f"{yr} Actual"
            tbl[col_name] = col_vals
            if yr == 2024 and bridge_2024:
                f24m = fc[(fc["Year"] == 2024) & (fc["Month"] >= 9)]
                if t2_ds:
                    f24m = f24m[f24m["District"] == t2_ds]
                f24g = f24m.groupby("Month")["Predicted_Cases"].sum().to_dict()
                for m in range(9, 13):
                    tbl.loc[m - 1, col_name] = int(f24g.get(m, 0))
                tbl.rename(columns={col_name: f"{yr} (Jan–Aug actual + XGB Sep–Dec)"}, inplace=True)

        st.dataframe(tbl, width="stretch", hide_index=True)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download 2025 XGBoost district forecast (372 rows)",
                data=fc[fc["Year"] == 2025][["District", "Date", "Predicted_Cases", "Lower_Bound", "Upper_Bound", "Risk_Score", "Risk"]].to_csv(index=False).encode("utf-8"),
                file_name="Karnataka_Dengue_2025_XGBoost_Forecast_Dashboard.csv",
                mime="text/csv",
                key="t2_dl_2025",
            )
        with d2:
            st.download_button(
                "Download full XGBoost forecast Sep 2024 – Dec 2025 (496 rows)",
                data=fc[["District", "Date", "Predicted_Cases", "Lower_Bound", "Upper_Bound", "Risk_Score", "Risk"]].to_csv(index=False).encode("utf-8"),
                file_name="Karnataka_Dengue_XGBoost_Forecast_Sep2024_Dec2025.csv",
                mime="text/csv",
                key="t2_dl_full_fc",
            )


# ==============================================================================
# TAB 3: XGBOOST MODEL & VALIDATION
# ==============================================================================
with tab_model:
    st.markdown(
        '<div class="banner-info">'
        '<b>Only XGBoost is used here.</b> Held-out Actual vs XGBoost Predicted values and test metrics are loaded verbatim from '
        f'<code>{html.escape(art.get("test_source_file", "XGBoost_Test_Predictions.csv"))}</code> '
        f'— <b>{art["n_test"]:,} district-months</b> from <b>{art["test_start"].strftime("%b %Y")} to {art["test_end"].strftime("%b %Y")}</b> '
        '(<code>Actual_Cases</code> vs XGBoost <code>Predicted_Cases</code>). High-case classification uses the pre-test 75th-percentile '
        f'target threshold (<b>{cls["threshold"]:.0f}</b> cases, notebook cell 11). Observed district cases and risk levels come from '
        f'<code>{html.escape(art["source_file"])}</code>.'
        '</div>',
        unsafe_allow_html=True,
    )

    mk1, mk2, mk3, mk4, mk5 = st.columns(5)
    with mk1:
        st.markdown(kpi_card("Test MAE", f"{metrics['mae']:.2f}", "cases", '<span class="delta-badge" style="background:#f1f5f9;color:#475569;">per district-month</span>', "Held-out Mar 2023 – Aug 2024"), unsafe_allow_html=True)
    with mk2:
        st.markdown(kpi_card("Test RMSE", f"{metrics['rmse']:.2f}", "cases", '<span class="delta-badge" style="background:#f1f5f9;color:#475569;">per district-month</span>', "Penalises large spike misses"), unsafe_allow_html=True)
    with mk3:
        st.markdown(kpi_card("Test R² (district)", f"{metrics['r2']:.3f}", "", f'<span class="delta-badge" style="background:#ccfbf1;color:#0f766e;">Statewide R²: {metrics["statewide_r2"]:.3f}</span>', f"Statewide MAE: {metrics['statewide_mae']:.0f} cases/mo"), unsafe_allow_html=True)
    with mk4:
        st.markdown(kpi_card("High-case F1", f"{cls['f1']:.3f}", "", f'<span class="delta-badge" style="background:#ccfbf1;color:#0f766e;">Accuracy: {cls["accuracy"]:.1%}</span>', f"Threshold ≥ {cls['threshold']:.0f} cases (train P75)"), unsafe_allow_html=True)
    with mk5:
        st.markdown(kpi_card("MAPE (non-zero)", f"{metrics['mape']:.1f}%", "", '<span class="delta-badge" style="background:#f1f5f9;color:#475569;">zero-inflated counts</span>', "Only actual > 0 rows"), unsafe_allow_html=True)

    with st.expander("Model configuration, features & downloads", expanded=False):
        st.markdown(
            "**XGBoost pipeline & attached CSV outputs**\n"
            "- **Observed cases (2017 – Aug 2024):** `ka-dengue-rainfall-merged-sorted-2017-2024.csv` — sum of `daily.positive.total` "
            "per district-month (2,714 district-months, 87,270 cases; 2023 = 15,388). Monthly rainfall and min/max temperature "
            "covariates come from the monthly weather tables because the attached daily CSV has no temperature columns and partial "
            "rainfall coverage; no case values are taken from weather tables.\n"
            f"- **Held-out Actual vs Predicted:** `{art.get('test_source_file', 'XGBoost_Test_Predictions.csv')}` (XGBoost `count:poisson`, "
            "`Date` Mar 2023 – Aug 2024, 558 district-months; Actual total 27,538, Predicted total 17,224). Note: this is the held-out "
            "test window ending Aug 2024, **not** 2025 actuals.\n"
            f"- **2025 point forecasts:** `{art.get('forecast_2025_source_file', 'Karnataka_Dengue_2025_XGBoost_Forecast.csv')}` and "
            f"`{art.get('statewide_2025_source_file', 'Karnataka_Dengue_2025_Statewide_Summary.csv')}` (statewide sum **8,968** cases).\n"
            "- **Live XGBoost auxiliary models:** `n_estimators=700`, `learning_rate=0.03`, `max_depth=5`, `min_child_weight=3`, "
            "`subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=5`, `random_state=42` — used for feature importance, "
            "Sep–Dec 2024 bridge, and `reg:quantileerror` (α = 0.10 / 0.90) P10–P90 bands scaled around the saved 2025 point forecasts."
        )
        c_dl1, c_dl2, c_dl3 = st.columns(3)
        with c_dl1:
            st.download_button(
                f"Download exact held-out test CSV ({len(art['test_results'])} rows)",
                data=(ROOT_DIR / art.get("test_source_file", "XGBoost_Test_Predictions.csv")).read_bytes(),
                file_name="XGBoost_Test_Predictions.csv",
                mime="text/csv",
                key="t3_dl_test",
            )
        with c_dl2:
            st.download_button(
                "Download exact 2025 forecast CSV (372 rows)",
                data=(ROOT_DIR / art.get("forecast_2025_source_file", "Karnataka_Dengue_2025_XGBoost_Forecast.csv")).read_bytes(),
                file_name="Karnataka_Dengue_2025_XGBoost_Forecast.csv",
                mime="text/csv",
                key="t3_dl_fc25_exact",
            )
        with c_dl3:
            st.download_button(
                "Download feature importance CSV",
                data=art["feature_importance"].to_csv(index=False).encode("utf-8"),
                file_name="XGBoost_Feature_Importance.csv",
                mime="text/csv",
                key="t3_dl_fi",
            )

    with st.container(border=True):
        st.markdown('<div class="card-title">Actual vs XGBoost Predicted — figure (statewide monthly totals)</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-sub">Same notebook figure style as Actual_vs_Predicted_Dengue_XGBoost.png, plotted from the attached XGBoost_Test_Predictions.csv</div>',
            unsafe_allow_html=True,
        )
        render_actual_vs_pred_png_block(art, "t3_avp_png")

    # Scatter + Confusion matrix
    sc_l, sc_r = st.columns([1.15, 1.0], gap="medium")
    with sc_l:
        with st.container(border=True):
            st.markdown('<div class="card-title">Actual vs XGBoost Predicted (held-out district-months)</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card-sub">Each dot is one district-month in Mar 2023 – Aug 2024 · colour = High vs Low case class (threshold {cls["threshold"]:.0f})</div>', unsafe_allow_html=True)

            tr = art["test_results"].copy()
            thr = cls["threshold"]
            low_df = tr[tr["Actual_Cases"] < thr]
            high_df = tr[tr["Actual_Cases"] >= thr]

            fig_sc = go.Figure()
            fig_sc.add_trace(
                go.Scatter(
                    x=low_df["Actual_Cases"], y=low_df["Predicted_Raw"],
                    mode="markers", name=f"Actual < {thr:.0f} (Low class)",
                    marker=dict(size=6, color="rgba(37, 99, 235, 0.55)"),
                    text=[f"{title_name(d)} · {dt.strftime('%b %Y')}" for d, dt in zip(low_df["District"], low_df["Date"])],
                    hovertemplate="%{text}<br>Actual: %{x:.0f}<br>XGBoost: %{y:.1f}<extra></extra>",
                )
            )
            fig_sc.add_trace(
                go.Scatter(
                    x=high_df["Actual_Cases"], y=high_df["Predicted_Raw"],
                    mode="markers", name=f"Actual ≥ {thr:.0f} (High class)",
                    marker=dict(size=7, color="rgba(220, 38, 38, 0.65)"),
                    text=[f"{title_name(d)} · {dt.strftime('%b %Y')}" for d, dt in zip(high_df["District"], high_df["Date"])],
                    hovertemplate="%{text}<br>Actual: %{x:.0f}<br>XGBoost: %{y:.1f}<extra></extra>",
                )
            )
            max_ax = max(float(tr["Actual_Cases"].max()), float(tr["Predicted_Raw"].max())) * 1.05
            fig_sc.add_trace(
                go.Scatter(x=[0, max_ax], y=[0, max_ax], mode="lines", name="Perfect prediction (y = x)",
                           line=dict(color="#64748b", dash="dash", width=1.5))
            )
            fig_sc.update_layout(
                height=430,
                margin=dict(l=10, r=10, t=50, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=11)),
                xaxis=dict(title="Actual cases (district-month)", gridcolor="#e8efed", rangemode="tozero"),
                yaxis=dict(title="XGBoost predicted cases", gridcolor="#e8efed", rangemode="tozero"),
                font=dict(family="Inter, Segoe UI, sans-serif"),
            )
            st.plotly_chart(fig_sc, width="stretch", config={"displaylogo": False}, key="t3_scatter")

    with sc_r:
        with st.container(border=True):
            st.markdown('<div class="card-title">High-case alert classification</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card-sub">XGBoost counts converted to High/Low using training 75th percentile ({thr:.0f} cases/month)</div>', unsafe_allow_html=True)

            cm_arr = np.array(cls["confusion_matrix"])
            fig_cm = go.Figure(
                go.Heatmap(
                    z=cm_arr.astype(float),
                    x=["Pred Low", "Pred High"],
                    y=["Low actual", "High actual"],
                    colorscale=[[0, "#f0fdfa"], [1, "#0f766e"]],
                    showscale=False,
                    text=[
                        [f"{int(cm_arr[0,0])}\n(TN)", f"{int(cm_arr[0,1])}\n(FP)"],
                        [f"{int(cm_arr[1,0])}\n(FN)", f"{int(cm_arr[1,1])}\n(TP)"],
                    ],
                    texttemplate="%{text}",
                    textfont=dict(size=16, color="#0f172a"),
                    hovertemplate="%{y} / %{x}: %{z}<extra></extra>",
                )
            )
            fig_cm.update_layout(
                height=250,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(side="top"),
                yaxis=dict(autorange="reversed"),
                font=dict(family="Inter, Segoe UI, sans-serif"),
            )
            st.plotly_chart(fig_cm, width="stretch", config={"displayModeBar": False}, key="t3_cm")

            st.markdown(
                f"""
                <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-top:8px;">
                  <div style="background:#f8fafc;border-radius:9px;padding:9px 12px;">
                    <div class="mini-label">Precision</div>
                    <div style="font-size:20px;font-weight:800;color:#0f172a;">{cls['precision']:.3f}</div>
                  </div>
                  <div style="background:#f8fafc;border-radius:9px;padding:9px 12px;">
                    <div class="mini-label">Recall</div>
                    <div style="font-size:20px;font-weight:800;color:#0f172a;">{cls['recall']:.3f}</div>
                  </div>
                  <div style="background:#f8fafc;border-radius:9px;padding:9px 12px;">
                    <div class="mini-label">F1-score</div>
                    <div style="font-size:20px;font-weight:800;color:#0f172a;">{cls['f1']:.3f}</div>
                  </div>
                  <div style="background:#f8fafc;border-radius:9px;padding:9px 12px;">
                    <div class="mini-label">Accuracy</div>
                    <div style="font-size:20px;font-weight:800;color:#0f172a;">{cls['accuracy']:.3f}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Feature importance + Per-district performance
    fi_l, pd_r = st.columns([1.0, 1.15], gap="medium")
    with fi_l:
        with st.container(border=True):
            st.markdown('<div class="card-title">XGBoost feature importance</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Gain-based importance from the XGBoost evaluation model (top 18 features)</div>', unsafe_allow_html=True)
            fi = art["feature_importance"].head(18).iloc[::-1]
            fig_fi = go.Figure(
                go.Bar(
                    x=fi["Importance"], y=fi["Feature"], orientation="h",
                    marker=dict(color=TEAL),
                    hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>",
                )
            )
            fig_fi.update_layout(
                height=500,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Importance", gridcolor="#e8efed"),
                yaxis=dict(tickfont=dict(size=11, color=NAVY)),
                font=dict(family="Inter, Segoe UI, sans-serif"),
            )
            st.plotly_chart(fig_fi, width="stretch", config={"displayModeBar": False}, key="t3_fi")

    with pd_r:
        with st.container(border=True):
            st.markdown('<div class="card-title">XGBoost test error by district</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Held-out test MAE (cases per district-month, Mar 2023 – Aug 2024) · sorted best to worst</div>', unsafe_allow_html=True)
            pdm = art["per_district_metrics"].sort_values("MAE", ascending=True)
            fig_pdm = go.Figure(
                go.Bar(
                    x=pdm["District_Name"], y=pdm["MAE"],
                    marker=dict(color=[TEAL if v <= pdm["MAE"].median() else "#5eead4" for v in pdm["MAE"]]),
                    customdata=pdm[["Actual_Total", "Predicted_Total", "R2"]].values,
                    hovertemplate=(
                        "%{x}<br>MAE: %{y:.1f} cases/mo<br>Test actual sum: %{customdata[0]:,.0f}"
                        "<br>Test pred sum: %{customdata[1]:,.0f}<br>R²: %{customdata[2]:.3f}<extra></extra>"
                    ),
                )
            )
            fig_pdm.update_layout(
                height=500,
                margin=dict(l=10, r=10, t=10, b=30),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(tickangle=-60, tickfont=dict(size=9.5, color=NAVY)),
                yaxis=dict(title="MAE (cases / district-month)", gridcolor="#e8efed", rangemode="tozero"),
                font=dict(family="Inter, Segoe UI, sans-serif"),
            )
            st.plotly_chart(fig_pdm, width="stretch", config={"displayModeBar": False}, key="t3_pdm")

    with st.container(border=True):
        st.markdown('<div class="card-title">Per-district held-out performance table</div>', unsafe_allow_html=True)
        pdt = art["per_district_metrics"].drop(columns=["District"]).copy().sort_values("MAE")
        pdt["R2"] = pdt["R2"].round(3)
        pdt["MAE"] = pdt["MAE"].round(2)
        pdt["RMSE"] = pdt["RMSE"].round(2)
        pdt["Actual_Total"] = pdt["Actual_Total"].round(0).astype(int)
        pdt["Predicted_Total"] = pdt["Predicted_Total"].round(0).astype(int)
        pdt = pdt.rename(
            columns={
                "District_Name": "District",
                "Actual_Total": "Actual Cases (18 mo)",
                "Predicted_Total": "XGB Predicted (18 mo)",
                "MAE": "MAE / mo",
                "RMSE": "RMSE / mo",
                "R2": "R²",
            }
        )[["District", "Actual Cases (18 mo)", "XGB Predicted (18 mo)", "MAE / mo", "RMSE / mo", "R²"]]
        st.dataframe(pdt, width="stretch", hide_index=True, height=420)
