"""UI helpers, HTML components, and Plotly chart builders for the dashboard."""

from __future__ import annotations

import html
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from backend.data_pipeline import (
    MONTH_FULL_NAMES,
    MONTH_NAMES,
    RISK_BG,
    RISK_COLORS,
    RISK_PASTEL,
    compute_risk_scores,
    risk_label,
    title_name,
)

TEAL = "#0f766e"
TEAL_DARK = "#115e59"
NAVY = "#1e293b"
MUTED = "#64748b"
BORDER = "#e2e8f0"
RAIN_BLUE = "#3b82f6"
AMBER = "#f59e0b"


def fmt_int(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v):
        return "—"
    return f"{int(round(float(v))):,}"


def fmt_num(v, decimals: int = 1) -> str:
    if v is None or pd.isna(v):
        return "—"
    return f"{float(v):,.{decimals}f}"


def pct_change(cur: float, prev: float) -> float | None:
    if prev is None or pd.isna(prev) or float(prev) == 0:
        return None
    return (float(cur) - float(prev)) / abs(float(prev)) * 100.0


def delta_badge(
    cur: float,
    prev: float,
    prev_label: str,
    mode: str = "pct",
    invert: bool = False,
    neutral: bool = False,
) -> str:
    """Return an HTML delta pill. invert=True means increase is bad (cases/risk)."""
    color = "#475569"
    bg = "#f1f5f9"

    if mode == "int":
        diff = float(cur) - float(prev)
        if abs(diff) < 1e-9:
            txt = f"0 vs {prev_label}"
        else:
            sign = "+" if diff > 0 else "−"
            txt = f"{sign}{int(abs(round(diff)))} vs {prev_label}"
        positive = diff > 0
    elif mode == "abs":
        diff = float(cur) - float(prev)
        arrow = "▲" if diff >= 0 else "▼"
        txt = f"{arrow} {abs(diff):.1f}°C vs {prev_label}"
        positive = diff >= 0
    else:
        pct = pct_change(cur, prev)
        if pct is None:
            return f'<span class="delta-badge" style="color:{color};background:{bg};">vs {html.escape(prev_label)}</span>'
        arrow = "▲" if pct >= 0 else "▼"
        txt = f"{arrow} {abs(pct):.1f}% vs {prev_label}"
        positive = pct >= 0

    if not neutral:
        is_bad = positive if invert else not positive
        if is_bad:
            color, bg = "#b91c1c", "#fee2e2"
        else:
            color, bg = "#15803d", "#dcfce7"
    else:
        color, bg = "#0369a1", "#e0f2fe"

    return (
        f'<span class="delta-badge" style="color:{color};background:{bg};font-size:10.5px;padding:2px 7px;">'
        f"{html.escape(txt)}</span>"
    )


def risk_pill(risk: str, score=None, short: bool = False) -> str:
    colors = {"Low": "#15803d", "Medium": "#b45309", "High": "#b91c1c"}
    label_txt = {"Low": "LOW", "Medium": "MED", "High": "HIGH"}[risk] if short else risk.title()
    sc_html = (
        f'<span style="opacity:0.8;margin-left:5px;font-weight:600;">{int(score)}</span>'
        if score is not None
        else ""
    )
    return (
        f'<span style="display:inline-flex;align-items:center;background:{RISK_BG[risk]};'
        f"color:{colors[risk]};padding:2px 9px;border-radius:999px;font-size:11px;"
        f'font-weight:700;letter-spacing:0.03em;white-space:nowrap;">'
        f"{label_txt}{sc_html}</span>"
    )


def kpi_card(label: str, value: str, unit: str, badge: str, sub: str = "") -> str:
    unit_html = (
        f'<span style="font-size:11.5px;font-weight:500;color:{MUTED};margin-left:4px;">{html.escape(unit)}</span>'
        if unit
        else ""
    )
    sub_html = (
        f'<div style="font-size:10.5px;line-height:1.3;color:{MUTED};margin-top:6px;">{html.escape(sub)}</div>'
        if sub
        else ""
    )
    return f"""
    <div class="kpi-card">
      <div style="font-size:11.5px;font-weight:600;color:{MUTED};letter-spacing:0;line-height:1.25;white-space:nowrap;">{html.escape(label)}</div>
      <div style="font-size:25px;font-weight:700;color:#0f172a;line-height:1.25;margin-top:6px;white-space:nowrap;">
        {value}{unit_html}
      </div>
      <div style="margin-top:8px;line-height:1;">{badge}</div>
      {sub_html}
    </div>
    """


def period_card_header(title: str, subtitle: str) -> str:
    return f"""
    <div style="margin-bottom:4px;">
      <div style="font-size:16px;font-weight:700;color:#0f172a;">{html.escape(title)}</div>
      <div style="font-size:12px;color:{MUTED};margin-top:2px;">{html.escape(subtitle)}</div>
    </div>
    """


def resolve_period(
    art: dict,
    year: int,
    months: list[int],
    label: str | None = None,
) -> dict:
    """
    Build combined district-level metrics for a calendar year and list of months.
    Observed months pull actual records; forecast months (Sep 2024 - Dec 2025) pull
    XGBoost predictions with climatological weather for context.
    """
    months = sorted(set(int(m) for m in months))
    target_dates = [pd.Timestamp(year=year, month=m, day=1) for m in months]

    obs = art["obs"]
    fc = art["forecast"]
    tp = art["timeline_pred"]
    case_cap = art["case_cap"]

    obs_dates_available = set(obs["Date"].unique())
    fc_dates_available = set(fc["Date"].unique())

    covered_obs_dates = [d for d in target_dates if d in obs_dates_available]
    covered_fc_dates = [d for d in target_dates if d not in obs_dates_available and d in fc_dates_available]
    covered_dates = sorted(covered_obs_dates + covered_fc_dates)
    n_period_months = max(len(covered_dates), 1)

    obs_sub = obs[obs["Date"].isin(covered_obs_dates)].copy() if covered_obs_dates else pd.DataFrame()
    fc_sub = fc[fc["Date"].isin(covered_fc_dates)].copy() if covered_fc_dates else pd.DataFrame()
    pred_sub = tp[tp["Date"].isin(covered_dates)] if covered_dates else pd.DataFrame()

    # Assemble unified district-month records
    parts = []
    if not obs_sub.empty:
        o = obs_sub.copy()
        o["Cases_Val"] = o["Dengue_Cases"]
        o["Rain_Val"] = o["Rainfall"]
        o["TMax_Val"] = o["Max_Temp"]
        o["TMin_Val"] = o["Min_Temp"]
        o["Is_Forecast"] = False
        parts.append(o[["District", "Date", "Cases_Val", "Rain_Val", "TMax_Val", "TMin_Val", "Is_Forecast"]])
    if not fc_sub.empty:
        f = fc_sub.copy()
        f["Cases_Val"] = f["Predicted_Cases"]
        f["Rain_Val"] = f["Rainfall_Clim"]
        f["TMax_Val"] = f["Max_Temp_Clim"]
        f["TMin_Val"] = f["Min_Temp_Clim"]
        f["Is_Forecast"] = True
        parts.append(f[["District", "Date", "Cases_Val", "Rain_Val", "TMax_Val", "TMin_Val", "Is_Forecast"]])

    if parts:
        unified = pd.concat(parts, ignore_index=True)
    else:
        unified = pd.DataFrame(columns=["District", "Date", "Cases_Val", "Rain_Val", "TMax_Val", "TMin_Val", "Is_Forecast"])

    if not unified.empty:
        g = unified.groupby("District").agg(
            Cases=("Cases_Val", "sum"),
            Rainfall=("Rain_Val", "sum"),
            TMax=("TMax_Val", "mean"),
            TMin=("TMin_Val", "mean"),
            Rows=("Date", "count"),
        )
        # XGBoost predictions for the exact same period & districts
        if not pred_sub.empty:
            p_grp = pred_sub.groupby("District")["Predicted_Cases"].sum()
            f_grp = fc_sub.groupby("District")["Predicted_Cases"].sum() if not fc_sub.empty else pd.Series(dtype=float)
            combined_pred = {}
            for d in g.index:
                # For observed dates in this period, take model timeline predictions;
                # for forecast dates take XGBoost forecast predictions.
                val = 0.0
                found = False
                if d in p_grp.index:
                    val += float(p_grp.loc[d])
                    found = True
                if d in f_grp.index:
                    # Avoid double counting: timeline_pred ends Aug 2024 and forecast starts Sep 2024
                    val += float(f_grp.loc[d])
                    found = True
                combined_pred[d] = val if found else np.nan
            g["XGB_Pred"] = pd.Series(combined_pred)
        else:
            g["XGB_Pred"] = np.nan

        g["Rain_Avg_MM"] = unified.groupby("District")["Rain_Val"].mean()
        g["Risk_Score"] = compute_risk_scores(
            g["Cases"], g["Rainfall"], g["TMax"], n_period_months, case_cap
        ).to_numpy()
        g["Risk"] = g["Risk_Score"].map(risk_label)
    else:
        g = pd.DataFrame(
            columns=["Cases", "Rainfall", "TMax", "TMin", "Rows", "XGB_Pred", "Rain_Avg_MM", "Risk_Score", "Risk"]
        )

    has_forecast = len(covered_fc_dates) > 0
    is_pure_forecast = len(covered_fc_dates) > 0 and len(covered_obs_dates) == 0

    if label is None:
        if is_pure_forecast:
            label = f"{year} XGBoost forecast" if len(months) == 12 else f"{MONTH_FULL_NAMES[months[0]-1]} {year} (XGBoost)"
        elif len(months) == 12:
            label = f"Jan–Dec {year}"
        elif len(months) == 1:
            label = f"{MONTH_FULL_NAMES[months[0]-1]} {year}"
        else:
            first_m = MONTH_NAMES[months[0] - 1]
            last_m = MONTH_NAMES[months[-1] - 1]
            label = f"{first_m}–{last_m} {year}"

    high_n = int((g["Risk"] == "High").sum()) if not g.empty else 0
    med_n = int((g["Risk"] == "Medium").sum()) if not g.empty else 0
    low_n = int((g["Risk"] == "Low").sum()) if not g.empty else 0

    total_cases = float(g["Cases"].sum()) if not g.empty else 0.0
    total_pred = float(g["XGB_Pred"].sum()) if (not g.empty and g["XGB_Pred"].notna().any()) else np.nan
    avg_rain = float(unified["Rain_Val"].mean()) if not unified.empty else 0.0
    avg_tmax = float(unified["TMax_Val"].mean()) if not unified.empty else 0.0

    return {
        "district_df": g.sort_values("Cases", ascending=False) if not g.empty else g,
        "unified": unified,
        "total_cases": total_cases,
        "total_pred": total_pred,
        "avg_rain": avg_rain,
        "avg_tmax": avg_tmax,
        "high_count": high_n,
        "med_count": med_n,
        "low_count": low_n,
        "n_with_data": int(len(g)),
        "n_period_months": n_period_months,
        "label": label,
        "months": months,
        "year": year,
        "is_pure_forecast": is_pure_forecast,
        "has_forecast": has_forecast,
    }


def period_options_for_year(obs: pd.DataFrame, year: int) -> list[tuple[str, list[int], str]]:
    """Return list of (display_label, month_list, period_label) options for PERIOD selectbox."""
    if year == 2025:
        opts = [("All 12 months (XGBoost)", list(range(1, 13)), "Jan–Dec 2025 (XGBoost)")]
        for m in range(1, 13):
            opts.append((f"{MONTH_FULL_NAMES[m-1]} (XGBoost)", [m], f"{MONTH_FULL_NAMES[m-1]} 2025 (XGBoost)"))
        return opts

    opts = []
    obs_months = sorted(obs[obs["Year"] == year]["Month"].unique().tolist())
    all_label = "All months"
    all_plabel = f"Jan–Dec {year}" if len(obs_months) == 12 else f"Jan–Aug {year} (observed)" if year == 2024 else f"{year} ({len(obs_months)} observed months)"
    opts.append((all_label, obs_months, all_plabel))

    if year == 2024:
        opts.insert(1, ("All 12 months (incl. Sep–Dec XGB)", list(range(1, 13)), "Jan–Aug 2024 actual + Sep–Dec XGB"))
        for m in range(1, 13):
            if m <= 8:
                opts.append((f"{MONTH_FULL_NAMES[m-1]} (actual)", [m], f"{MONTH_FULL_NAMES[m-1]} 2024"))
            else:
                opts.append((f"{MONTH_FULL_NAMES[m-1]} (XGBoost)", [m], f"{MONTH_FULL_NAMES[m-1]} 2024 (XGBoost)"))
    else:
        for m in obs_months:
            opts.append((MONTH_FULL_NAMES[m - 1], [m], f"{MONTH_FULL_NAMES[m-1]} {year}"))
    return opts


def _geo_feature_rings(geojson: dict, geo_name: str) -> tuple[list, list]:
    """Return lon/lat lists (with None separators) for a GeoJSON district feature's boundary rings."""
    lons, lats = [], []
    if not geojson:
        return lons, lats
    for feat in geojson.get("features", []):
        props = feat.get("properties", {})
        if props.get("district") != geo_name:
            continue
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        polys = coords if gtype == "MultiPolygon" else ([coords] if gtype == "Polygon" else [])
        for poly in polys:
            for ring in poly:
                if not ring:
                    continue
                for pt in ring:
                    lons.append(pt[0])
                    lats.append(pt[1])
                lons.append(None)
                lats.append(None)
    return lons, lats


def make_map_figure(
    art: dict,
    res: dict,
    map_layer: str,
    selected_district: str | None = None,
) -> go.Figure:
    g = res["district_df"]
    meta_map = art["label_meta"]
    geojson = art["geojson"]
    all_ds = art["districts"]

    fig = go.Figure()

    # Polygon traces (no text labels on the map; hover tooltip on hover only)
    if geojson is not None:
        if map_layer == "Risk":
            order = [("High", "High risk"), ("Medium", "Medium risk"), ("Low", "Low risk")]
            for cat, legend_label in order:
                geos = []
                cd = []
                for d in all_ds:
                    gm = meta_map[d]["geo_name"]
                    if gm is None:
                        continue
                    if d in g.index and g.loc[d, "Risk"] == cat:
                        geos.append(gm)
                        cd.append([d, title_name(d), float(g.loc[d, "Cases"]), row_rain(g, d), int(g.loc[d, "Risk_Score"]), cat])
                if not geos:
                    continue
                fig.add_trace(
                    go.Choropleth(
                        geojson=geojson,
                        featureidkey="properties.district",
                        locations=geos,
                        z=[1] * len(geos),
                        colorscale=[[0, RISK_PASTEL[cat]], [1, RISK_PASTEL[cat]]],
                        showscale=False,
                        name=legend_label,
                        legendgroup=cat,
                        marker=dict(line=dict(color="#94a3b8", width=0.8)),
                        selected=dict(marker=dict(opacity=1.0)),
                        unselected=dict(marker=dict(opacity=1.0)),
                        customdata=cd,
                        hovertemplate=(
                            "<b>%{customdata[1]}</b><br>Risk: %{customdata[5]} (%{customdata[4]})"
                            "<br>Cases: %{customdata[2]:,.0f}<br>Rainfall: %{customdata[3]:,.0f} mm"
                            "<br><i>Click to pick this district</i><extra></extra>"
                        ),
                    )
                )
        else:
            geos, zs, custom = [], [], []
            col = "Cases" if map_layer == "Cases" else "Rainfall"
            for d in all_ds:
                gm = meta_map[d]["geo_name"]
                if gm is None or d not in g.index:
                    continue
                geos.append(gm)
                zs.append(float(g.loc[d, col]))
                custom.append([d, title_name(d), float(g.loc[d, "Cases"]), float(g.loc[d, "Rainfall"]), int(g.loc[d, "Risk_Score"]), g.loc[d, "Risk"]])

            colorscale = (
                [[0.0, "#ecfdf5"], [0.35, "#6ee7b7"], [0.7, "#10b981"], [1.0, "#064e3b"]]
                if map_layer == "Cases"
                else [[0.0, "#f0f9ff"], [0.35, "#7dd3fc"], [0.7, "#0284c7"], [1.0, "#0c4a6e"]]
            )
            if geos:
                fig.add_trace(
                    go.Choropleth(
                        geojson=geojson,
                        featureidkey="properties.district",
                        locations=geos,
                        z=zs,
                        colorscale=colorscale,
                        zmin=0,
                        colorbar=dict(
                            title=dict(text=col, font=dict(size=11)),
                            thickness=12,
                            len=0.5,
                            x=0.99,
                            bgcolor="rgba(255,255,255,0.85)",
                            outlinewidth=0,
                        ),
                        marker=dict(line=dict(color="#ffffff", width=0.9)),
                        selected=dict(marker=dict(opacity=1.0)),
                        unselected=dict(marker=dict(opacity=1.0)),
                        customdata=custom,
                        hovertemplate=(
                            "<b>%{customdata[1]}</b><br>"
                            + ("Cases: %{z:,.0f}" if map_layer == "Cases" else "Rainfall: %{z:,.0f} mm")
                            + "<br>Risk: %{customdata[5]} (%{customdata[4]})"
                            + "<br><i>Click to pick this district</i><extra></extra>"
                        ),
                    )
                )

    # District dot markers (also make Vijayanagar, which has no polygon, easy to click)
    # Marker trace sits behind boundary lines visually by using small clean dots.
    m_lons, m_lats, m_colors, m_sizes, m_cd, m_hover = [], [], [], [], [], []
    for d in all_ds:
        meta = meta_map[d]
        risk = g.loc[d, "Risk"] if d in g.index else "Low"
        has_poly = meta["geo_name"] is not None
        m_lons.append(meta["marker_lon"])
        m_lats.append(meta["marker_lat"])
        m_colors.append(RISK_COLORS[risk] if has_poly else "#0f766e")
        m_sizes.append(6 if has_poly else 10)
        m_cd.append([d])
        if d in g.index:
            row = g.loc[d]
            m_hover.append(
                f"<b>{title_name(d)}</b><br>"
                f"{'XGBoost predicted' if res['is_pure_forecast'] else 'Cases'}: {fmt_int(row['Cases'])}"
                + (f"<br>XGBoost pred (same months): {fmt_int(row['XGB_Pred'])}" if not res["is_pure_forecast"] and pd.notna(row["XGB_Pred"]) else "")
                + f"<br>Rainfall: {row['Rainfall']:,.0f} mm"
                + f"<br>Risk score: {int(row['Risk_Score'])} · {row['Risk']}"
            )
        else:
            m_hover.append(f"<b>{title_name(d)}</b><br>No records in selected period")
    m_hover = [h + "<extra></extra>" for h in m_hover]

    fig.add_trace(
        go.Scattergeo(
            lon=m_lons,
            lat=m_lats,
            mode="markers",
            marker=dict(size=m_sizes, color=m_colors, line=dict(color="white", width=1.2)),
            selected=dict(marker=dict(opacity=1.0)),
            unselected=dict(marker=dict(opacity=1.0)),
            customdata=m_cd,
            text=m_hover,
            hovertemplate="%{text}",
            showlegend=False,
            name="District points",
        )
    )

    # Selected district highlight: bold boundary outline + ring around its point
    if selected_district and selected_district in meta_map:
        smeta = meta_map[selected_district]
        olons, olats = _geo_feature_rings(geojson, smeta["geo_name"]) if smeta["geo_name"] else ([], [])
        if olons:
            fig.add_trace(
                go.Scattergeo(
                    lon=olons,
                    lat=olats,
                    mode="lines",
                    line=dict(color="#0f172a", width=2.6),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        fig.add_trace(
            go.Scattergeo(
                lon=[smeta["marker_lon"]],
                lat=[smeta["marker_lat"]],
                mode="markers",
                marker=dict(
                    size=20,
                    symbol="circle-open",
                    color="#0f172a",
                    line=dict(color="#0f172a", width=2.4),
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.update_layout(
        height=560,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        uirevision="karnataka_map_clean",
        dragmode=False,
        clickmode="event+select",
        geo=dict(
            projection_type="mercator",
            lataxis=dict(range=[11.15, 18.65], showgrid=False),
            lonaxis=dict(range=[73.95, 78.95], showgrid=False),
            showland=False,
            showcountries=False,
            showcoastlines=False,
            showframe=False,
            bgcolor="rgba(0,0,0,0)",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor=BORDER,
            borderwidth=1,
            font=dict(size=11, color=NAVY),
        ),
        font=dict(family="Inter, Segoe UI, sans-serif", color=NAVY),
    )
    return fig


def row_rain(g: pd.DataFrame, d: str) -> float:
    return float(g.loc[d, "Rainfall"])


def make_cases_rain_forecast_fig(art: dict, start_year: int = 2022) -> go.Figure:
    obs = art["obs"]
    fc = art["forecast"]
    test_start = art["test_start"]
    tp = art["timeline_pred"]
    last_obs_date = art["last_observed_date"]

    start_date = pd.Timestamp(f"{start_year}-01-01")

    o = obs[obs["Date"] >= start_date].groupby("Date", as_index=False).agg(
        Cases=("Dengue_Cases", "sum"), Rain=("Rainfall", "mean")
    ).sort_values("Date")

    # XGBoost test predictions (out-of-sample) + recursive forecast (Sep 2024 - Dec 2025)
    t_test = tp[(tp["Split"] == "Test (held-out)") & (tp["Date"] >= max(start_date, test_start))]
    t_test_g = t_test.groupby("Date", as_index=False)["Predicted_Cases"].sum().sort_values("Date")

    f_g = fc.groupby("Date", as_index=False)[["Predicted_Cases", "Lower_Bound", "Upper_Bound"]].sum().sort_values("Date")
    f_g = f_g[f_g["Date"] >= start_date]

    fig = go.Figure()

    # Forecast horizon shading
    fc_start = last_obs_date + pd.DateOffset(months=1)
    fig.add_vrect(
        x0=fc_start,
        x1=pd.Timestamp("2026-01-05"),
        fillcolor="rgba(15, 118, 110, 0.07)",
        line_width=0,
        layer="below",
    )

    # Rainfall bars on right axis (only observed)
    fig.add_trace(
        go.Bar(
            x=o["Date"],
            y=o["Rain"],
            name="Mean district rainfall (mm)",
            yaxis="y2",
            marker=dict(color="rgba(96, 165, 250, 0.28)", line=dict(width=0)),
            hovertemplate="%{x|%b %Y}<br>Rainfall: %{y:.1f} mm<extra></extra>",
        )
    )

    # Actual cases
    fig.add_trace(
        go.Scatter(
            x=o["Date"],
            y=o["Cases"],
            mode="lines+markers",
            name="Actual cases (observed)",
            line=dict(color=NAVY, width=2.6),
            marker=dict(size=5, color=NAVY),
            hovertemplate="%{x|%b %Y}<br>Actual cases: %{y:,.0f}<extra></extra>",
            zorder=5,
        )
    )

    # XGBoost held-out test predictions
    if not t_test_g.empty:
        fig.add_trace(
            go.Scatter(
                x=t_test_g["Date"],
                y=t_test_g["Predicted_Cases"],
                mode="lines",
                name="XGBoost test prediction (held-out)",
                line=dict(color="#14b8a6", width=1.8, dash="dot"),
                hovertemplate="%{x|%b %Y}<br>XGBoost test pred: %{y:,.0f}<extra></extra>",
                zorder=4,
            )
        )

    # Recursive XGBoost forecast (connect from last observed month for continuity)
    if not f_g.empty:
        fx = list(f_g["Date"])
        fy = list(f_g["Predicted_Cases"])
        last_obs_row = o[o["Date"] == last_obs_date]
        if not last_obs_row.empty:
            fx = [last_obs_date] + fx
            fy = [float(last_obs_row["Cases"].iloc[0])] + fy

        fig.add_trace(
            go.Scatter(
                x=fx,
                y=fy,
                mode="lines+markers",
                name="XGBoost forecast",
                line=dict(color=TEAL, width=2.8, dash="dash"),
                marker=dict(size=5, color=TEAL, symbol="square"),
                hovertemplate="%{x|%b %Y}<br>XGBoost forecast: %{y:,.0f}<extra></extra>",
                zorder=6,
            )
        )

    fig.add_annotation(
        x=pd.Timestamp("2025-07-01"),
        y=1.03,
        yref="paper",
        text="XGBoost Forecast Horizon (Sep 2024 – Dec 2025)",
        showarrow=False,
        font=dict(size=11, color=TEAL, family="Inter, sans-serif"),
    )

    fig.update_layout(
        height=410,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=NAVY),
        ),
        xaxis=dict(
            showgrid=False, tickformat="%b '%y", dtick="M3",
            range=[start_date - pd.DateOffset(days=15), pd.Timestamp("2026-01-05")],
            tickfont=dict(color=MUTED, size=11),
            linecolor=BORDER,
        ),
        yaxis=dict(
            title=dict(text="Cases", font=dict(size=12, color=NAVY)),
            rangemode="tozero", gridcolor="#e8efed", zeroline=False,
            tickformat="~s", tickfont=dict(color=NAVY, size=11),
        ),
        yaxis2=dict(
            title=dict(text="Rainfall (mm)", font=dict(size=12, color=RAIN_BLUE)),
            overlaying="y", side="right", rangemode="tozero",
            range=[0, max(400.0, float(o["Rain"].max()) * 2.2)],
            showgrid=False, tickfont=dict(color=RAIN_BLUE, size=10),
        ),
        barmode="overlay",
        font=dict(family="Inter, Segoe UI, sans-serif"),
    )
    return fig


def make_seasonality_fig(art: dict, res: dict, overlay_2025: bool = True) -> go.Figure:
    year = res["year"]
    months = res["months"]
    fc = art["forecast"]
    obs = art["obs"]
    tp = art["timeline_pred"]

    # Monthly statewide cases & mean max temp for the selected year/months
    if year == 2025 or res["is_pure_forecast"]:
        sub_fc = fc[(fc["Year"] == year) & (fc["Month"].isin(months))]
        m_grp = sub_fc.groupby("Month").agg(Cases=("Predicted_Cases", "sum"), TMax=("Max_Temp_Clim", "mean"))
    else:
        u = res["unified"]
        m_grp = (
            u.groupby(u["Date"].dt.month)
            .agg(Cases=("Cases_Val", "sum"), TMax=("TMax_Val", "mean"))
            .sort_index()
        )

    present_m = sorted(m_grp.index.tolist())
    labels = [MONTH_NAMES[m - 1] for m in present_m]
    cases_y = [float(m_grp.loc[m, "Cases"]) for m in present_m]
    tmax_y = [float(m_grp.loc[m, "TMax"]) for m in present_m]

    bar_colors = [TEAL if not (year == 2024 and m > 8) and year != 2025 else "#5eead4" for m in present_m]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=cases_y,
            name=f"{year} monthly cases" + (" (XGBoost)" if res["is_pure_forecast"] else ""),
            marker=dict(color=bar_colors, line=dict(width=0)),
            hovertemplate="%{x}<br>Cases: %{y:,.0f}<extra></extra>",
            yaxis="y",
        )
    )

    if overlay_2025 and year != 2025:
        f25 = fc[fc["Year"] == 2025].groupby("Month")["Predicted_Cases"].sum()
        f25_y = [float(f25.loc[m]) if m in f25.index else None for m in present_m]
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=f25_y,
                mode="lines+markers",
                name="2025 XGBoost forecast",
                line=dict(color=TEAL_DARK, width=2, dash="dash"),
                marker=dict(size=5, symbol="square"),
                yaxis="y",
                hovertemplate="%{x} 2025 XGB: %{y:,.0f}<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=labels,
            y=tmax_y,
            mode="lines+markers",
            name="Mean max temp (°C)",
            line=dict(color=AMBER, width=2.5),
            marker=dict(size=6, color=AMBER),
            yaxis="y2",
            hovertemplate="%{x}<br>Max temp: %{y:.1f}°C<extra></extra>",
        )
    )

    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=10.5, color=NAVY),
        ),
        xaxis=dict(showgrid=False, tickfont=dict(color=NAVY, size=11)),
        yaxis=dict(
            title=dict(text="Cases", font=dict(size=11, color=NAVY)),
            rangemode="tozero", gridcolor="#e8efed", tickformat="~s",
            tickfont=dict(color=NAVY, size=10),
        ),
        yaxis2=dict(
            title=dict(text="Max temp (°C)", font=dict(size=11, color="#b45309")),
            overlaying="y", side="right", range=[20, 40],
            showgrid=False, tickfont=dict(color="#b45309", size=10),
        ),
        font=dict(family="Inter, Segoe UI, sans-serif"),
    )
    return fig


def make_actual_vs_pred_figure(
    art: dict,
    district: str | None = None,
    mode: str = "test",
) -> go.Figure:
    """Actual vs XGBoost predicted monthly totals.

    mode:
      'test'      -> held-out test window Mar 2023 - Aug 2024
      'full'      -> full train (Apr 2017) -> test -> recursive forecast through Dec 2025
      'forecast'  -> Sep 2024 - Dec 2025 recursive forecast + 2023/2024 reference
    """
    obs = art["obs"]
    tp = art["timeline_pred"]
    fc = art["forecast"]
    split_date = art["split_date"]
    last_obs = art["last_observed_date"]
    test_start = art["test_start"]

    tr_csv = art["test_results"]
    if district and district != "ALL":
        o = obs[obs["District"] == district].groupby("Date")["Dengue_Cases"].sum()
        o_test_csv = tr_csv[tr_csv["District"] == district].groupby("Date")["Actual_Cases"].sum().sort_index()
        p = tp[tp["District"] == district].groupby("Date")["Predicted_Cases"].sum()
        f = fc[fc["District"] == district].groupby("Date")[["Predicted_Cases", "Lower_Bound", "Upper_Bound"]].sum()
    else:
        o = obs.groupby("Date")["Dengue_Cases"].sum()
        o_test_csv = tr_csv.groupby("Date")["Actual_Cases"].sum().sort_index()
        p = tp.groupby("Date")["Predicted_Cases"].sum()
        f = fc.groupby("Date")[["Predicted_Cases", "Lower_Bound", "Upper_Bound"]].sum()

    fig = go.Figure()

    if mode == "full":
        x0, x1 = p.index.min() - pd.DateOffset(days=15), pd.Timestamp("2026-01-10")
        # Shaded regions for test and forecast horizons
        fig.add_vrect(
            x0=test_start - pd.DateOffset(days=15), x1=last_obs + pd.DateOffset(days=15),
            fillcolor="rgba(59, 130, 246, 0.06)", line_width=0, layer="below",
        )
        fig.add_vrect(
            x0=last_obs + pd.DateOffset(months=1), x1=x1,
            fillcolor="rgba(15, 118, 110, 0.08)", line_width=0, layer="below",
        )
        # Uncertainty band on forecast
        fig.add_trace(
            go.Scatter(
                x=list(f.index) + list(f.index[::-1]),
                y=list(f["Upper_Bound"]) + list(f["Lower_Bound"][::-1]),
                fill="toself", fillcolor="rgba(15,118,110,0.12)",
                line=dict(color="rgba(0,0,0,0)"), name="XGBoost P10–P90 range",
                hoverinfo="skip",
            )
        )
        o_all = pd.concat([o[o.index < test_start], o_test_csv]).sort_index()
        fig.add_trace(
            go.Scatter(
                x=o_all.index, y=o_all.values, mode="lines+markers", name="Actual cases (observed / test CSV)",
                line=dict(color=NAVY, width=2.4), marker=dict(size=4),
            )
        )
        p_train = p[p.index < split_date]
        p_test = p[p.index >= test_start]
        fig.add_trace(
            go.Scatter(
                x=p_train.index, y=p_train.values, mode="lines", name="XGBoost (train period fit)",
                line=dict(color="#94a3b8", width=1.6, dash="dot"),
            )
        )
        # Test + forecast continuous predicted line
        pred_all_x = list(p_test.index) + [d for d in f.index]
        pred_all_y = list(p_test.values) + list(f["Predicted_Cases"].values)
        fig.add_trace(
            go.Scatter(
                x=pred_all_x, y=pred_all_y, mode="lines+markers",
                name="XGBoost predicted (test + forecast)",
                line=dict(color=TEAL, width=2.6),
                marker=dict(size=4, color=TEAL),
            )
        )
        fig.update_xaxes(range=[x0, x1])
    else:
        # Test window (optionally extended into forecast) - Actual & Predicted both from test CSV
        p_test = p[(p.index >= test_start) & (p.index <= last_obs)]
        o_test = o_test_csv[(o_test_csv.index >= test_start) & (o_test_csv.index <= last_obs)]

        x_start = test_start - pd.DateOffset(days=15)
        x_end = last_obs + pd.DateOffset(days=15)
        if mode == "forecast":
            x_end = pd.Timestamp("2026-01-10")
            fig.add_vrect(
                x0=last_obs + pd.DateOffset(months=1), x1=x_end,
                fillcolor="rgba(15, 118, 110, 0.08)", line_width=0, layer="below",
            )

        fig.add_trace(
            go.Scatter(
                x=o_test.index, y=o_test.values, mode="lines+markers",
                name="Actual cases (held-out test)", line=dict(color=NAVY, width=3),
                marker=dict(size=6, color=NAVY),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=p_test.index, y=p_test.values, mode="lines+markers",
                name="XGBoost predicted (test)", line=dict(color="#d97706", width=2.5, dash="dash"),
                marker=dict(size=5, symbol="square", color="#d97706"),
            )
        )
        if mode == "forecast":
            f_x = list(f.index)
            f_y = list(f["Predicted_Cases"].values)
            lo_y = list(f["Lower_Bound"].values)
            hi_y = list(f["Upper_Bound"].values)
            fig.add_trace(
                go.Scatter(
                    x=f_x + f_x[::-1], y=hi_y + lo_y[::-1], fill="toself",
                    fillcolor="rgba(15,118,110,0.12)", line=dict(color="rgba(0,0,0,0)"),
                    name="XGBoost P10–P90 range", hoverinfo="skip",
                )
            )
            # Bridge from Aug 2024 for visual continuity
            if last_obs in o_test.index:
                f_x_conn = [last_obs] + f_x
                f_y_conn = [float(o_test.loc[last_obs])] + f_y
            else:
                f_x_conn, f_y_conn = f_x, f_y
            fig.add_trace(
                go.Scatter(
                    x=f_x_conn, y=f_y_conn, mode="lines+markers",
                    name="XGBoost forecast (Sep '24 – Dec '25)",
                    line=dict(color=TEAL, width=2.8), marker=dict(size=5, color=TEAL),
                )
            )

        fig.update_xaxes(range=[x_start, x_end])

    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=NAVY),
        ),
        xaxis=dict(showgrid=False, tickformat="%b '%y", tickfont=dict(color=MUTED, size=11), linecolor=BORDER),
        yaxis=dict(
            title=dict(text="Monthly dengue cases", font=dict(size=12, color=NAVY)),
            rangemode="tozero", gridcolor="#e8efed", tickformat="~s",
            tickfont=dict(color=NAVY, size=11),
        ),
        font=dict(family="Inter, Segoe UI, sans-serif"),
    )
    return fig
