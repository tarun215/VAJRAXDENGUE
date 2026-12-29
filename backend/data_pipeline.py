"""
Data preparation and XGBoost modelling for the Karnataka Dengue Dashboard.

All case counts, rainfall, temperatures, model predictions and risk scores come
strictly from the repository dataset:
    ka-dengue-rainfall-temperature-monthly-2017-2024.csv

Only XGBoost models (gradient-boosted trees) are used for predictions.
GeoJSON polygons are used purely as static cartographic outlines on the map.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

# Cap OpenMP threads so containers with small CPU quotas never oversubscribe the host CPU,
# and so multi-threaded histogram reduction order stays identical across machines.
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from xgboost import XGBRegressor

BACKEND_DIR = Path(__file__).resolve().parent
REPO_DIR = BACKEND_DIR.parent
FRONTEND_DIR = REPO_DIR / "frontend"
DATA_DIR = FRONTEND_DIR / "data"
SOURCE_CSV = REPO_DIR / "ka-dengue-rainfall-temperature-monthly-2017-2024.csv"
GEOJSON_PATH = DATA_DIR / "karnataka_districts.geojson"
CENTROIDS_PATH = DATA_DIR / "district_centroids.json"
CACHE_DIR = Path(os.environ.get("DENGUE_CACHE_DIR", BACKEND_DIR / "cache"))
PRECOMPUTED_DIR = BACKEND_DIR / "precomputed"

TARGET_YEAR = 2025
LAST_OBSERVED_MONTH = pd.Timestamp("2024-08-01")

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]
MONTH_FULL_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

FEATURE_COLS = [
    "District",
    "Month_Sin",
    "Month_Cos",
    "Cases_Lag1",
    "Cases_Lag2",
    "Cases_Lag3",
    "Rainfall_Lag1",
    "Min_Temp_Lag1",
    "Max_Temp_Lag1",
]

# Exact XGBoost configuration from xgboost.ipynb (cell 8 - 2025 forecast pipeline)
XGB_PARAMS = dict(
    objective="count:poisson",
    n_estimators=700,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=5,
    random_state=42,
    n_jobs=2,
    device="cpu",
)

FEATURE_LABELS = {
    "Month_Sin": "Month seasonality (sin)",
    "Month_Cos": "Month seasonality (cos)",
    "Cases_Lag1": "Cases lag 1 month",
    "Cases_Lag2": "Cases lag 2 months",
    "Cases_Lag3": "Cases lag 3 months",
    "Rainfall_Lag1": "Rainfall lag 1 month",
    "Min_Temp_Lag1": "Min temp lag 1 month",
    "Max_Temp_Lag1": "Max temp lag 1 month",
}

# GeoJSON property name (2011 Census boundaries) -> dataset district name
GEOJSON_TO_DATASET = {
    "DAVANAGERE": "DAVANGERE",
}
DATASET_TO_GEOJSON = {
    "DAVANGERE": "Davanagere",
}

# Hand-tuned small label offsets (lon, lat) and text positions so labels do not overlap.
LABEL_PLACEMENT = {
    "BENGALURU URBAN": (0.05, -0.20, "top center"),
    "BENGALURU RURAL": (0.12, 0.06, "bottom left"),
    "RAMANAGARA": (-0.10, -0.14, "top right"),
    "CHIKKABALLAPURA": (0.16, 0.10, "bottom left"),
    "KOLAR": (0.10, -0.08, "middle right"),
    "MANDYA": (-0.05, 0.02, "middle left"),
    "MYSURU": (-0.12, -0.10, "top center"),
    "CHAMARAJANAGARA": (0.05, -0.10, "top center"),
    "KODAGU": (-0.10, -0.04, "middle right"),
    "HASSAN": (-0.05, 0.04, "bottom center"),
    "TUMAKURU": (0.08, 0.0, "middle left"),
    "BELAGAVI": (-0.06, 0.06, "bottom center"),
    "DHARWAD": (-0.12, -0.10, "top right"),
    "GADAG": (0.10, 0.06, "bottom left"),
    "HAVERI": (-0.06, 0.0, "middle right"),
    "KOPPAL": (0.06, -0.10, "top center"),
    "BAGALKOTE": (0.0, 0.06, "bottom center"),
    "VIJAYAPURA": (0.0, 0.06, "bottom center"),
    "DAVANGERE": (0.0, -0.12, "top center"),
    "CHITRADURGA": (0.06, 0.05, "bottom left"),
    "SHIVAMOGGA": (-0.08, -0.06, "middle right"),
    "UDUPI": (-0.04, 0.06, "bottom center"),
    "CHIKKAMAGALURU": (0.02, -0.06, "top center"),
    "DAKSHINA KANNADA": (-0.04, -0.06, "top center"),
    "UTTARA KANNADA": (0.0, 0.05, "bottom center"),
    "KALABURAGI": (0.0, 0.06, "bottom center"),
    "BIDAR": (0.0, 0.06, "bottom center"),
    "YADGIR": (0.08, 0.02, "middle left"),
    "RAICHUR": (0.10, -0.04, "middle left"),
    "BALLARI": (0.14, -0.02, "middle left"),
    "VIJAYANAGAR": (0.0, -0.12, "top center"),
}

SHORT_NAMES = {
    "BENGALURU URBAN": "Bengaluru U.",
    "BENGALURU RURAL": "Bengaluru R.",
    "DAKSHINA KANNADA": "Dakshina K.",
    "UTTARA KANNADA": "Uttara K.",
    "CHAMARAJANAGARA": "Chamaraj.",
    "CHIKKABALLAPURA": "Chikkaball.",
    "CHIKKAMAGALURU": "Chikkamag.",
}

RISK_COLORS = {
    "Low": "#16a34a",
    "Medium": "#d97706",
    "High": "#dc2626",
}
RISK_BG = {
    "Low": "#dcfce7",
    "Medium": "#fef3c7",
    "High": "#fee2e2",
}
RISK_PASTEL = {
    "Low": "#d1fae5",
    "Medium": "#fef3c7",
    "High": "#fecaca",
}


def title_name(district: str) -> str:
    special = {
        "BENGALURU URBAN": "Bengaluru Urban",
        "BENGALURU RURAL": "Bengaluru Rural",
        "VIJAYANAGAR": "Vijayanagar",
        "DAVANGERE": "Davangere",
        "CHAMARAJANAGARA": "Chamarajanagara",
    }
    if district in special:
        return special[district]
    return " ".join(w.capitalize() for w in district.split())


def risk_label(score: float | int) -> str:
    if score >= 60:
        return "High"
    if score >= 35:
        return "Medium"
    return "Low"


def compute_risk_scores(
    cases: pd.Series,
    rain_total: pd.Series,
    tmax_mean: pd.Series,
    n_months: float | pd.Series,
    case_cap: float,
) -> pd.Series:
    """
    Composite 0-100 dengue risk index built strictly from dataset fields:
      - Case burden (45%): mean monthly district cases relative to the dataset's
        90th-percentile district-month case count (case_cap), capped at 1
      - Rainfall suitability (40%): mean monthly rainfall capped at 150 mm/month
      - Temperature suitability (15%): Gaussian suitability centred at 29 C mean max temp
    Thresholds: High >= 60, Medium 35-59, Low < 35.
    """
    n_m = np.maximum(np.asarray(n_months, dtype=float), 1.0)
    monthly_cases = np.asarray(cases, dtype=float) / n_m
    case_s = np.minimum(monthly_cases / max(float(case_cap), 1.0), 1.0)
    avg_rain = np.asarray(rain_total, dtype=float) / n_m
    rain_s = np.minimum(avg_rain / 150.0, 1.0)
    tm = np.nan_to_num(np.asarray(tmax_mean, dtype=float), nan=30.0)
    temp_s = np.exp(-0.5 * ((tm - 29.0) / 5.0) ** 2)
    score = np.round(100.0 * (0.45 * case_s + 0.40 * rain_s + 0.15 * temp_s))
    score = np.clip(score, 0, 100).astype(int)
    return pd.Series(score, index=cases.index if hasattr(cases, "index") else None)


def load_observed_monthly() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (observed district-months, complete model panel with flags)."""
    df = pd.read_csv(SOURCE_CSV, low_memory=False)
    df.columns = df.columns.str.strip()
    df = df.rename(
        columns={
            "metadata.recordDate": "Date",
            "location.admin2.name": "District",
            "daily.positive.total": "Dengue_Cases",
            "Rainfall (MM)": "Rainfall",
        }
    )
    df["Date"] = (
        pd.to_datetime(df["Date"], errors="coerce", utc=True)
        .dt.tz_localize(None)
        .dt.to_period("M")
        .dt.to_timestamp()
    )
    df["District"] = df["District"].astype(str).str.strip().str.upper()

    num_cols = [
        "Dengue_Cases", "Rainfall", "Min_Temp", "Max_Temp",
        "daily.suspected", "daily.tested", "daily.deaths",
        "daily.positive.igm", "daily.positive.ns1",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Date", "District", "Dengue_Cases"]).copy()
    df = df[df["Dengue_Cases"] >= 0]

    monthly = (
        df.groupby(["District", "Date"], as_index=False)
        .agg(
            {
                "Dengue_Cases": "sum",
                "Rainfall": "sum",
                "Min_Temp": "mean",
                "Max_Temp": "mean",
                "daily.suspected": "sum",
                "daily.tested": "sum",
                "daily.deaths": "sum",
                "daily.positive.igm": "sum",
                "daily.positive.ns1": "sum",
            }
        )
        .rename(
            columns={
                "daily.suspected": "Suspected",
                "daily.tested": "Tested",
                "daily.deaths": "Deaths",
                "daily.positive.igm": "IgM",
                "daily.positive.ns1": "NS1",
            }
        )
        .sort_values(["District", "Date"])
        .reset_index(drop=True)
    )
    monthly["Year"] = monthly["Date"].dt.year
    monthly["Month"] = monthly["Date"].dt.month

    # Complete regular monthly grid so lag-k features are exact calendar months
    districts = sorted(monthly["District"].unique().tolist())
    expected_months = pd.date_range(monthly["Date"].min(), monthly["Date"].max(), freq="MS")
    expected_index = pd.MultiIndex.from_product(
        [districts, expected_months], names=["District", "Date"]
    )
    full = (
        monthly.set_index(["District", "Date"])
        .reindex(expected_index)
        .reset_index()
        .sort_values(["District", "Date"])
        .reset_index(drop=True)
    )
    full["No_Original_Record"] = full["Dengue_Cases"].isna().astype(int)

    weather_cols = ["Rainfall", "Min_Temp", "Max_Temp"]
    full[weather_cols] = full.groupby("District")[weather_cols].transform(
        lambda x: x.ffill().bfill()
    )
    full["Year"] = full["Date"].dt.year
    full["Month"] = full["Date"].dt.month
    return monthly, full


def _engineer_features(full: pd.DataFrame, fill_missing_zero: bool) -> pd.DataFrame:
    m = full.copy()
    if fill_missing_zero:
        m["Dengue_Cases"] = m["Dengue_Cases"].fillna(0)

    weather_cols = ["Rainfall", "Min_Temp", "Max_Temp"]
    m["Month_Sin"] = np.sin(2 * np.pi * m["Month"] / 12)
    m["Month_Cos"] = np.cos(2 * np.pi * m["Month"] / 12)
    for lag in (1, 2, 3):
        m[f"Cases_Lag{lag}"] = m.groupby("District")["Dengue_Cases"].shift(lag)
    for col in weather_cols:
        m[f"{col}_Lag1"] = m.groupby("District")[col].shift(1)
    return m


def _load_geo_assets() -> dict:
    geojson = None
    if GEOJSON_PATH.exists():
        geojson = json.loads(GEOJSON_PATH.read_text(encoding="utf-8"))
    centroids = {}
    if CENTROIDS_PATH.exists():
        centroids = json.loads(CENTROIDS_PATH.read_text(encoding="utf-8"))

    # Point location for Vijayanagar (not in 2011 boundary polygons) - west of Ballari centroid
    if "Ballari" in centroids:
        bx, by = centroids["Ballari"]
        centroids["__VIJAYANAGAR__"] = [round(bx - 0.25, 4), round(by + 0.10, 4)]

    label_meta = {}
    for district in centroids:
        if district.startswith("__"):
            ds_name = district.strip("_")
            geo_name = None
        else:
            ds_name = GEOJSON_TO_DATASET.get(district.upper(), district.upper())
            geo_name = district
        dx, dy, pos = LABEL_PLACEMENT.get(ds_name, (0.0, 0.05, "bottom center"))
        label_meta[ds_name] = {
            "geo_name": geo_name,
            "lon": centroids[district][0] + dx,
            "lat": centroids[district][1] + dy,
            "marker_lon": centroids[district][0] if geo_name else centroids[district][0],
            "marker_lat": centroids[district][1],
            "textposition": pos,
            "short": SHORT_NAMES.get(ds_name, title_name(ds_name)),
        }
    return {"geojson": geojson, "label_meta": label_meta}


def _source_csv_sha256() -> str:
    return hashlib.sha256(SOURCE_CSV.read_bytes()).hexdigest()


def build_artifacts(fill_missing_zero: bool = True, force: bool = False) -> dict:
    """Train XGBoost models and compute all dashboard tables.

    Order of resolution when ``force=False``:
    1. Local disk cache (keyed by source CSV SHA-256).
    2. Bundled pre-trained XGBoost artifacts in ``backend/precomputed/`` (only if
       their embedded source CSV SHA-256 matches the current CSV byte-for-byte).
    3. Fresh XGBoost training on the repository CSV.
    ``force=True`` always trains XGBoost from scratch on the CSV.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stat = SOURCE_CSV.stat()
    csv_sha = _source_csv_sha256()
    tag_raw = f"{stat.st_size}:{csv_sha}:v6:{fill_missing_zero}"
    tag = hashlib.md5(tag_raw.encode()).hexdigest()[:12]
    cache_path = CACHE_DIR / f"artifacts_{tag}.pkl"

    if not force:
        if cache_path.exists():
            try:
                cached = pd.read_pickle(cache_path)
                if cached.get("dataset_sha256") == csv_sha and cached.get("fill_missing_zero") == fill_missing_zero:
                    return cached
            except Exception:
                pass

        pre_name = "artifacts_zero.pkl" if fill_missing_zero else "artifacts_nonzero.pkl"
        pre_path = PRECOMPUTED_DIR / pre_name
        if pre_path.exists():
            try:
                pre = pd.read_pickle(pre_path)
                if pre.get("dataset_sha256") == csv_sha and pre.get("fill_missing_zero") == fill_missing_zero:
                    return pre
            except Exception:
                pass

    obs, full = load_observed_monthly()
    m = _engineer_features(full, fill_missing_zero=fill_missing_zero)

    model_data = m.dropna(subset=FEATURE_COLS + ["Dengue_Cases"]).copy()
    model_data = model_data.sort_values(["District", "Date"]).reset_index(drop=True)

    unique_dates = sorted(model_data["Date"].unique())
    split_date = pd.Timestamp(unique_dates[int(len(unique_dates) * 0.80)])
    train_df = model_data[model_data["Date"] < split_date].copy()
    test_df = model_data[model_data["Date"] >= split_date].copy()

    X_train = pd.get_dummies(train_df[FEATURE_COLS], columns=["District"], dtype=int)
    X_test = (
        pd.get_dummies(test_df[FEATURE_COLS], columns=["District"], dtype=int)
        .reindex(columns=X_train.columns, fill_value=0)
    )
    y_train = train_df["Dengue_Cases"]
    y_test = test_df["Dengue_Cases"]

    eval_model = XGBRegressor(**XGB_PARAMS)
    eval_model.fit(X_train, y_train)
    test_preds_raw = np.maximum(eval_model.predict(X_test), 0.0)
    train_preds_raw = np.maximum(eval_model.predict(X_train), 0.0)

    # Fit-in-sample predictions for train period use the train-only model so the
    # evaluation timeline never leaks future test data.
    test_results = test_df[["District", "Date", "Year", "Month", "Dengue_Cases"]].copy()
    test_results = test_results.rename(columns={"Dengue_Cases": "Actual_Cases"})
    test_results["Predicted_Raw"] = test_preds_raw
    test_results["Predicted_Cases"] = np.rint(test_preds_raw).astype(int)
    test_results["Absolute_Error"] = (
        test_results["Actual_Cases"] - test_results["Predicted_Cases"]
    ).abs()
    test_results["Split"] = "Test (held-out)"

    train_results = train_df[["District", "Date", "Year", "Month", "Dengue_Cases"]].copy()
    train_results = train_results.rename(columns={"Dengue_Cases": "Actual_Cases"})
    train_results["Predicted_Raw"] = train_preds_raw
    train_results["Predicted_Cases"] = np.rint(train_preds_raw).astype(int)
    train_results["Absolute_Error"] = (
        train_results["Actual_Cases"] - train_results["Predicted_Cases"]
    ).abs()
    train_results["Split"] = "Train (in-sample)"

    timeline_pred = pd.concat([train_results, test_results], ignore_index=True)

    # Regression metrics (district-month level on held-out test set)
    mae = mean_absolute_error(y_test, test_preds_raw)
    rmse = float(np.sqrt(mean_squared_error(y_test, test_preds_raw)))
    r2 = r2_score(y_test, test_preds_raw)
    nonzero = y_test.to_numpy() > 0
    mape = float(
        np.mean(
            np.abs((y_test.to_numpy()[nonzero] - test_preds_raw[nonzero]) / y_test.to_numpy()[nonzero])
        )
        * 100
    )

    # Statewide monthly aggregated test metrics
    st_test = (
        test_results.groupby("Date", as_index=False)[["Actual_Cases", "Predicted_Raw"]]
        .sum()
        .rename(columns={"Predicted_Raw": "Predicted_Cases"})
        .sort_values("Date")
    )
    st_test["Predicted_Cases"] = st_test["Predicted_Cases"].round()
    st_mae = mean_absolute_error(st_test["Actual_Cases"], st_test["Predicted_Cases"])
    st_rmse = float(np.sqrt(mean_squared_error(st_test["Actual_Cases"], st_test["Predicted_Cases"])))
    st_r2 = r2_score(st_test["Actual_Cases"], st_test["Predicted_Cases"])

    # Classification at training 75th percentile threshold (as in repo notebooks)
    threshold = float(y_train.quantile(0.75))
    actual_cls = (y_test >= threshold).astype(int)
    pred_cls = (test_results["Predicted_Cases"] >= threshold).astype(int)
    cm = confusion_matrix(actual_cls, pred_cls, labels=[0, 1])
    cls_metrics = dict(
        threshold=threshold,
        accuracy=float(accuracy_score(actual_cls, pred_cls)),
        precision=float(precision_score(actual_cls, pred_cls, zero_division=0)),
        recall=float(recall_score(actual_cls, pred_cls, zero_division=0)),
        f1=float(f1_score(actual_cls, pred_cls, zero_division=0)),
        confusion_matrix=cm.tolist(),
    )

    # Final model fitted on all historical data -> recursive XGBoost forecast
    X_all = pd.get_dummies(model_data[FEATURE_COLS], columns=["District"], dtype=int)
    y_all = model_data["Dengue_Cases"]
    final_model = XGBRegressor(**XGB_PARAMS)
    final_model.fit(X_all, y_all)

    # Quantile XGBoost models for indicative P10-P90 forecast range
    q_params = dict(XGB_PARAMS)
    q_params.update(n_estimators=350, max_depth=4, objective="reg:quantileerror")
    q_low_model = XGBRegressor(**q_params, quantile_alpha=0.10)
    q_high_model = XGBRegressor(**q_params, quantile_alpha=0.90)
    q_low_model.fit(X_all, y_all)
    q_high_model.fit(X_all, y_all)

    # Historical weather climatology by district & calendar month (dataset only)
    weather_clim = (
        m.groupby(["District", "Month"])[["Rainfall", "Min_Temp", "Max_Temp"]]
        .mean()
        .sort_index()
    )
    weather_lookup = {
        (r.District, pd.Timestamp(r.Date)): (float(r.Rainfall), float(r.Min_Temp), float(r.Max_Temp))
        for r in m[["District", "Date", "Rainfall", "Min_Temp", "Max_Temp"]].itertuples(index=False)
    }

    districts = sorted(m["District"].unique().tolist())
    last_date = m["Date"].max()
    case_history = {}
    for d in districts:
        sub = m[m["District"] == d].sort_values("Date")
        case_history[d] = {
            pd.Timestamp(r.Date): (0.0 if pd.isna(r.Dengue_Cases) else float(r.Dengue_Cases))
            for r in sub.itertuples(index=False)
        }

    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        end=f"{TARGET_YEAR}-12-01",
        freq="MS",
    )

    fc_rows = []
    for target_date in future_dates:
        batch_rows = []
        meta_rows = []
        for d in districts:
            h = case_history[d]
            l1 = target_date - pd.DateOffset(months=1)
            l2 = target_date - pd.DateOffset(months=2)
            l3 = target_date - pd.DateOffset(months=3)
            cases_l1 = h[l1]
            cases_l2 = h[l2]
            cases_l3 = h[l3]

            if (d, l1) in weather_lookup:
                rain_l1, tmin_l1, tmax_l1 = weather_lookup[(d, l1)]
            else:
                w_prev = weather_clim.loc[(d, l1.month)]
                rain_l1, tmin_l1, tmax_l1 = (
                    float(w_prev["Rainfall"]),
                    float(w_prev["Min_Temp"]),
                    float(w_prev["Max_Temp"]),
                )

            month = int(target_date.month)
            w_target = weather_clim.loc[(d, month)]
            batch_rows.append(
                {
                    "District": d,
                    "Month_Sin": np.sin(2 * np.pi * month / 12),
                    "Month_Cos": np.cos(2 * np.pi * month / 12),
                    "Cases_Lag1": cases_l1,
                    "Cases_Lag2": cases_l2,
                    "Cases_Lag3": cases_l3,
                    "Rainfall_Lag1": rain_l1,
                    "Min_Temp_Lag1": tmin_l1,
                    "Max_Temp_Lag1": tmax_l1,
                }
            )
            meta_rows.append(
                {
                    "District": d,
                    "Date": target_date,
                    "Year": int(target_date.year),
                    "Month": month,
                    "Rainfall_Clim": float(w_target["Rainfall"]),
                    "Min_Temp_Clim": float(w_target["Min_Temp"]),
                    "Max_Temp_Clim": float(w_target["Max_Temp"]),
                }
            )

        batch_X = (
            pd.get_dummies(pd.DataFrame(batch_rows)[FEATURE_COLS], columns=["District"], dtype=int)
            .reindex(columns=X_all.columns, fill_value=0)
        )
        preds_f = np.maximum(final_model.predict(batch_X), 0.0)
        lo_f = np.maximum(q_low_model.predict(batch_X), 0.0)
        hi_f = np.maximum(q_high_model.predict(batch_X), 0.0)

        for i, d in enumerate(districts):
            raw_p = float(preds_f[i])
            case_history[d][target_date] = raw_p  # unrounded recursive state

            p_int = max(0, int(round(raw_p)))
            lo_int = max(0, int(round(min(lo_f[i], raw_p))))
            hi_int = max(p_int, int(round(max(hi_f[i], raw_p))))

            row = meta_rows[i]
            row["Predicted_Raw"] = raw_p
            row["Predicted_Cases"] = p_int
            row["Lower_Bound"] = lo_int
            row["Upper_Bound"] = hi_int
            fc_rows.append(row)

    forecast = pd.DataFrame(fc_rows)

    # Risk labels for forecast months using predicted cases + climatological weather
    case_cap = float(obs["Dengue_Cases"].quantile(0.90))
    forecast["Risk_Score"] = compute_risk_scores(
        forecast["Predicted_Cases"],
        forecast["Rainfall_Clim"],
        forecast["Max_Temp_Clim"],
        1.0,
        case_cap,
    ).to_numpy()
    forecast["Risk"] = forecast["Risk_Score"].map(risk_label)

    # Feature importance
    raw_imp = pd.Series(eval_model.feature_importances_, index=X_train.columns)
    pretty_imp = []
    for name in raw_imp.index:
        if name.startswith("District_"):
            d = name.replace("District_", "", 1)
            pretty_imp.append(f"District: {title_name(d)}")
        else:
            pretty_imp.append(FEATURE_LABELS.get(name, name))
    feat_imp = pd.DataFrame(
        {"Raw_Feature": raw_imp.index, "Feature": pretty_imp, "Importance": raw_imp.values}
    ).sort_values("Importance", ascending=False).reset_index(drop=True)

    # Per-district test performance
    per_district = []
    for d, grp in test_results.groupby("District"):
        d_mae = mean_absolute_error(grp["Actual_Cases"], grp["Predicted_Raw"])
        d_r2 = r2_score(grp["Actual_Cases"], grp["Predicted_Raw"]) if grp["Actual_Cases"].nunique() > 1 else np.nan
        per_district.append(
            {
                "District": d,
                "District_Name": title_name(d),
                "MAE": float(d_mae),
                "RMSE": float(np.sqrt(mean_squared_error(grp["Actual_Cases"], grp["Predicted_Raw"]))),
                "R2": float(d_r2) if pd.notna(d_r2) else np.nan,
                "Actual_Total": float(grp["Actual_Cases"].sum()),
                "Predicted_Total": float(grp["Predicted_Cases"].sum()),
            }
        )
    per_district_df = pd.DataFrame(per_district).sort_values("MAE")

    geo_assets = _load_geo_assets()

    artifacts = {
        "obs": obs,
        "model_monthly": m,
        "model_data": model_data,
        "timeline_pred": timeline_pred,
        "test_results": test_results,
        "statewide_test": st_test,
        "forecast": forecast,
        "weather_clim": weather_clim.reset_index(),
        "districts": districts,
        "last_observed_date": last_date,
        "split_date": split_date,
        "train_start": train_df["Date"].min(),
        "train_end": train_df["Date"].max(),
        "test_start": test_df["Date"].min(),
        "test_end": test_df["Date"].max(),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_missing_district_months": int(m["No_Original_Record"].sum()),
        "fill_missing_zero": bool(fill_missing_zero),
        "case_cap": case_cap,
        "metrics": {
            "mae": float(mae),
            "rmse": rmse,
            "r2": float(r2),
            "mape": mape,
            "statewide_mae": float(st_mae),
            "statewide_rmse": st_rmse,
            "statewide_r2": float(st_r2),
        },
        "cls_metrics": cls_metrics,
        "feature_importance": feat_imp,
        "per_district_metrics": per_district_df,
        "params": XGB_PARAMS,
        "dataset_sha256": csv_sha,
        "features": FEATURE_COLS,
        "geojson": geo_assets["geojson"],
        "label_meta": geo_assets["label_meta"],
        "source_file": SOURCE_CSV.name,
    }

    # Clean older cache files for same config
    for old in CACHE_DIR.glob("artifacts_*.pkl"):
        if old != cache_path:
            try:
                old.unlink()
            except OSError:
                pass

    pd.to_pickle(artifacts, cache_path)
    return artifacts


if __name__ == "__main__":
    art = build_artifacts(force=True)
    print("Dataset:", art["source_file"])
    print("Observed rows:", len(art["obs"]), "| Districts:", len(art["districts"]))
    print("Train:", art["train_start"].date(), "to", art["train_end"].date(), "rows:", art["n_train"])
    print("Test:", art["test_start"].date(), "to", art["test_end"].date(), "rows:", art["n_test"])
    print("Test metrics:", {k: round(v, 4) for k, v in art["metrics"].items()})
    print("Classification metrics:", art["cls_metrics"])
    f25 = art["forecast"][art["forecast"]["Year"] == 2025]
    print("2025 monthly statewide XGBoost forecast:")
    print(f25.groupby("Month")["Predicted_Cases"].sum().to_string())
    print("2025 annual XGBoost total:", int(f25["Predicted_Cases"].sum()))
