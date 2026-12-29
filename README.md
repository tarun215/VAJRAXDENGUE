# VAJRAXDENGUE — Karnataka Dengue Surveillance & XGBoost Forecasting Dashboard

Interactive **Streamlit + Plotly + XGBoost** dashboard for Karnataka district-level dengue surveillance (2017 – Aug 2024), district risk levels, and XGBoost prediction of 2025.

- **Attached-dataset values only:** All observed dengue case counts, district case totals, and risk levels come strictly from the attached daily dataset `ka-dengue-rainfall-merged-sorted-2017-2024.csv` (copied byte-for-byte into this repository from the attached `C:\cs174` folder). Previous monthly case values are **removed**.
- **XGBoost-only predictions:** Every prediction and forecast shown is XGBoost (`count:poisson` point models + XGBoost `reg:quantileerror` range models). No Random Forest or seasonal model predictions are displayed.
- **Live public app:** **https://vajraxdengue.streamlit.app**

---

## Project structure

```text
VAJRAXDENGUE/
├── frontend/                              # Streamlit UI layer
│   ├── .streamlit/config.toml             # Theme (teal/white light theme) & server settings
│   ├── data/
│   │   ├── karnataka_districts.geojson     # District polygons (2011 Census outlines — geometry only)
│   │   ├── district_centroids.json         # District centroid coordinates
│   │   ├── Actual_vs_Predicted_Dengue_XGBoost.png           # Main figure, plotted 1:1 from attached test CSV
│   │   └── Actual_vs_Predicted_Dengue_XGBoost_original.png  # Untouched original notebook PNG attachment
│   ├── app.py                             # Main Streamlit app (3 tabs, filters, District pick)
│   └── ui_helpers.py                      # Plotly chart builders & HTML KPI/card helpers
│
├── backend/
│   ├── data_pipeline.py                   # CSV loading, XGBoost models, attached CSV integration, caching
│   ├── render_test_png.py                 # Renders Actual vs Predicted PNG with exact notebook cell-9 code
│   └── precomputed/                       # Bundled pre-trained artifacts (content-fingerprint verified)
│
├── ka-dengue-rainfall-merged-sorted-2017-2024.csv       # Attached daily dataset (observed case source)
├── XGBoost_Test_Predictions.csv                         # Attached held-out test CSV (Date Mar 2023 – Aug 2024)
├── Karnataka_Dengue_2025_XGBoost_Forecast.csv           # Attached 2025 district-month XGBoost forecast (372 rows)
├── Karnataka_Dengue_2025_Statewide_Summary.csv          # Attached 2025 statewide monthly XGBoost summary (12 rows)
├── Actual_vs_Predicted_Dengue_XGBoost.png               # Original attached PNG (untouched)
│
├── ka-dengue-rainfall-monthly-2017-2024.csv             # Monthly rainfall covariate ONLY (no cases read)
├── ka-dengue-rainfall-temperature-monthly-2017-2024.csv # Min_Temp / Max_Temp covariates ONLY (no cases read)
├── xgboost.ipynb                                        # Source notebook (cell 8 model, cell 9 PNG, cell 11 threshold)
├── requirements.txt                                     # Pinned Python dependencies
├── run_dashboard.bat                                    # One-click Windows launcher
└── README.md
```

---

## Quick start

### Option 1 — One-click (Windows)
Double-click **`run_dashboard.bat`** in the repository root.

### Option 2 — Command line
```bash
pip install -r requirements.txt
python -m streamlit run frontend/app.py
```
Open **http://localhost:8501** in your browser.

> By default, artifacts load in **~0.1 s** from `backend/precomputed/` (or `backend/cache/`). Integrity is checked with a **content fingerprint** (SHA-256 over parsed pandas tables — invariant to CRLF/LF line-ending changes between Windows and Linux checkouts) covering the attached daily case dataset, the weather-only covariate columns, and the three attached XGBoost CSVs. Click **Re-train XGBoost from dataset** in the sidebar to train live auxiliary models once (subsequent widget interactions reuse the cache via `cache_nonce`).

### Verify the backend pipeline directly
```bash
python backend/data_pipeline.py
python backend/render_test_png.py   # regenerate the CSV-matched Actual vs Predicted PNG
```

---

## Data & model provenance

| Item | Source / Detail |
|---|---|
| **Observed dengue cases (2017 – Aug 2024)** | **`ka-dengue-rainfall-merged-sorted-2017-2024.csv`** (75,794 daily rows; 31 districts). Monthly district cases = **sum of `daily.positive.total`** across all daily report records in that district-month → **2,714 observed district-months, 87,270 total cases**. 138 district-months absent from the daily file are omitted from observed period sums (optional `0` fill only for live auxiliary models). |
| Rainfall & temperature covariates (weather only) | The attached daily CSV has **no temperature columns** and `Rainfall (MM)` is populated on only 27,968 of 75,794 rows (90 of 92 months missing entirely for Bagalkote and Chamarajanagara). Therefore monthly `Rainfall` comes from `ka-dengue-rainfall-monthly-2017-2024.csv` and `Min_Temp`/`Max_Temp` from `ka-dengue-rainfall-temperature-monthly-2017-2024.csv`. **Only weather columns are read from those two files — zero case values.** |
| **Held-out Actual vs XGBoost Predicted** | **`XGBoost_Test_Predictions.csv`** (attached CSV, repo root, `Date` column: **Mar 2023 – Aug 2024**, 558 district-months = 31 × 18). `Actual_Cases`, `Predicted_Cases`, and all test metrics / per-district MAE / confusion matrix are computed verbatim from this file. |
| **2025 XGBoost predicted cases** | **`Karnataka_Dengue_2025_XGBoost_Forecast.csv`** (372 district-months, Jan–Dec 2025), cross-checked month-by-month against **`Karnataka_Dengue_2025_Statewide_Summary.csv`** (all 12 monthly totals match exactly; annual total **8,968**). |
| Sep–Dec 2024 bridge | Live XGBoost (`count:poisson`) recursive predictions (used only where observations end in Aug 2024) |
| P10–P90 uncertainty band | Live XGBoost `reg:quantileerror` (α = 0.10 / 0.90) scaled proportionally around the attached CSV 2025 point forecasts (indicative range, not a confidence interval) |
| Live auxiliary XGBoost | `objective="count:poisson"`, 700 trees, depth 5, lr 0.03 — same config as `xgboost.ipynb` cell 8. Used for feature importance, Sep–Dec 2024 bridge, and quantile band shape. |
| Risk score | `round(100 * (0.45*cases_scaled + 0.40*rain_scaled + 0.15*temp_scaled))` where `cases_scaled` uses monthly case totals from the attached daily CSV relative to observed district-month P90 (`case_cap` = 59.7). High ≥ 60, Medium 35–59, Low < 35. |
| Map outlines | Bundled GeoJSON (geometry only — no external data values, no text labels on polygons). Vijayanagar is shown as a point marker because it postdates the 2011 boundary set. |

### Important boundaries & reconciliation notes

1. **2025 has no actuals, and the test CSV is Mar 2023 – Aug 2024.**
   - Observed records stop in **August 2024**. Every 2025 value on the dashboard is an **XGBoost forecast** from the attached 2025 CSVs, never an observed actual.
   - `XGBoost_Test_Predictions.csv` covers the **held-out test window Mar 2023 – Aug 2024** (not calendar 2025). This is stated explicitly in the UI banners and captions.
2. **Observed sums vs test CSV `Actual_Cases` (3 district-months differ slightly).**
   - Six district-months absent from the daily dataset appear in `XGBoost_Test_Predictions.csv` with `Actual_Cases = 0` (Bengaluru Rural May–Jul 2024; Yadgir May, Jun, Aug 2024) and are used as `0` in held-out test metrics and charts.
   - Three district-months in **July 2023** have higher sums of raw daily `daily.positive.total` rows than the test CSV `Actual_Cases`:
     - `BAGALKOTE` 2023-07: daily sum **8** vs test CSV **5**
     - `RAMANAGARA` 2023-07: daily sum **6** vs test CSV **4**
     - `SHIVAMOGGA` 2023-07: daily sum **29** vs test CSV **24**
   - Therefore:
     - **Observed KPIs, maps, district tables, and risk levels** use the attached daily dataset sums (**2023 = 15,388**; July 2023 statewide = 2,140).
     - **Held-out test metrics, per-district test error tables, the held-out Actual vs Predicted lines, and the CSV-matched PNG** use `XGBoost_Test_Predictions.csv` `Actual_Cases` verbatim (test sum = **27,538**; July 2023 statewide = **2,130**).
3. **Actual vs Predicted image (`st.image`).**
   - Pixel analysis of the attached PNG showed its **blue Actual line matches `XGBoost_Test_Predictions.csv` `Actual_Cases` on all 18 months**, but its **orange Predicted curve was saved from an earlier notebook run** (it matches `xgboast_outputs` predictions to 0.3 px rather than the attached CSV).
   - So the dashboard's main figure image is rendered with the **exact `xgboost.ipynb` cell-9 code and styling** directly from your attached `XGBoost_Test_Predictions.csv` (saved to `frontend/data/Actual_vs_Predicted_Dengue_XGBoost.png` by `backend/render_test_png.py`; verified to match CSV `Predicted_Cases` to **0.22 px**).
   - Your **original attached PNG is preserved untouched** at the repository root and displayed inside the dashboard expander **"View original notebook PNG export"** alongside this explanation.

---

## Dashboard tabs

1. **District Intelligence**
   - YEAR / PERIOD / MAP LAYER filters (Risk, Cases, Rainfall).
   - 5 KPI cards with prior-year deltas, plus a 2025 XGBoost forecast summary card.
   - **Clean Karnataka choropleth map** with no text/code labels on polygons plus a **separate District pick panel** (dropdown, clickable district chips, and map clicks all stay in sync).
   - Cases/rainfall/forecast time series, risk summary, 2025 vs selected period burden bars, seasonality, **Actual vs XGBoost Predicted PNG (`st.image`)** + interactive chart (held-out lines from CSV verbatim), monthly risk alert cards, and district detail table.
2. **2025 XGBoost vs Actual / Predicted** — 2025 XGBoost forecast curves with P10–P90 band vs selected historical actual years, observed-to-forecast trajectory, 31 × 12 forecast heatmap, monthly comparison table, CSV downloads.
3. **XGBoost Model & Validation** — MAE / RMSE / R² / MAPE, Accuracy / Precision / Recall / F1 from `XGBoost_Test_Predictions.csv`, **Actual vs XGBoost Predicted PNG (`st.image`)**, scatter, confusion matrix at the notebook P75 threshold (21 cases), feature importance, per-district error charts, and downloads of the exact attached CSVs.

### Sidebar controls
- **Unreported district-months = 0 cases** (default on): controls only live auxiliary XGBoost models (in-sample fit, Sep–Dec 2024 bridge, P10–P90 band, feature importance). Held-out test metrics and 2025 point forecasts always come from the attached CSVs. Historical observed KPIs and totals always sum real records from the attached daily dataset.
- **Re-train XGBoost from dataset**: runs live XGBoost training once for the auxiliary models and reuses the resulting cache on subsequent UI interactions.

---

## Reference numbers (verified from repo files)

**Observed yearly case totals — `ka-dengue-rainfall-merged-sorted-2017-2024.csv`**
| Year | Cases | Notes |
|---|---:|---|
| 2017 | **11,027** | Full year |
| 2018 | **4,967** | Full year |
| 2019 | **19,822** | Full year (historical peak) |
| 2020 | **4,901** | Full year |
| 2021 | **7,138** | Full year |
| 2022 | **10,975** | Full year |
| 2023 | **15,388** | Full year (replaces old 15,378) |
| 2024 (Jan–Aug) | **13,052** | Observed through Aug 2024 only |
| **Total observed** | **87,270** | Across 2,714 district-months |

**Default observed period 2023 (Observed KPIs, map, risk levels)**
- Total cases: **15,388**
- Top 5 districts by 2023 cases: **Bengaluru Urban 8,159** (High risk), **Kalaburagi 695** (High), **Mysuru 687** (High), **Dakshina Kannada 508** (High), **Udupi 464** (High)
- Mean district monthly rainfall: **52.79 mm**; mean max temperature: **33.72°C**
- Risk distribution across 31 districts: **5 High**, **12 Medium**, **14 Low**

**Held-out test — `XGBoost_Test_Predictions.csv` (Mar 2023 – Aug 2024, 558 rows)**
- Totals: `Actual_Cases` sum = **27,538**, `Predicted_Cases` sum = **17,224**
- District-month MAE: **32.14** (`32.1434`), RMSE: **146.81**, R²: **0.322**, non-zero MAPE: **181.4%**
- Statewide monthly (18 points): MAE: **717.89** cases/month, RMSE: **1014.70**, R²: **0.192**
- High-case classification (threshold = pre-test P75 target = **21** cases/month, matching notebook cell 11):
  - Accuracy: **0.7814**, Precision: **0.7342**, Recall: **0.7468**, F1: **0.7404**
  - Confusion matrix `[[TN, FP], [FN, TP]]` = `[[262, 63], [59, 174]]`

**2025 XGBoost forecast — `Karnataka_Dengue_2025_XGBoost_Forecast.csv`**
- Statewide 2025 total: **8,968** cases (identical to the sum of `Karnataka_Dengue_2025_Statewide_Summary.csv`).
- Monthly statewide totals Jan→Dec: **611, 515, 419, 412, 470, 647, 901, 966, 992, 996, 966, 1073**.
- Peak month: **December (1,073)**; lowest month: **April (412)**.

---

## Live deployment

- **Live public app (Streamlit Community Cloud):** **https://vajraxdengue.streamlit.app**
  - Free, public (no viewer login required), deployed from `main` with main file `frontend/app.py`.
- **Instant cold starts via pre-trained bundles:**
  - `backend/precomputed/artifacts_zero.pkl` and `artifacts_nonzero.pkl` contain `build_artifacts(force=True)` outputs embedding the combined `dataset_fingerprint`.
  - On startup the app loads these in ~0.1 s instead of retraining XGBoost on every cold container boot.
  - Integrity guard: if any input CSV changes (content fingerprint mismatch), the app automatically rebuilds with live XGBoost training.
