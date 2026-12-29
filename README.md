# VAJRAXDENGUE — Karnataka Dengue Surveillance & XGBoost Forecasting Dashboard

Interactive **Streamlit + Plotly + XGBoost** dashboard for Karnataka district-level dengue surveillance, risk scoring, and forecasting.

- **Dataset-only values:** All case counts, rainfall, temperatures, model predictions, and risk scores come strictly from `ka-dengue-rainfall-temperature-monthly-2017-2024.csv` (plus bundled GeoJSON polygons/centroids used purely as map geometry).
- **XGBoost-only predictions:** Every forecast and model prediction shown in the dashboard is produced by XGBoost (`count:poisson` + XGBoost quantile range models). No Random Forest or seasonal model predictions are displayed.

---

## Project structure

```text
VAJRAXDENGUE/
├── frontend/                              # Streamlit UI layer
│   ├── .streamlit/
│   │   └── config.toml                    # Theme (teal/white light theme) & server settings
│   ├── data/                              # Static map geometry (no external data values)
│   │   ├── karnataka_districts.geojson     # District polygons (2011 Census outlines)
│   │   └── district_centroids.json        # District centroid coordinates
│   ├── app.py                             # Main Streamlit app (3 tabs, filters, District pick)
│   └── ui_helpers.py                      # Plotly chart builders & HTML KPI/card helpers
│
├── backend/                               # Data & XGBoost modelling layer
│   ├── __init__.py
│   ├── data_pipeline.py                   # CSV loading, features, XGBoost train/forecast, risk scores, caching
│   └── cache/                             # Local .pkl model cache (git-ignored, auto-created)
│
├── ka-dengue-rainfall-temperature-monthly-2017-2024.csv   # Source dataset (2017 – Aug 2024)
├── xgboost.ipynb                          # Original XGBoost notebook (hyperparameter source)
├── requirements.txt                       # Python dependencies
├── run_dashboard.bat                      # One-click Windows launcher
└── README.md
```

*(Other notebooks and output folders at the repository root are the project's earlier research artifacts; the dashboard runs its own self-contained XGBoost pipeline in `backend/data_pipeline.py`.)*

---

## Quick start

### Option 1 — One-click (Windows)
Double-click **`run_dashboard.bat`** in the repository root.

### Option 2 — Command line
From the repository root:

```bash
pip install -r requirements.txt
python -m streamlit run frontend/app.py
```

Or from `frontend/` (this also guarantees `frontend/.streamlit/config.toml` is picked up):

```bash
cd frontend
python -m streamlit run app.py --server.port 8501
```

Open **http://localhost:8501** in your browser.

> First run trains the XGBoost models (point forecast + P10/P90 quantile models) and takes ~15–20 seconds, then caches artifacts in `backend/cache/`. Later runs load from cache in ~1 second.

### Verify the backend pipeline directly
```bash
python backend/data_pipeline.py
```

---

## Data & model provenance

| Item | Detail |
|---|---|
| Primary dataset | `ka-dengue-rainfall-temperature-monthly-2017-2024.csv` (2,714 observed district-month rows) |
| Districts | 31 (`VIJAYANAGAR` present from Jan 2023 in the dataset) |
| Observed coverage | **January 2017 – August 2024** (Jul–Aug 2017 and some district-months not reported) |
| Forecast coverage | **September 2024 – December 2025** (16 months, recursive) — **including all of 2025** |
| Prediction model | **XGBoost only** (`objective="count:poisson"`, 700 trees, depth 5, lr 0.03 — same config as `xgboost.ipynb` cell 8) |
| Features | District, `Month_Sin`/`Month_Cos`, case lags 1–3, lag-1 rainfall, lag-1 min/max temperature |
| Uncertainty band | XGBoost quantile models (`reg:quantileerror`, α = 0.10 / 0.90), indicative P10–P90 (not a confidence interval) |
| Validation split | Chronological 80:20 (train Apr 2017 – Feb 2023, test Mar 2023 – Aug 2024) |
| Risk score | `round(100 * (0.45*cases_scaled + 0.40*rain_scaled + 0.15*temp_scaled))`; High ≥ 60, Medium 35–59, Low < 35 |
| Map outlines | Bundled GeoJSON (geometry only — no external data values). Vijayanagar is shown as a point marker because it postdates the 2011 boundary set. |

### Important: no 2025 actuals exist in the dataset
The repository's monthly records stop in **August 2024**. Therefore **2025 has no observed actuals** in this repo — every 2025 figure is an explicit **XGBoost forecast**. The dashboard compares 2025 XGBoost predictions with:
- historical observed years (2017–2023 full years, 2024 Jan–Aug observed),
- 2024 full-year series with an explicit dashed **XGBoost bridge** for Sep–Dec 2024 (toggleable),
- held-out **Actual vs XGBoost Predicted** test results on Mar 2023 – Aug 2024.

---

## Dashboard tabs

1. **District Intelligence**
   - YEAR / PERIOD / MAP LAYER filters (Risk, Cases, Rainfall).
   - 5 KPI cards with prior-year deltas (total cases, high-risk districts, avg rainfall, avg max temp, next XGBoost forecast month).
   - **Clean Karnataka choropleth map** with no text/code labels on polygons (hover for details) plus a **separate District pick panel** outside the map.
     - Pick a district via the **dropdown**, clickable **district chips**, or by **clicking any district polygon/dot on the map** — all three stay in sync.
     - The picked district is outlined and ringed on the map (without dimming other districts), shows a summary card and monthly profile chart, syncs the Actual vs XGBoost Predicted scope, and highlights its row in the district table.
   - Cases/rainfall/forecast dual-axis time series, risk summary bar, XGBoost forecast card, seasonality, district burden bars, Actual vs XGBoost Predicted chart, monthly risk alert cards (Sep 2024 – Dec 2025), and searchable/sortable district detail table with CSV download.
2. **2025 XGBoost vs Actual / Predicted** — 2025 XGBoost forecast curves with P10–P90 band vs selected historical years, observed-to-forecast trajectory, 31 × 12 forecast heatmap, monthly comparison table, CSV downloads.
3. **XGBoost Model & Validation** — MAE / RMSE / R² / MAPE, Actual vs Predicted scatter, confusion matrix and classification metrics at the training 75th-percentile threshold, feature importance, per-district error charts and CSV downloads.

### Sidebar controls
- **Unreported district-months = 0 cases** (default on, matching `xgbost25.ipynb`): fills the 138 absent district-months in the 31 × 92 grid with 0 cases for lag/training alignment. Historical KPIs and observed totals always use only real observed records.
- **Re-train XGBoost from dataset**: forces fresh training and rebuilds the disk cache in `backend/cache/`.

---

## Reference metrics (verified)

**Default observed period 2023**
- Total cases: **15,378**
- Bengaluru Urban cases: **8,159**
- Mean district monthly rainfall: **52.79 mm**
- Mean max temperature: **33.72°C**
- 2023 vs 2022: cases **+40.1%**, rainfall **−44.1%**, max temp **+0.54°C**

**XGBoost model (chronological test Mar 2023 – Aug 2024, `fill_missing_zero=True`, `n_jobs=2`, `device="cpu"`)**
- District-month MAE: **31.95**, RMSE: **139.32**, R²: **0.3895**
- High-burden classification (threshold = train P75, 21 cases): F1 **0.702**, accuracy **0.771**
- 2025 statewide monthly XGBoost predictions sum to **8,177** cases (peak **985** in Dec 2025).
- Exact package versions are pinned in `requirements.txt` and `n_jobs`/`OMP_NUM_THREADS` are fixed so laptop and cloud deployments produce identical numbers.

---

## Live deployment

- **Streamlit Community Cloud:** `https://vajraxdengue.streamlit.app` (deployed from `main`, main file `frontend/app.py`; auto-redeploys on every push to `main`).
- Because `requirements.txt` pins exact versions and XGBoost uses a fixed small thread count on CPU, the cloud instance trains all 4 XGBoost models in seconds without OpenMP oversubscription.
