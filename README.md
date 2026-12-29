# 📦 StockSense: 30-Day Retail Demand Forecasting

**🔗 [Try the live app](https://stocksense-prediction.streamlit.app/)**

StockSense forecasts daily unit demand for the next 30 days across **500 store-item pairs** (10 stores × 50 items) and translates those forecasts into reorder suggestions. It is a **Streamlit** dashboard backed by a 50/50 **LightGBM + XGBoost** ensemble (`models/blend_model.pkl`) with a leakage-free lag and rolling-window feature pipeline.

On the 2017 holdout year (182,500 daily observations), the blend achieves a **6.1204 MAE** (**52.4% lower error** than the store-item-weekday average baseline of 12.8511 MAE, and **10.4%** of 2017 average daily sales).

---

## ✨ App Features (`app/streamlit_app.py`)

- **30-Day Point Forecasts:** Daily demand predictions (`forecast` clipped at `>= 0`) for the 30 days following the end of the dataset (**1–30 Jan 2018**), with KPI cards (30-day total and % change vs. the prior 30 days, daily average, busiest forecast day), an interactive history-vs-forecast chart (30–365 days lookback), an expandable daily table, and CSV export (`forecast_store{store}_item{item}.csv`).
- **Reorder Helper:** Rule-of-thumb order quantity calculator using forecast demand over a configurable supplier lead time (1–30 days), current stock on hand, and a safety buffer (0–50%).
- **Sales Insights:** Day-of-week demand averages and cross-store item averages (last 400 days / ~13 months from `data/app/history.csv.gz`), plus 2017 monthly seasonality comparing actual sales against model predictions.
- **2017 Backtest:** Store-item level 2017 holdout MAE, error as a percentage of sales, actual-vs-predicted curves, and residual error histogram (clipped to the 1st–99th percentiles).
- **Model Overview:** Cross-model benchmark table/chart, best-predicted and hardest-to-predict store-item pairs (ranked by error %), pipeline explanation, and dataset/model limitations.

---

## 📊 Dataset

- **Source file:** `data/processed/train_cleaned.csv` (derived from `data/raw/train.csv` in `notebooks/Processing.ipynb`)
- **Coverage:** 5 years of daily sales from **2013-01-01 to 2017-12-31** (`913,000` rows = `1,826` days × `10` stores × `50` items)
- **Sales distribution:** `0` to `231` units/day (overall mean: `52.25` units/day; 2017 mean: `58.82` units/day)
- **Validation split:**
  - **Train:** 2013–2016 (`730,500` rows)
  - **Holdout validation:** 2017 (`182,500` rows)
- **App inference history:** `data/app/history.csv.gz` stores the final 400 days (`2016-11-27` to `2017-12-31`, `200,000` rows) required to compute the 364-day lag and 90-day rolling features for Jan 2018 inference.

---

## 🧠 Model Performance (2017 Holdout)

All models were trained on **2013–2016** and evaluated on **2017** using Mean Absolute Error (MAE; lower is better). Note that `Linear Regression` uses calendar and entity one-hot encodings (`year`, `month`, `day_of_week`, `store`, `item`), while the tree models use the 10-feature leakage-free pipeline in `src/features.py`.

| Model | MAE (units/day) | RMSE (units/day) | Change vs. weekday baseline | Source |
| :--- | ---: | ---: | ---: | :--- |
| Baseline A: store-item average | 13.7437 | — | +6.9% | `notebooks/Baseline Models.ipynb` |
| Baseline B: store-item-weekday average | 12.8511 | — | reference | `notebooks/Baseline Models.ipynb` |
| Linear Regression | 9.1627 | — | −28.7% | `notebooks/Linear Regression.ipynb` |
| LightGBM (`n_estimators=1000`, `lr=0.125`) | 6.1392 | 7.9923 | −52.2% | `notebooks/LightGBM + XGBoost.ipynb` |
| XGBoost (`n_estimators=1000`, `lr=0.05`, `max_depth=6`) | 6.1328 | 7.9838 | −52.3% | `notebooks/LightGBM + XGBoost.ipynb` |
| **LightGBM + XGBoost 50/50 blend (production)** | **6.1204** | **7.9660** | **−52.4%** | `data/app/backtest.csv.gz` |

- **Error as % of sales:** `6.1204` MAE is **10.4%** of 2017 mean daily sales (`58.82` units/day), or **11.7%** (~12% as noted in the Streamlit Model tab) relative to the 2013–2017 overall mean (`52.25` units/day).
- **Production artifact (`models/blend_model.pkl`):** After 2017 validation, both `LGBMRegressor` and `XGBRegressor` were retrained with the same hyperparameters on **all 2013–2017 data (`913,000` rows)** for forecasting Jan 2018.

| Model comparison | Predicted vs. actual (2017 sample) |
| :---: | :---: |
| ![Model comparison](reports/figures/08_model_comparison.png) | ![Predicted vs. actual](reports/figures/11_predicted_vs_actual.png) |

> **Note on `08_model_comparison.png`:** The saved figure in `reports/figures/08_model_comparison.png` (generated from hardcoded values in cell 20 of `notebooks/LightGBM + XGBoost.ipynb`) displays `6.19` (`6.1905`) for LightGBM from an earlier run and omits standalone XGBoost. The verified 2017 holdout MAE for the notebook's LightGBM configuration—also used in `app/streamlit_app.py`—is **6.1392**, and standalone XGBoost is **6.1328**.

---

## ⚙️ How It Works

Because a 30-day-ahead forecast cannot rely on sales from the preceding 29 days, `src/features.py` enforces `HORIZON = 30` so **no feature uses sales from the 30 days before the target date**:

| Feature group | Features | Details |
| :--- | :--- | :--- |
| Lags | `lag_35`, `lag_42`, `lag_364` | Sales 35, 42, and 364 days earlier (`364` aligns with the same weekday 52 weeks prior) |
| Rolling means | `roll_mean_7`, `roll_mean_30`, `roll_mean_90` | Computed on `sales.shift(30)` (`min_periods=1`), ending at least 30 days before the target date |
| Calendar | `month`, `day_of_week` | Month (`1–12`) and day of week (`0 = Mon` … `6 = Sun`) |
| Entities | `store`, `item` | Store ID (`1–10`) and item ID (`1–50`) |

During inference (`src/predict.py`), `forecast()` appends 30 future dates (`last_date + 1` through `last_date + 30`) to the selected pair's history, builds the 10 features, averages `lgbm.predict(X)` and `xgb.predict(X)`, and clips negative predictions at `0`.

---

## ⚠️ Limitations

- The dataset contains no promotions, prices, holidays, weather, or stockout indicators.
- Daily unit sales have inherent random noise that limits single-day forecast precision.
- Historical data ends on **2017-12-31**, so the app forecasts **2018-01-01 to 2018-01-30** and does not auto-update without new data and retraining.
- Forecasts are deterministic point estimates (no prediction intervals); the reorder calculator uses a simple buffer multiplier rather than statistical safety-stock optimization.

---

## 🚀 Quickstart

```bash
git clone https://github.com/harikaruna/StockSense.git
cd StockSense

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## 📁 Project Structure

```text
StockSense/
├── .gitignore
├── README.md
├── requirements.txt
├── app/
│   └── streamlit_app.py                # Streamlit dashboard (Forecast, Insights, Backtest, Model tabs)
├── data/
│   ├── app/
│   │   ├── backtest.csv.gz             # 2017 holdout blend predictions (182,500 rows)
│   │   └── history.csv.gz              # Last 400 days of sales for inference & insights (200,000 rows)
│   ├── processed/
│   │   ├── train_cleaned.csv           # Cleaned 2013–2017 dataset (913,000 rows, tracked in git)
│   │   └── validation_baselines.csv    # Baseline A & B 2017 predictions (gitignored)
│   └── raw/
│       └── train.csv                   # Original raw dataset (gitignored)
├── models/
│   └── blend_model.pkl                 # Retrained LightGBM + XGBoost bundle, feature list & horizon
├── notebooks/
│   ├── Processing.ipynb                # Raw data cleaning -> train_cleaned.csv
│   ├── Plotting.ipynb                  # Exploratory sales visualizations
│   ├── Baseline Models.ipynb           # Baseline A & B evaluation on 2017
│   ├── Linear Regression.ipynb         # One-hot linear regression evaluation on 2017
│   └── LightGBM + XGBoost.ipynb        # Feature checks, 2017 validation, final retrain & exports
├── reports/
│   ├── Plotting.pdf                    # Exported EDA plots report
│   └── figures/
│       ├── 08_model_comparison.png
│       ├── 09_monthly_by_year.png
│       ├── 10_error_by_month_weekday.png
│       └── 11_predicted_vs_actual.png
└── src/
    ├── features.py                     # Leakage-free lag, rolling, and calendar feature builder
    └── predict.py                      # Bundle loader and 30-day forecast inference
```
