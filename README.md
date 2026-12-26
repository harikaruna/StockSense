# 📦 StockSense: 30-Day Retail Demand Forecasting
**🔗 [Try the live app](https://stocksense-prediction.streamlit.app/)**

StockSense forecasts daily demand for the next 30 days across **500 store-item pairs** (10 stores × 50 items) and turns those forecasts into reorder suggestions. It’s a **Streamlit** app backed by a LightGBM + XGBoost blend, with a forecasting pipeline designed to prevent data leakage.

On unseen 2017 data, the blend’s error is **52.4% lower** than a store-item-weekday average baseline.

## ✨ Features

- **30-day forecasts:** daily demand predictions with typical error ranges (10th–90th percentile).
- **Reorder assistant:** suggested order quantities based on forecast demand, current stock, supplier lead time and a configurable safety buffer.
- **Sales insights:** day-of-week patterns, monthly seasonality and item performance across stores.
- **2017 backtest:** actual-vs-predicted curves and error distributions.
- **CSV export:** download the 30-day forecast for any store-item pair.

## 🧠 Model Performance

Models were trained on 2013–2016 sales and evaluated on the 2017 holdout year using Mean Absolute Error (MAE). Lower is better.

| Model | MAE (units/day) | Change vs. weekday baseline |
| :--- | ---: | ---: |
| Baseline A: store-item average | 13.7437 | +6.9% |
| Baseline B: store-item-weekday average | 12.8511 | reference |
| Linear Regression | 9.1627 | −28.7% |
| LightGBM | 6.1392 | −52.2% |
| XGBoost | 6.1328 | −52.3% |
| **LightGBM + XGBoost blend (production)** | **6.1204** | **−52.4%** |

The production model is a 50/50 blend, retrained on all data through December 2017.

| Model comparison | Predicted vs. actual |
| :---: | :---: |
| ![Model comparison](reports/figures/08_model_comparison.png) | ![Predicted vs. actual](reports/figures/11_predicted_vs_actual.png) |

## ⚙️ How It Works

A 30-day-ahead forecast can’t rely on recent sales, because they won’t exist yet. **No feature uses sales from the 30 days before the target date.**

| Feature group | Details |
| :--- | :--- |
| Lags | Sales 35, 42 and 364 days earlier (364 keeps the same weekday last year) |
| Rolling means | 7-, 30- and 90-day windows, each ending at least 30 days before the target date |
| Calendar | Month and day of week |
| Entities | Store and item |

LightGBM and XGBoost each predict every day in the horizon, and their outputs are averaged.

## 🚀 Quickstart

```bash
git clone https://github.com/harikaruna/StockSense.git
cd StockSense

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## 📁 Project Structure

```text
StockSense/
├── app/
│   └── streamlit_app.py        # Streamlit dashboard
├── data/
│   ├── app/
│   │   ├── backtest.csv.gz     # 2017 holdout predictions
│   │   └── history.csv.gz      # Sales history for inference and plots
│   ├── processed/              # Cleaned intermediate data (gitignored)
│   └── raw/                    # train.csv (gitignored)
├── Docs/                       # Additional documentation
├── models/
│   └── blend_model.pkl         # LightGBM + XGBoost ensemble
├── notebooks/                  # EDA, feature engineering, experiments
├── reports/
│   └── figures/                # Evaluation plots
└── src/
    ├── features.py             # Feature engineering
    └── predict.py              # Model loading and 30-day inference
```
