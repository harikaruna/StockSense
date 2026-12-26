import joblib
import pandas as pd

from features import add_features, HORIZON


def load_bundle(path):
    """Load the saved blend (LightGBM + XGBoost + feature list)."""
    return joblib.load(path)


def forecast(bundle, history, store, item):
    """Forecast the next 30 days for one store-item.

    history needs the columns: date, store, item, sales.
    """
    h = history[(history['store'] == store) & (history['item'] == item)]
    h = h[['date', 'store', 'item', 'sales']].copy()
    last_date = h['date'].max()

    future = pd.DataFrame({
        'date': pd.date_range(last_date + pd.Timedelta(days=1), periods=HORIZON),
        'store': store,
        'item': item,
        'sales': float('nan'),
    })

    full = add_features(pd.concat([h, future], ignore_index=True))
    fut = full[full['date'] > last_date].copy()

    X = fut[bundle['features']]
    pred = (bundle['lgbm'].predict(X) + bundle['xgb'].predict(X)) / 2
    fut['forecast'] = pred.clip(min=0)
    return fut[['date', 'forecast']].reset_index(drop=True)