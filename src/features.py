import pandas as pd

HORIZON = 30   # we forecast 30 days ahead


def add_features(df):
    """Add the same lag, rolling and calendar features used in training.

    df needs the columns: date, store, item, sales.
    sales may be NaN for future dates.
    """
    df = df.sort_values(['store', 'item', 'date']).reset_index(drop=True)

    by_pair = df.groupby(['store', 'item'])['sales']
    for lag in [35, 42, 364]:
        df[f'lag_{lag}'] = by_pair.shift(lag)

    shifted = by_pair.shift(HORIZON)
    for window in [7, 30, 90]:
        df[f'roll_mean_{window}'] = (
            shifted.groupby([df['store'], df['item']])
                   .transform(lambda s: s.rolling(window, min_periods=1).mean())
        )

    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    return df