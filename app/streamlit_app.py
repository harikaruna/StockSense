import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'src'))
from predict import load_bundle, forecast  # noqa: E402

st.set_page_config(page_title='StockSense', page_icon='📊', layout='wide')

# ------------------------------------------------------------------ constants
BLUE, ORANGE, LIGHT_ORANGE = '#1f77b4', '#ff7f0e', '#f5c6a0'
DAYS = ['1 Mon', '2 Tue', '3 Wed', '4 Thu', '5 Fri', '6 Sat', '7 Sun']
MONTHS = ['01 Jan', '02 Feb', '03 Mar', '04 Apr', '05 May', '06 Jun',
          '07 Jul', '08 Aug', '09 Sep', '10 Oct', '11 Nov', '12 Dec']

BASELINE_WEEKDAY_MAE = 12.8511
MODEL_RESULTS = [
    ('1 Item avg', 'Baseline A (Store-Item)', 13.7437),
    ('2 Item-weekday avg', 'Baseline B (Store-Item-Day)', BASELINE_WEEKDAY_MAE),
    ('3 Linear reg.', 'Linear Regression', 9.1627),
    ('4 LightGBM', 'LightGBM', 6.1392),
    ('5 XGBoost', 'XGBoost', 6.1328),
    ('6 Blend', 'LightGBM + XGBoost Blend (app)', 6.1204),
]


# ------------------------------------------------------------------ data
@st.cache_resource
def get_bundle():
    return load_bundle(ROOT / 'models' / 'blend_model.pkl')


@st.cache_data
def get_history():
    return pd.read_csv(ROOT / 'data' / 'app' / 'history.csv.gz', parse_dates=['date'])


@st.cache_data
def get_backtest():
    return pd.read_csv(ROOT / 'data' / 'app' / 'backtest.csv.gz', parse_dates=['date'])


@st.cache_data
def get_pair_errors():
    """Average error and error % for each of the 500 store-item pairs in the 2017 backtest."""
    bt = get_backtest()
    out = (
        bt.assign(abs_err=(bt['sales'] - bt['pred']).abs())
        .groupby(['store', 'item'], as_index=False)
        .agg(mae=('abs_err', 'mean'), avg_sales=('sales', 'mean'))
    )
    out['error_pct'] = out['mae'] / out['avg_sales'] * 100
    return out


def kpi(col, label, value, delta=None):
    with col.container(border=True):
        st.metric(label, value, delta)


def filter_pair(df, store, item):
    return df[(df['store'] == store) & (df['item'] == item)].sort_values('date')


bundle = get_bundle()
history = get_history()
backtest = get_backtest()
last_date = history['date'].max()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header('StockSense')
    st.caption('30-day demand forecasts for 500 store-item pairs.')
    store = st.selectbox('Store', sorted(history['store'].unique()))
    item = st.selectbox('Item', sorted(history['item'].unique()))
    show_days = st.slider('Days of past sales to show', 30, 365, 90)
    st.divider()
    st.caption(
        f'Sales data ends {last_date:%d %b %Y}, so the forecast covers the 30 days after that. '
        'Model: average of LightGBM and XGBoost.'
    )

# ------------------------------------------------------------------ chosen pair data
fc = forecast(bundle, history, store, item)
past = filter_pair(history, store, item)
recent = past.tail(show_days)
bt = filter_pair(backtest, store, item)

# Typical range: 10th and 90th percentile of this item's 2017 backtest errors
resid = bt['sales'] - bt['pred']
fc['low'] = (fc['forecast'] + resid.quantile(0.10)).clip(lower=0)
fc['high'] = fc['forecast'] + resid.quantile(0.90)

st.title('StockSense: 30-day demand forecast')
st.subheader(f'Store {store}, Item {item}')

tab_forecast, tab_insights, tab_backtest, tab_model = st.tabs(
    ['Forecast', 'Insights', 'Backtest on 2017', 'Model']
)

# ================================================================== FORECAST
with tab_forecast:
    total_fc = fc['forecast'].sum()
    last30 = past.tail(30)['sales'].sum()
    change = (total_fc / last30 - 1) * 100 if last30 > 0 else 0.0

    c1, c2, c3 = st.columns(3)
    kpi(c1, 'Forecast, next 30 days (units)', f'{total_fc:,.0f}', f'{change:+.1f}% vs last 30 days')
    kpi(c2, 'Average per day', f'{fc["forecast"].mean():,.1f}')
    kpi(c3, 'Busiest forecast day', f'{fc.loc[fc["forecast"].idxmax(), "date"]:%a %d %b}')

    wide = pd.concat([
        recent.set_index('date')['sales'].rename('Actual sales'),
        fc.set_index('date')['forecast'].rename('Forecast'),
        fc.set_index('date')['low'].rename('Typical low'),
        fc.set_index('date')['high'].rename('Typical high'),
    ], axis=1)
    with st.container(border=True):
        st.markdown('**Past sales and the next 30 days**')
        st.line_chart(wide, color=[BLUE, ORANGE, LIGHT_ORANGE, LIGHT_ORANGE])
        st.caption(
            'The two light orange lines show the typical range: in the 2017 backtest, about 80% of this '
            "item's daily sales fell inside a band of this size around the prediction."
        )

    with st.container(border=True):
        st.markdown('**Reorder helper**')
        r1, r2, r3 = st.columns(3)
        stock = r1.number_input('Current stock (units)', min_value=0, value=100, step=10)
        lead_time = r2.slider('Supplier lead time (days)', 1, 30, 7)
        buffer_pct = r3.slider('Safety buffer (%)', 0, 50, 20)

        demand = fc['forecast'].head(lead_time).sum()
        need = demand * (1 + buffer_pct / 100)
        order_qty = max(0, int(np.ceil(need - stock)))
        st.write(
            f'Expected demand over the next {lead_time} days is about **{demand:,.0f} units**. '
            f'With a {buffer_pct}% safety buffer you need about **{need:,.0f}**. '
            f'You hold {stock:,} units, so the suggested order is **{order_qty:,} units**.'
        )
        st.caption('A simple rule of thumb, not a statistical safety-stock calculation.')

    table = (
        fc.assign(date=fc['date'].dt.strftime('%a %d %b %Y'))
        .rename(columns={
            'date': 'Date',
            'forecast': 'Forecast (units)',
            'low': 'Typical low',
            'high': 'Typical high',
        })
        .round(1)
    )
    with st.expander('Show the 30 daily forecasts'):
        st.dataframe(table, hide_index=True, width='stretch')
    st.download_button(
        'Download forecast (CSV)',
        data=table.to_csv(index=False).encode('utf-8'),
        file_name=f'forecast_store{store}_item{item}.csv',
        mime='text/csv',
    )

# ================================================================== INSIGHTS
with tab_insights:
    st.caption('Patterns in the sales data behind this forecast.')
    left, right = st.columns(2)

    with left.container(border=True):
        st.markdown('**Average sales by day of week**')
        by_day = past.groupby(past['date'].dt.day_of_week)['sales'].mean().reindex(range(7))
        by_day.index = DAYS
        st.bar_chart(by_day.rename('Average units sold'), color=BLUE)
        st.caption('This item, last 13 months.')

    with right.container(border=True):
        st.markdown('**This item across all stores**')
        by_store = history[history['item'] == item].groupby('store')['sales'].mean()
        by_store.index = [f'S{s:02d}' for s in by_store.index]
        st.bar_chart(by_store.rename('Average units sold'), color=BLUE)
        st.caption('Average daily sales per store, last 13 months. S01 is store 1.')

    with st.container(border=True):
        st.markdown('**Seasonality in 2017: actual vs model**')
        monthly = bt.groupby(bt['date'].dt.month)[['sales', 'pred']].mean().reindex(range(1, 13))
        monthly.index = MONTHS
        st.line_chart(
            monthly.rename(columns={'sales': 'Actual sales', 'pred': 'Model prediction'}),
            color=[BLUE, ORANGE],
        )
        st.caption('Average daily sales per month for this item. The model follows the yearly pattern closely.')

# ================================================================== BACKTEST
with tab_backtest:
    bt_mae = resid.abs().mean()
    bt_pct = bt_mae / bt['sales'].mean() * 100
    b1, b2, b3 = st.columns(3)
    kpi(b1, 'Average error (MAE)', f'{bt_mae:.1f} units')
    kpi(b2, 'Error as % of sales', f'{bt_pct:.0f}%')
    kpi(b3, 'Average daily sales, 2017', f'{bt["sales"].mean():.1f}')

    with st.container(border=True):
        st.markdown('**Actual sales vs model prediction, 2017**')
        st.line_chart(
            bt.set_index('date')[['sales', 'pred']].rename(
                columns={'sales': 'Actual sales', 'pred': 'Model prediction'}
            ),
            color=[BLUE, ORANGE],
        )
        st.caption(
            'These predictions come from models trained only on 2013 to 2016, and each day was predicted '
            'with data at least 30 days old. The prediction follows the level and weekly pattern but cannot '
            'match random daily spikes.'
        )

    with st.container(border=True):
        st.markdown('**How big were the errors?**')
        lo, hi = resid.quantile(0.01), resid.quantile(0.99)
        counts, edges = np.histogram(resid.clip(lo, hi), bins=15)
        centers = ((edges[:-1] + edges[1:]) / 2).round(1)
        st.bar_chart(pd.Series(counts, index=centers, name='Number of days'), color=BLUE)
        st.caption(
            'Actual minus predicted, in units. Bars centred near 0 are days the model got right; '
            'a balanced shape means it does not systematically over- or under-predict.'
        )

# ================================================================== MODEL
with tab_model:
    results_df = pd.DataFrame(MODEL_RESULTS, columns=['Chart Label', 'Model', 'MAE (units)'])
    results_df['vs weekday baseline'] = results_df['MAE (units)'].apply(
        lambda m: 'baseline' if m == BASELINE_WEEKDAY_MAE else f'{(m / BASELINE_WEEKDAY_MAE - 1) * 100:+.1f}%'
    )
    blend_mae = results_df.loc[results_df['Chart Label'] == '6 Blend', 'MAE (units)'].iloc[0]

    m1, m2, m3 = st.columns(3)
    kpi(m1, 'Validation MAE (2017)', f'{blend_mae:.2f} units')
    kpi(m2, 'Error vs weekday baseline', f'{(blend_mae / BASELINE_WEEKDAY_MAE - 1) * 100:.0f}%')
    kpi(m3, 'Training data', '913,000 rows')

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown('**Validation error by model (lower is better)**')
        st.bar_chart(results_df.set_index('Chart Label')[['MAE (units)']], color=ORANGE)
    with right.container(border=True):
        st.markdown('**Results table**')
        st.dataframe(
            results_df[['Model', 'MAE (units)', 'vs weekday baseline']],
            hide_index=True,
            width='stretch',
        )
        st.caption(
            'MAE is the average number of units a forecast is off by on a typical day. '
            'Scores come from 2017, a year the models had not seen during validation, '
            'roughly 12% of average daily sales.'
        )

    errs = get_pair_errors().sort_values('error_pct')
    err_cols = {'store': 'Store', 'item': 'Item', 'mae': 'MAE', 'avg_sales': 'Avg sales', 'error_pct': 'Error %'}
    e1, e2 = st.columns(2)
    with e1.container(border=True):
        st.markdown('**Best predicted store-items**')
        st.dataframe(errs.head(5).rename(columns=err_cols).round(1), hide_index=True, width='stretch')
    with e2.container(border=True):
        st.markdown('**Hardest to predict**')
        st.dataframe(errs.tail(5).iloc[::-1].rename(columns=err_cols).round(1), hide_index=True, width='stretch')
    st.caption(
        "Error % is the average error as a share of that item's average sales in the 2017 backtest. "
        'Low-selling items have a higher percentage because random noise is a bigger share of small numbers.'
    )

    how, limits = st.columns(2)
    with how.container(border=True):
        st.markdown('**How it works**')
        st.markdown(
            """
1. The app takes the past sales of the store and item you chose.
2. For each of the next 30 days it builds features:
    - sales 35, 42 and 364 days earlier (364 days is the same weekday last year),
    - average sales over 7, 30 and 90 days, ending 30 days before that day,
    - the store, the item, the month and the day of the week.
3. LightGBM and XGBoost each predict every day, and the two predictions are averaged.
4. No feature uses sales from the 30 days before the day being forecast, so only information
   that would really be available 30 days ahead is used.

Trained on 2013 to 2016 for validation, then retrained on all data through 2017.
            """
        )
    with limits.container(border=True):
        st.markdown('**Limitations**')
        st.markdown(
            """
- The dataset is clean. It has no promotions, holidays, prices or stockouts.
- Daily sales contain random noise that no model can predict, which limits accuracy.
- The data ends on 31 Dec 2017, so the forecast covers 1 to 30 Jan 2018.
- The typical range lines are an approximation based on 2017 errors for each item.
- The reorder suggestion is a simple rule of thumb.
- The models do not update themselves. New sales data would need a retrain.
            """
        )
