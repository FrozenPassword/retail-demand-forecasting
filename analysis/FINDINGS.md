# Forecasting Retail Demand — 500 store-item series, 2013–2017

**Headline:** A single **global gradient-boosting model** forecasts all 500
store-item series 90 days ahead at **SMAPE 12.52**, beating the classic
seasonal-naive (t-7) baseline by **33%** and the strong annual
seasonal-naive (t-364) by **30%**. Its conformalized 80%
prediction intervals hit **81% empirical coverage** on the holdout,
and aggregate (total-demand) error is **1.52 SMAPE** —
far tighter than the 12.5 average at the individual-series
level, exactly as hierarchical forecasting theory predicts.

*Data: Kaggle Store Item Demand Forecasting Challenge — 913,000 rows,
500 series (10 stores × 50 items), 2013-01-01 → 2017-12-31,
each series exactly 1,826 daily rows, no nulls. Reproducible via
`python analysis/retail_forecast.py` (random_state=42).*

---

## How the problem is framed

- **Task:** hierarchical, many-series daily demand forecasting — one forecast
  per store × item × day.
- **Horizon:** **90 days ahead**. Holdout = the last 90 days
  (2017-10-03 → 2017-12-31); a 90-day calibration slice sits
  immediately before it; everything earlier is training. The split is **strictly
  time-ordered and never shuffled.**
- **No leakage:** every engineered lag/rolling feature references values **≥ 90
  days before the target day**, so the entire 90-day horizon is computable at
  forecast time without ever seeing the future (equivalent to walk-forward
  without refit). Calendar and Fourier terms are fully known for future dates;
  target-encodings/climatology are computed on the training slice only.
- **Metric:** the competition metric **SMAPE** is the headline, with MAE, RMSE
  and MAPE reported alongside. (MAPE excludes true-zero-sales days, which SMAPE
  handles gracefully.)

## Q1. Is demand growing, and how seasonal is it?

Total demand rose from **7,941,243 units in 2013** to
**10,733,740 in 2017** — about **7.8% per year** compound
growth, a clear upward trend on top of strong repeating seasonality.

- **Weekly:** peak day **Sun** runs
  **50.0%** above the trough **Mon**;
  weekends sell **23.3%** more than weekdays
  (60.4 vs 49.0 units/day).
- **Yearly:** peak month **Jul** is
  **88.6%** above trough month **Jan**;
  the day-of-year curve shows the summer hump every year.

**So what:** any credible baseline must encode both cycles — which is why the
annual seasonal-naive (t-364), carrying weekly *and* yearly structure, is a much
tougher bar than the weekly t-7.

## Q2. How heterogeneous is the hierarchy?

Mean daily demand across the 500 series ranges widely around a
52.3-unit average; **Store 2** is the
biggest store and **Item 15** the biggest item. Store-to-store and
item-to-item levels differ by multiples, so a per-series scale signal matters —
captured here by store/item target-encodings rather than 500 separate models.

**So what:** one **global** model learns shared weekly/yearly shape once and
borrows strength across series, while still adapting to each series' level.

## Q3. Model bake-off on the 90-day holdout

| Model | MAE | RMSE | MAPE | SMAPE |
|---|---|---|---|---|
| Seasonal-naive (t-7) | 9.07 | 12.05 | 19.9% | 18.57 |
| Seasonal-naive (t-364) | 8.35 | 10.90 | 17.7% | 17.87 |
| DOW climatology | 9.18 | 11.86 | 18.1% | 18.02 |
| **Global GBM** | **5.94** | **7.68** | **13.3%** | **12.52** |

- Global GBM improves SMAPE by **32.6%** over seasonal-naive (t-7)
  and **29.9%** over the annual seasonal-naive (t-364); MAE drops
  by **34.5%** vs t-7.
- **Stability:** an expanding-window backtest over 3 forecast origins gives a
  mean GBM SMAPE of **11.51**, confirming the result is not a single
  lucky window.

**So what:** modest calendar + horizon-safe lags + learned climatology, fed to
one boosted model, comfortably beat every naive rule — the modern global-model
approach earns its keep.

## Q4. Aggregate vs series-level accuracy

Summed to **total daily demand**, the GBM scores **1.52
SMAPE / 383 MAE** — dramatically tighter than the
**12.5** average SMAPE across individual series, because
idiosyncratic per-series noise cancels on aggregation.

**So what:** trust the total for planning/finance; treat single-series point
forecasts as noisier and lean on the intervals below.

## Q5. Are the prediction intervals honest?

Quantile GBMs (P10/P90) conformalized on the calibration slice (CQR, widening
Q = 0.51 units) achieve **81.0% empirical 80% coverage** on the
holdout (raw, un-conformalized quantiles covered 78.4%), at a mean band
width of 19.6 units.

**So what:** the bands are calibrated, not decorative — usable for safety-stock
and staffing decisions where the *range* matters more than the point.

## What drives the forecast

Permutation importance ranks **item × weekday climatology**, **item level**,
and the **t-364 annual lag / trend** as the top drivers — i.e. the model leans
on exactly the weekly + yearly + level structure the EDA exposed. Residuals are
near-zero-mean over time and across weekdays, showing no systematic bias left on
the table.

---

### Reproducibility & method notes
- One script, top-to-bottom: `python analysis/retail_forecast.py`
  (pandas/numpy/scikit-learn/statsmodels/matplotlib, random_state=42).
- Model: `HistGradientBoostingRegressor` (squared-error point + quantile P10/P90),
  trained across **all** series on 34 horizon-safe features.
- Baselines: seasonal-naive t-7, seasonal-naive t-364, and store×item×DOW
  climatology.
- Charts in `charts/`; metrics/series in `analysis/dashboard_data.json`;
  interactive dashboard in `index.html`.
