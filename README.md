# Forecasting Retail Demand — 500 store-item series (2013–2017)

A **hierarchical, many-series time-series forecasting** project: predict daily unit sales for **500 store-item combinations** (10 stores × 50 items, ~913,000 rows, 5 years) using a single *global* model. The point isn't one hero number — it's **doing many-series forecasting correctly**: a real baseline to beat, strictly time-ordered validation, one global model instead of 500 fragile per-series ones, point forecasts *and* calibrated prediction intervals, and honest error metrics on a period the model never saw.

### 🛒 [**→ Open the live interactive dashboard**](https://hashtro9-rgb.github.io/retail-demand-forecasting/)

[![Retail demand forecasting dashboard](dashboard_preview.png)](https://hashtro9-rgb.github.io/retail-demand-forecasting/)

*A dark "market-terminal" dashboard — no-scroll, **5 tabs / 15 interactive charts** (Demand & Trend · Seasonality · Hierarchy · Forecast & Models · Diagnostics) with hover tooltips, a store-item series picker, and a heatmap colour-mode toggle. Built with Chart.js. Click the image to explore it live.*

---

## TL;DR — the results

- **A single global gradient-boosting model forecasts all 500 series** at a 90-day horizon with **SMAPE 12.52 / MAE 5.94**, beating the seasonal-naïve baseline by **32.6%** (SMAPE) and the strong annual-naïve baseline by **29.9%**.
- **Hierarchy pays off:** forecasting *total* demand is far more accurate (**SMAPE 1.52**) than the mean per-series error (**12.52**) — idiosyncratic item noise cancels on aggregation, exactly as hierarchical-forecasting theory predicts.
- **Calibrated 80% prediction intervals:** raw quantile models covered 78.4%; after **conformalized quantile regression**, empirical coverage hit **81.0%** — essentially bang-on the 80% target.
- **The demand has strong, quantified structure:** **+7.8%/yr** growth (7.94M → 10.73M units), a **+23.3%** weekend lift (Sunday peak), and a **+88.6%** July-vs-January seasonal swing.

## Model scorecard — 90-day holdout (2017-10-03 → 2017-12-31, all 500 series)

| Model | MAE | RMSE | MAPE | SMAPE |
|---|---:|---:|---:|---:|
| Seasonal-naïve (t-7, "same weekday last week") | 9.07 | 12.05 | 19.90% | 18.57 |
| Annual-naïve (t-364, "same day last year") | 8.35 | 10.90 | 17.69% | 17.87 |
| Day-of-week climatology | 9.18 | 11.86 | 18.15% | 18.02 |
| **Global gradient boosting** | **5.94** | **7.68** | **13.27%** | **12.52** |

Stability check — a 3-origin expanding-window backtest gives GBM SMAPE **11.0 / 11.1 / 12.5** vs seasonal-naïve **15.7 / 15.6 / 18.6**, so the win holds across time, not just on one lucky split.

---

## The procedure (how it was built)

### 1. Data hygiene
913,000 rows, 500 series each with exactly 1,826 daily observations (2013–2017), no nulls. Verified every series is complete and gap-free before modelling — with lag features, a single missing day silently corrupts every lag that crosses it.

### 2. Understand the structure (EDA)
Quantified the three signals that *are* the forecast:
- **Trend:** total demand grows **+7.8%/yr** (compounded 2013→2017).
- **Weekly:** Sunday peak, weekends run **+23.3%** above weekdays (~50% peak-to-trough day-of-week swing).
- **Yearly:** summer peak — **July is +88.6% above January**.
- **Hierarchy:** the 500 series are heterogeneous (biggest: Store 2, Item 15); mean daily demand ≈ 52 units but varies widely across items and stores.

### 3. Feature engineering — one global model, leakage-free
Instead of 500 separate models, a **single model learns across all series** using features that identify each series and encode time:
- **Calendar:** day-of-week, month, day-of-year, is_weekend, year.
- **Fourier terms:** weekly + yearly cycles as smooth sine/cosine pairs.
- **Lags:** t-7, t-14, t-364 (last week, two weeks, last year).
- **Rolling means:** 7-day and 28-day.
- **Series identity:** store and item (target-encoded on the training slice only).

**The leakage guard:** for a 90-day-ahead forecast, *every* lag and rolling feature references ≥90 days back, so all 34 features are known at forecast time. That's what makes scoring the holdout equivalent to honest walk-forward forecasting.

### 4. Models — a ladder, not a single hero
A model is only impressive relative to the baseline it beats, so three references were built first: **seasonal-naïve (t-7)**, **annual-naïve (t-364)**, and **day-of-week climatology**. The main model is a global **`HistGradientBoostingRegressor`** trained across all series — it captures non-linear interactions (item × weekday × season) that per-series naïves can't.

### 5. Validation — strictly time-ordered
Train on 2013 → mid-2017, **hold out the final 90 days** (never shuffled). Metrics reported four ways — **MAE, RMSE, MAPE, and SMAPE** (the competition metric) — plus the aggregate-vs-series-level comparison and a 3-origin rolling backtest.

### 6. Prediction intervals — quantified *and* calibrated
Separate quantile models (`loss="quantile"`) produce a P10–P90 band; **conformalized quantile regression** then calibrates the band width on held-out data. Reported the raw under-coverage (78.4%) *before* the fix (81.0%) rather than assuming the band was right.

### 7. Diagnostics
Residuals over the holdout and by day-of-week (no weekday-specific bias remaining), feature importance, and the distribution of error across all 500 series.

---

## Selected charts

| Total demand & growth | Model bake-off | Forecast with interval band |
|---|---|---|
| ![total demand](charts/01_total_demand_over_time.png) | ![model comparison](charts/08_model_comparison.png) | ![sample forecast](charts/06_forecast_sample_series.png) |

All 11 figures are in [`charts/`](charts/); the full narrative is in **[analysis/FINDINGS.md](analysis/FINDINGS.md)**.

## Reproduce it

```bash
pip install -r requirements.txt
python analysis/retail_forecast.py
```

Runs top-to-bottom (`random_state=42`): cleans the data, runs EDA, engineers the 34 leakage-safe features, trains all four models, backtests, saves 11 charts to `charts/`, dumps `analysis/dashboard_data.json`, generates `analysis/FINDINGS.md`, and re-injects the data block into `index.html`. One command, fully reproducible (~10 min).

## Structure

```
retail-demand-forecasting/
├── README.md
├── index.html                   # dark "market-terminal" dashboard (5 tabs, Chart.js CDN)
├── dashboard_preview.png        # dashboard hero screenshot
├── requirements.txt
├── data/
│   └── store_item_demand.csv    # 913k rows, 500 daily series
├── analysis/
│   ├── retail_forecast.py       # one reproducible pipeline
│   ├── FINDINGS.md              # generated by the script
│   └── dashboard_data.json      # generated by the script
└── charts/                      # 11 PNGs, generated
```

## Skills demonstrated
Hierarchical / many-series forecasting · global modelling · leakage-safe feature engineering (lags, Fourier, target encoding) · gradient boosting · time-series cross-validation & rolling backtests · quantile + **conformal** prediction intervals · SMAPE/MAE/RMSE evaluation · interactive dashboard design (Chart.js).

## Future work
A gradient-boosting global model is the pragmatic strong baseline; hierarchical reconciliation (MinT), LightGBM with native categoricals, or a global deep model (N-BEATS / Temporal Fusion Transformer) could add marginal gains.

---

*Data: [Kaggle — Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only). Licensed MIT © 2026 Gabriel Alegre Caña.*
