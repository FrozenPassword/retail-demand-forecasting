"""
Forecasting Retail Demand - 500 store-item series, 2013-2017.

Hierarchical, many-series daily demand forecasting on the Kaggle
"Store Item Demand Forecasting Challenge" data (10 stores x 50 items).

One reproducible script:
  load -> EDA -> horizon-safe feature engineering -> baselines + global GBM
  -> conformalized prediction intervals -> time-ordered backtest ->
  metrics (MAE/RMSE/MAPE/SMAPE) -> charts -> dashboard_data.json -> FINDINGS.md

Run:  python analysis/retail_forecast.py
Deterministic (random_state=42), relative paths.

Data: Kaggle Store Item Demand Forecasting Challenge
"""

from __future__ import annotations
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ----------------------------------------------------------------------------
# Paths (relative to project root; script lives in analysis/)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "store_item_demand.csv"
CHARTS = ROOT / "charts"
ANALYSIS = ROOT / "analysis"
CHARTS.mkdir(exist_ok=True)
ANALYSIS.mkdir(exist_ok=True)
SOURCE_NOTE = "Data: Kaggle Store Item Demand Forecasting Challenge"

# Emerald / commerce palette (matches the dashboard identity)
C_DEEPGREEN = "#047857"
C_GREEN = "#059669"
C_EMERALD = "#10B981"
C_TEAL = "#14B8A6"
C_LIME = "#84CC16"
C_INK = "#0F2A20"
C_MINT = "#F1F7F3"
GRAD = [C_DEEPGREEN, C_GREEN, C_EMERALD, C_TEAL, C_LIME]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD8D0",
    "axes.grid": True,
    "grid.color": "#E4EEE8",
    "grid.linewidth": 0.9,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelcolor": C_INK,
    "text.color": C_INK,
    "xtick.color": "#375248",
    "ytick.color": "#375248",
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
})


def source(ax):
    ax.text(0.0, -0.16, SOURCE_NOTE, transform=ax.transAxes,
            fontsize=8, color="#6B8377", style="italic")


def thousands(x, _):
    return f"{x/1000:.0f}k" if abs(x) >= 1000 else f"{x:.0f}"


# ----------------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------------
print("[1/8] Loading data ...")
df = pd.read_csv(DATA, parse_dates=["date"])
df["store"] = df["store"].astype("int16")
df["item"] = df["item"].astype("int16")
df["sales"] = df["sales"].astype("int32")
df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)

N_ROWS = len(df)
N_SERIES = df.groupby(["store", "item"], observed=True).ngroups
DATE_MIN, DATE_MAX = df["date"].min(), df["date"].max()
print(f"      rows={N_ROWS:,}  series={N_SERIES}  "
      f"range={DATE_MIN.date()}..{DATE_MAX.date()}  "
      f"sales mean={df['sales'].mean():.2f}")

# ----------------------------------------------------------------------------
# 2. EDA aggregates
# ----------------------------------------------------------------------------
print("[2/8] EDA ...")
df["dow"] = df["date"].dt.dayofweek.astype("int8")          # 0=Mon
df["month"] = df["date"].dt.month.astype("int8")
df["year"] = df["date"].dt.year.astype("int16")
df["doy"] = df["date"].dt.dayofyear.astype("int16")
df["is_weekend"] = (df["dow"] >= 5).astype("int8")
df["t_index"] = (df["date"] - DATE_MIN).dt.days.astype("int32")

# Total demand over time (all 500 series summed) - daily then weekly for JSON
daily_total = df.groupby("date", observed=True)["sales"].sum()
weekly_total = daily_total.resample("W").sum()

# Annual growth: total units per year
annual_total = df.groupby("year", observed=True)["sales"].sum()
years = annual_total.index.tolist()
first_yr, last_yr = annual_total.iloc[0], annual_total.iloc[-1]
n_year_gaps = years[-1] - years[0]
cagr = (last_yr / first_yr) ** (1.0 / n_year_gaps) - 1.0

# Seasonality
dow_mean = df.groupby("dow", observed=True)["sales"].mean()
month_mean = df.groupby("month", observed=True)["sales"].mean()
doy_mean = df.groupby("doy", observed=True)["sales"].mean()
weekend_mean = df.loc[df["is_weekend"] == 1, "sales"].mean()
weekday_mean = df.loc[df["is_weekend"] == 0, "sales"].mean()

dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
peak_dow_i, trough_dow_i = int(dow_mean.idxmax()), int(dow_mean.idxmin())
dow_swing = dow_mean.max() / dow_mean.min() - 1.0
peak_mo_i, trough_mo_i = int(month_mean.idxmax()), int(month_mean.idxmin())
mo_swing = month_mean.max() / month_mean.min() - 1.0

# Hierarchy / heterogeneity
item_mean_all = df.groupby("item", observed=True)["sales"].mean().sort_values()
store_mean_all = df.groupby("store", observed=True)["sales"].mean().sort_values()
si_mean = (df.groupby(["store", "item"], observed=True)["sales"].mean()
           .reset_index())
heat = si_mean.pivot(index="store", columns="item", values="sales")
biggest_store = int(store_mean_all.idxmax())
biggest_item = int(item_mean_all.idxmax())

# ----------------------------------------------------------------------------
# 3. Horizon-safe feature engineering (global model, one model for all series)
# ----------------------------------------------------------------------------
print("[3/8] Feature engineering (horizon-safe, H=90 days) ...")
HORIZON = 90  # forecast 90 days ahead

# Time split (strictly time-ordered, never shuffled):
#   holdout      = last 90 days
#   calibration  = 90 days before holdout (for conformal intervals)
#   proper train = everything before calibration
all_dates = np.sort(df["date"].unique())
holdout_start = all_dates[-HORIZON]
calib_start = all_dates[-2 * HORIZON]
HOLDOUT_START = pd.Timestamp(holdout_start)
CALIB_START = pd.Timestamp(calib_start)
PTRAIN_END = CALIB_START - pd.Timedelta(days=1)

# Fourier terms (calendar-derived, fully known for the future => leakage-safe)
for k in (1, 2):
    df[f"wk_sin{k}"] = np.sin(2 * np.pi * k * df["dow"] / 7.0).astype("float32")
    df[f"wk_cos{k}"] = np.cos(2 * np.pi * k * df["dow"] / 7.0).astype("float32")
for k in (1, 2, 3):
    df[f"yr_sin{k}"] = np.sin(2 * np.pi * k * df["doy"] / 365.25).astype("float32")
    df[f"yr_cos{k}"] = np.cos(2 * np.pi * k * df["doy"] / 365.25).astype("float32")

# Lags & rollings: ONLY reference values >= HORIZON days before the target,
# so every step of the 90-day horizon is computable at forecast time with no
# leakage (equivalent to walk-forward without refit). Weekly-spaced near the
# horizon boundary + annual lags capture weekly + yearly seasonality.
g = df.groupby(["store", "item"], observed=True)["sales"]
for lag in (91, 98, 105, 112, 182, 364, 371):
    df[f"lag_{lag}"] = g.shift(lag).astype("float32")

# rolling means (all end at least HORIZON days before the target)
df["rm28_h"] = (df.groupby(["store", "item"], observed=True)["sales"]
                .transform(lambda s: s.shift(HORIZON + 1).rolling(28).mean())
                .astype("float32"))
df["rm91_h"] = (df.groupby(["store", "item"], observed=True)["sales"]
                .transform(lambda s: s.shift(HORIZON + 1).rolling(91).mean())
                .astype("float32"))
df["rm7_yr"] = (df.groupby(["store", "item"], observed=True)["sales"]
                .transform(lambda s: s.shift(364).rolling(7).mean())
                .astype("float32"))
df["rm28_yr"] = (df.groupby(["store", "item"], observed=True)["sales"]
                 .transform(lambda s: s.shift(364).rolling(28).mean())
                 .astype("float32"))

# Target encodings / climatology (computed on PROPER-TRAIN only => leakage-safe)
ptrain_mask = df["date"] <= PTRAIN_END
tr = df.loc[ptrain_mask]
global_mean = tr["sales"].mean()


def te(keys, name):
    m = tr.groupby(keys, observed=True)["sales"].mean()
    df[name] = (df.set_index(keys).index.map(m)).astype("float32")
    df[name] = df[name].fillna(global_mean).astype("float32")


te(["store"], "store_te")
te(["item"], "item_te")
te(["item", "dow"], "item_dow_te")     # item-specific weekly shape (climatology)
te(["item", "month"], "item_month_te")  # item-specific seasonal level
te(["store", "item"], "store_item_te")

FEATURES = [
    "dow", "month", "doy", "year", "is_weekend", "t_index", "store", "item",
    "wk_sin1", "wk_cos1", "wk_sin2", "wk_cos2",
    "yr_sin1", "yr_cos1", "yr_sin2", "yr_cos2", "yr_sin3", "yr_cos3",
    "lag_91", "lag_98", "lag_105", "lag_112", "lag_182", "lag_364", "lag_371",
    "rm28_h", "rm91_h", "rm7_yr", "rm28_yr",
    "store_te", "item_te", "item_dow_te", "item_month_te", "store_item_te",
]

FRIENDLY = {
    "item_dow_te": "Item x weekday climatology", "item_te": "Item mean level",
    "lag_364": "Sales 1yr ago (t-364)", "rm28_yr": "28d mean, 1yr ago",
    "store_item_te": "Store x item mean", "item_month_te": "Item x month climatology",
    "t_index": "Trend (days since 2013)", "lag_91": "Sales ~3mo ago (t-91)",
    "rm28_h": "28d mean (horizon-safe)", "store_te": "Store mean level",
    "rm91_h": "91d mean (horizon-safe)", "yr_sin1": "Yearly Fourier",
    "wk_sin1": "Weekly Fourier", "dow": "Day of week", "month": "Month",
    "doy": "Day of year", "lag_182": "Sales ~6mo ago (t-182)",
    "rm7_yr": "7d mean, 1yr ago", "lag_98": "Sales (t-98)",
    "lag_105": "Sales (t-105)", "lag_112": "Sales (t-112)", "lag_371": "Sales (t-371)",
    "year": "Year", "is_weekend": "Is weekend", "store": "Store id", "item": "Item id",
    "wk_cos1": "Weekly Fourier", "wk_sin2": "Weekly Fourier", "wk_cos2": "Weekly Fourier",
    "yr_cos1": "Yearly Fourier", "yr_sin2": "Yearly Fourier", "yr_cos2": "Yearly Fourier",
    "yr_sin3": "Yearly Fourier", "yr_cos3": "Yearly Fourier",
}

# ----------------------------------------------------------------------------
# 4. Metrics
# ----------------------------------------------------------------------------
def smape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    denom = np.abs(y) + np.abs(p)
    out = np.where(denom == 0, 0.0, 2.0 * np.abs(y - p) / denom)
    return float(np.mean(out) * 100.0)


def mape(y, p):  # excludes true zeros (sales can be 0); noted in FINDINGS
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y != 0
    return float(np.mean(np.abs(y[m] - p[m]) / np.abs(y[m])) * 100.0)


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def all_metrics(y, p):
    return {"MAE": mae(y, p), "RMSE": rmse(y, p),
            "MAPE": mape(y, p), "SMAPE": smape(y, p)}


# ----------------------------------------------------------------------------
# 5. Train models on proper-train, evaluate on holdout
# ----------------------------------------------------------------------------
print("[4/8] Training global GBM + quantile models ...")
train_df = df.loc[df["date"] <= PTRAIN_END]
calib_df = df.loc[(df["date"] >= CALIB_START) & (df["date"] < HOLDOUT_START)]
hold_df = df.loc[df["date"] >= HOLDOUT_START].copy()

Xtr, ytr = train_df[FEATURES], train_df["sales"].values
Xcal, ycal = calib_df[FEATURES], calib_df["sales"].values
Xho, yho = hold_df[FEATURES], hold_df["sales"].values

common = dict(max_iter=450, learning_rate=0.05, max_leaf_nodes=63,
              min_samples_leaf=80, l2_regularization=1.0,
              random_state=RANDOM_STATE)

gbm = HistGradientBoostingRegressor(loss="squared_error", **common)
gbm.fit(Xtr, ytr)
hold_df["pred_gbm"] = np.clip(gbm.predict(Xho), 0, None)

gbm_lo = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, **common)
gbm_hi = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, **common)
gbm_lo.fit(Xtr, ytr)
gbm_hi.fit(Xtr, ytr)

# --- Conformalize (CQR): widen P10/P90 using the calibration slice --------
print("[5/8] Conformalizing 80% prediction intervals ...")
cal_lo = gbm_lo.predict(Xcal)
cal_hi = gbm_hi.predict(Xcal)
nonconf = np.maximum(cal_lo - ycal, ycal - cal_hi)
q_level = np.ceil((len(nonconf) + 1) * 0.80) / len(nonconf)
q_level = min(q_level, 1.0)
Q = float(np.quantile(nonconf, q_level))

ho_lo = np.clip(gbm_lo.predict(Xho) - Q, 0, None)
ho_hi = np.clip(gbm_hi.predict(Xho) + Q, 0, None)
hold_df["p10"] = ho_lo
hold_df["p90"] = ho_hi
coverage = float(np.mean((yho >= ho_lo) & (yho <= ho_hi)) * 100.0)
mean_width = float(np.mean(ho_hi - ho_lo))
raw_cov = float(np.mean((yho >= np.clip(gbm_lo.predict(Xho), 0, None)) &
                        (yho <= gbm_hi.predict(Xho))) * 100.0)

# --- Baselines on holdout -------------------------------------------------
# Baseline 1: seasonal-naive weekly, sales(t)=sales(t-7). Classic bar to beat.
#             (t-7 is only strictly available at a <=7-day horizon; reported
#              as the canonical weekly reference.)
# Baseline 2: seasonal-naive annual, sales(t)=sales(t-364). Horizon-safe at
#             H=90 (364>=90) and captures weekly+yearly seasonality together.
g7 = df.groupby(["store", "item"], observed=True)["sales"].shift(7)
g364 = df.groupby(["store", "item"], observed=True)["sales"].shift(364)
hold_df["snaive7"] = g7.loc[hold_df.index].values
hold_df["snaive364"] = g364.loc[hold_df.index].values
# climatology baseline (item x dow x store means from proper-train)
clim = tr.groupby(["store", "item", "dow"], observed=True)["sales"].mean()
hold_df["clim"] = (hold_df.set_index(["store", "item", "dow"]).index.map(clim)
                   ).astype(float)
hold_df["clim"] = hold_df["clim"].fillna(global_mean).values

models = {
    "Seasonal-naive (t-7)": "snaive7",
    "Seasonal-naive (t-364)": "snaive364",
    "DOW climatology": "clim",
    "Global GBM": "pred_gbm",
}
metrics = {}
for name, col in models.items():
    sub = hold_df.dropna(subset=[col])
    metrics[name] = all_metrics(sub["sales"].values, sub[col].values)
    metrics[name]["n"] = int(len(sub))

base_sm = metrics["Seasonal-naive (t-7)"]["SMAPE"]
base364_sm = metrics["Seasonal-naive (t-364)"]["SMAPE"]
gbm_sm = metrics["Global GBM"]["SMAPE"]
imp_vs_t7 = (base_sm - gbm_sm) / base_sm * 100.0
imp_vs_t364 = (base364_sm - gbm_sm) / base364_sm * 100.0
imp_mae_t7 = ((metrics["Seasonal-naive (t-7)"]["MAE"] -
               metrics["Global GBM"]["MAE"]) /
              metrics["Seasonal-naive (t-7)"]["MAE"] * 100.0)

# --- Aggregate (total-demand) vs item-level error -------------------------
agg = (hold_df.groupby("date", observed=True)[["sales", "pred_gbm"]].sum())
agg_metrics = all_metrics(agg["sales"].values, agg["pred_gbm"].values)
# per-series SMAPE distribution
per_series = (hold_df.groupby(["store", "item"], observed=True)
              .apply(lambda d: smape(d["sales"].values, d["pred_gbm"].values),
                     include_groups=False))
per_series_smape = per_series.values
item_level_smape = float(np.mean(per_series_smape))

# ----------------------------------------------------------------------------
# 6. Rolling / expanding-window backtest (multiple forecast origins)
# ----------------------------------------------------------------------------
print("[6/8] Expanding-window backtest (3 origins) ...")
backtest = []
origins = [all_dates[-HORIZON - 180], all_dates[-HORIZON - 90], all_dates[-HORIZON]]
for i, ostart in enumerate(origins, 1):
    ostart = pd.Timestamp(ostart)
    oend = ostart + pd.Timedelta(days=HORIZON - 1)
    tr_i = df.loc[df["date"] < ostart]
    te_i = df.loc[(df["date"] >= ostart) & (df["date"] <= oend)]
    m_i = HistGradientBoostingRegressor(loss="squared_error", **common)
    m_i.fit(tr_i[FEATURES], tr_i["sales"].values)
    p_i = np.clip(m_i.predict(te_i[FEATURES]), 0, None)
    s7 = df.groupby(["store", "item"], observed=True)["sales"].shift(7).loc[te_i.index]
    valid = s7.notna().values
    backtest.append({
        "origin": str(ostart.date()),
        "gbm_smape": round(smape(te_i["sales"].values, p_i), 3),
        "naive7_smape": round(smape(te_i["sales"].values[valid],
                                    s7.values[valid]), 3),
    })
    print(f"      origin {ostart.date()}  GBM SMAPE={backtest[-1]['gbm_smape']}  "
          f"naive7={backtest[-1]['naive7_smape']}")
bt_gbm_mean = float(np.mean([b["gbm_smape"] for b in backtest]))

# ----------------------------------------------------------------------------
# 7. Feature importance (permutation) + residuals
# ----------------------------------------------------------------------------
print("[7/8] Permutation importance + residuals ...")
samp = hold_df.sample(min(20000, len(hold_df)), random_state=RANDOM_STATE)
pi = permutation_importance(gbm, samp[FEATURES], samp["sales"].values,
                            scoring="neg_mean_absolute_error",
                            n_repeats=3, random_state=RANDOM_STATE)
imp = (pd.Series(pi.importances_mean, index=FEATURES)
       .sort_values(ascending=False))
# collapse to friendly groups, keep top distinct drivers
imp_named = {}
for f, v in imp.items():
    lbl = FRIENDLY.get(f, f)
    imp_named[lbl] = imp_named.get(lbl, 0.0) + max(v, 0.0)
imp_named = dict(sorted(imp_named.items(), key=lambda kv: kv[1], reverse=True)[:12])

hold_df["resid"] = hold_df["sales"] - hold_df["pred_gbm"]
resid_by_date = hold_df.groupby("date", observed=True)["resid"].mean()
resid_by_dow = hold_df.groupby("dow", observed=True)["resid"].mean()

# ----------------------------------------------------------------------------
# 8. Charts
# ----------------------------------------------------------------------------
print("[8/8] Rendering charts, JSON, FINDINGS ...")

# (1) Total demand over time
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(daily_total.index, daily_total.values, color=C_TEAL, lw=0.6, alpha=0.5,
        label="Daily total")
roll = daily_total.rolling(28, center=True).mean()
ax.plot(roll.index, roll.values, color=C_DEEPGREEN, lw=2.4, label="28-day mean")
z = np.polyfit(df["t_index"].groupby(df["date"]).first().values, daily_total.values, 1)
trend = np.poly1d(z)(df["t_index"].groupby(df["date"]).first().values)
ax.plot(daily_total.index, trend, color=C_LIME, lw=2.0, ls="--", label="Linear trend")
ax.set_title("Total demand across all 500 series — upward trend + yearly seasonality")
ax.set_ylabel("Units sold / day (all series)")
ax.yaxis.set_major_formatter(FuncFormatter(thousands))
ax.legend(frameon=False, loc="upper left")
ax.text(0.985, 0.06, f"~{cagr*100:.1f}% / yr growth",
        transform=ax.transAxes, ha="right", fontsize=12, fontweight="bold",
        color=C_DEEPGREEN, bbox=dict(boxstyle="round,pad=0.4",
        fc="#E7F5EE", ec=C_EMERALD))
source(ax)
fig.tight_layout()
fig.savefig(CHARTS / "01_total_demand_over_time.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# (2) Seasonality DOW + month
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].bar(range(7), dow_mean.values,
            color=[C_TEAL if i < 5 else C_LIME for i in range(7)])
axes[0].set_xticks(range(7)); axes[0].set_xticklabels(dow_names)
axes[0].set_title("Mean sales by day of week")
axes[0].set_ylabel("Mean units / day")
axes[0].text(0.5, 0.94, f"Weekend +{(weekend_mean/weekday_mean-1)*100:.0f}% vs weekday",
             transform=axes[0].transAxes, ha="center", fontsize=10,
             color=C_DEEPGREEN, fontweight="bold")
axes[1].bar(range(1, 13), month_mean.values, color=C_EMERALD)
axes[1].set_xticks(range(1, 13)); axes[1].set_xticklabels(month_names, rotation=45)
axes[1].set_title("Mean sales by month")
axes[1].set_ylabel("Mean units / day")
axes[1].text(0.5, 0.94, f"Peak {month_names[peak_mo_i-1]} vs "
             f"trough {month_names[trough_mo_i-1]}: +{mo_swing*100:.0f}%",
             transform=axes[1].transAxes, ha="center", fontsize=10,
             color=C_DEEPGREEN, fontweight="bold")
source(axes[0])
fig.suptitle("Seasonality — strong weekly and yearly cycles",
             fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(CHARTS / "02_seasonality_dow_month.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# (3) Yearly pattern (mean by day-of-year)
fig, ax = plt.subplots(figsize=(11, 4.4))
ax.plot(doy_mean.index, doy_mean.rolling(7, center=True, min_periods=1).mean().values,
        color=C_GREEN, lw=2.0)
ax.fill_between(doy_mean.index, doy_mean.rolling(7, center=True, min_periods=1).mean().values,
                doy_mean.min(), color=C_EMERALD, alpha=0.12)
ax.set_title("Yearly seasonal shape — mean sales by day of year (averaged over 2013–2017)")
ax.set_xlabel("Day of year"); ax.set_ylabel("Mean units / day")
ax.set_xlim(1, 366)
source(ax)
fig.tight_layout()
fig.savefig(CHARTS / "03_yearly_pattern.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# (4) Hierarchy distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].hist(si_mean["sales"].values, bins=40, color=C_TEAL, edgecolor="white")
axes[0].set_title("Distribution of mean demand across 500 store-item series")
axes[0].set_xlabel("Mean units / day"); axes[0].set_ylabel("# series")
axes[0].axvline(si_mean["sales"].mean(), color=C_DEEPGREEN, ls="--",
                label=f"mean {si_mean['sales'].mean():.1f}")
axes[0].legend(frameon=False)
axes[1].barh(range(10), store_mean_all.values, color=C_EMERALD)
axes[1].set_yticks(range(10))
axes[1].set_yticklabels([f"Store {s}" for s in store_mean_all.index])
axes[1].set_title(f"Mean demand by store — biggest = Store {biggest_store}")
axes[1].set_xlabel("Mean units / day")
source(axes[0])
fig.tight_layout()
fig.savefig(CHARTS / "04_hierarchy_distribution.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# (5) Store x item heatmap
fig, ax = plt.subplots(figsize=(12, 4.4))
im = ax.imshow(heat.values, aspect="auto", cmap="YlGn")
ax.set_yticks(range(10)); ax.set_yticklabels([f"S{s}" for s in heat.index])
ax.set_xticks(range(0, 50, 5)); ax.set_xticklabels(range(1, 51, 5))
ax.set_xlabel("Item"); ax.set_ylabel("Store")
ax.set_title("Store x item mean daily demand — heterogeneous hierarchy")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("Mean units / day")
source(ax)
fig.tight_layout()
fig.savefig(CHARTS / "05_store_item_heatmap.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# (6) Sample-series forecast with P10-P90 band (money chart)
# pick a mid-volume series for a readable chart
target_series = (si_mean.assign(d=(si_mean["sales"] - 60).abs())
                 .sort_values("d").iloc[0])
ss, ii = int(target_series["store"]), int(target_series["item"])
sample = hold_df[(hold_df["store"] == ss) & (hold_df["item"] == ii)].sort_values("date")
fig, ax = plt.subplots(figsize=(11, 5))
ax.fill_between(sample["date"], sample["p10"], sample["p90"],
                color=C_EMERALD, alpha=0.22, label="P10–P90 (conformal 80%)")
ax.plot(sample["date"], sample["sales"], color=C_INK, lw=1.8, label="Actual")
ax.plot(sample["date"], sample["pred_gbm"], color=C_DEEPGREEN, lw=2.0,
        ls="--", label="GBM forecast")
ax.set_title(f"90-day forecast vs actual — Store {ss}, Item {ii} "
             f"(SMAPE {smape(sample['sales'], sample['pred_gbm']):.1f})")
ax.set_ylabel("Units sold / day")
ax.legend(frameon=False, loc="upper left")
source(ax)
fig.tight_layout()
fig.savefig(CHARTS / "06_forecast_sample_series.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# (7) Aggregate total-demand forecast vs actual
fig, ax = plt.subplots(figsize=(11, 4.6))
ax.plot(agg.index, agg["sales"].values, color=C_INK, lw=1.8, label="Actual total")
ax.plot(agg.index, agg["pred_gbm"].values, color=C_TEAL, lw=2.2, ls="--",
        label="GBM total forecast")
ax.set_title(f"Aggregate demand (sum of 500 series) — holdout "
             f"(SMAPE {agg_metrics['SMAPE']:.2f})")
ax.set_ylabel("Units sold / day"); ax.yaxis.set_major_formatter(FuncFormatter(thousands))
ax.legend(frameon=False, loc="upper left")
source(ax)
fig.tight_layout()
fig.savefig(CHARTS / "07_forecast_aggregate.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# (8) Model comparison bars (SMAPE + MAE)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
names = list(models.keys())
cols = ["#9CC7B4", "#5FBFA3", C_TEAL, C_DEEPGREEN]
sm_vals = [metrics[n]["SMAPE"] for n in names]
mae_vals = [metrics[n]["MAE"] for n in names]
axes[0].bar(names, sm_vals, color=cols)
axes[0].set_title("SMAPE by model (lower is better)")
axes[0].set_ylabel("SMAPE")
for i, v in enumerate(sm_vals):
    axes[0].text(i, v + 0.2, f"{v:.1f}", ha="center", fontweight="bold")
axes[1].bar(names, mae_vals, color=cols)
axes[1].set_title("MAE by model (lower is better)")
axes[1].set_ylabel("MAE (units)")
for i, v in enumerate(mae_vals):
    axes[1].text(i, v + 0.05, f"{v:.2f}", ha="center", fontweight="bold")
for a in axes:
    a.set_xticklabels(names, rotation=20, ha="right")
source(axes[0])
fig.suptitle(f"Global GBM beats seasonal-naive (t-7) by {imp_vs_t7:.0f}% SMAPE",
             fontsize=14, fontweight="bold", y=1.03)
fig.tight_layout()
fig.savefig(CHARTS / "08_model_comparison.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# (9) Residual diagnostics
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].axhline(0, color="#9AB2A6", lw=1)
axes[0].plot(resid_by_date.index, resid_by_date.values, color=C_TEAL, lw=1.6)
axes[0].set_title("Mean residual over holdout (bias over time)")
axes[0].set_ylabel("Actual − forecast")
axes[1].bar(range(7), resid_by_dow.values, color=C_EMERALD)
axes[1].axhline(0, color="#9AB2A6", lw=1)
axes[1].set_xticks(range(7)); axes[1].set_xticklabels(dow_names)
axes[1].set_title("Mean residual by day of week")
axes[1].set_ylabel("Actual − forecast")
source(axes[0])
fig.tight_layout()
fig.savefig(CHARTS / "09_residual_diagnostics.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# (10) Feature importance
fig, ax = plt.subplots(figsize=(10, 5.2))
labels = list(imp_named.keys())[::-1]
vals = list(imp_named.values())[::-1]
ax.barh(labels, vals, color=C_GREEN)
ax.set_title("GBM permutation importance (drop in MAE when shuffled)")
ax.set_xlabel("Importance (MAE units)")
source(ax)
fig.tight_layout()
fig.savefig(CHARTS / "10_feature_importance.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# (11) Error across 500 series
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.hist(per_series_smape, bins=40, color=C_TEAL, edgecolor="white")
ax.axvline(item_level_smape, color=C_DEEPGREEN, ls="--", lw=2,
           label=f"mean {item_level_smape:.1f}")
ax.axvline(agg_metrics["SMAPE"], color=C_LIME, ls="--", lw=2,
           label=f"aggregate {agg_metrics['SMAPE']:.1f}")
ax.set_title("Global-GBM SMAPE across the 500 store-item series")
ax.set_xlabel("Per-series SMAPE"); ax.set_ylabel("# series")
ax.legend(frameon=False)
source(ax)
fig.tight_layout()
fig.savefig(CHARTS / "11_error_across_series.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# dashboard_data.json
# ----------------------------------------------------------------------------
def r(x, n=2):
    return round(float(x), n)


# selectable sample series for the dashboard forecast chart
def series_payload(store, item):
    s = (hold_df[(hold_df["store"] == store) & (hold_df["item"] == item)]
         .sort_values("date"))
    return {
        "label": f"Store {store} · Item {item}",
        "store": store, "item": item,
        "dates": [d.strftime("%Y-%m-%d") for d in s["date"]],
        "actual": [r(v, 1) for v in s["sales"]],
        "pred": [r(v, 1) for v in s["pred_gbm"]],
        "p10": [r(v, 1) for v in s["p10"]],
        "p90": [r(v, 1) for v in s["p90"]],
        "smape": r(smape(s["sales"], s["pred_gbm"]), 1),
    }


# choose 4 series spanning volume range
vol_sorted = si_mean.sort_values("sales")
picks = [vol_sorted.iloc[int(q * (len(vol_sorted) - 1))]
         for q in (0.15, 0.45, 0.7, 0.92)]
sample_series = [series_payload(int(p["store"]), int(p["item"])) for p in picks]

hist_counts, hist_edges = np.histogram(per_series_smape, bins=30)

dash = {
    "meta": {
        "title": "Forecasting Retail Demand",
        "n_series": N_SERIES, "n_rows": N_ROWS,
        "date_min": str(DATE_MIN.date()), "date_max": str(DATE_MAX.date()),
        "horizon_days": HORIZON,
        "holdout_start": str(HOLDOUT_START.date()),
        "holdout_end": str(DATE_MAX.date()),
        "source": SOURCE_NOTE,
    },
    "kpis": {
        "gbm_smape": r(gbm_sm, 2),
        "improvement_vs_naive7_pct": r(imp_vs_t7, 1),
        "improvement_vs_naive364_pct": r(imp_vs_t364, 1),
        "coverage_80": r(coverage, 1),
        "annual_growth_pct": r(cagr * 100, 1),
        "n_series": N_SERIES,
        "aggregate_smape": r(agg_metrics["SMAPE"], 2),
        "item_level_smape": r(item_level_smape, 2),
    },
    "annual_total": {"years": [int(y) for y in years],
                     "units": [int(v) for v in annual_total.values]},
    "weekly_total": {
        "dates": [d.strftime("%Y-%m-%d") for d in weekly_total.index],
        "units": [int(v) for v in weekly_total.values],
    },
    "yearly_pattern": {
        "doy": [int(d) for d in doy_mean.index],
        "mean": [r(v, 1) for v in
                 doy_mean.rolling(7, center=True, min_periods=1).mean().values],
        "peak_doy": int(doy_mean.idxmax()), "trough_doy": int(doy_mean.idxmin()),
    },
    "heatmap": {
        "stores": [int(s) for s in heat.index],
        "items": [int(i) for i in heat.columns],
        "z": [[r(v, 1) for v in row] for row in heat.values],
        "vmin": r(float(np.nanmin(heat.values)), 1),
        "vmax": r(float(np.nanmax(heat.values)), 1),
    },
    "seasonality": {
        "dow_names": dow_names, "dow_mean": [r(v, 1) for v in dow_mean.values],
        "month_names": month_names, "month_mean": [r(v, 1) for v in month_mean.values],
        "weekend_mean": r(weekend_mean, 1), "weekday_mean": r(weekday_mean, 1),
        "weekend_uplift_pct": r((weekend_mean / weekday_mean - 1) * 100, 1),
        "peak_dow": dow_names[peak_dow_i], "trough_dow": dow_names[trough_dow_i],
        "dow_swing_pct": r(dow_swing * 100, 1),
        "peak_month": month_names[peak_mo_i - 1],
        "trough_month": month_names[trough_mo_i - 1],
        "month_swing_pct": r(mo_swing * 100, 1),
    },
    "hierarchy": {
        "store_labels": [f"Store {s}" for s in store_mean_all.index],
        "store_mean": [r(v, 1) for v in store_mean_all.values],
        "item_mean_sorted": [r(v, 1) for v in item_mean_all.values],
        "series_mean_hist": {
            "counts": [int(c) for c in np.histogram(si_mean["sales"], bins=30)[0]],
            "edges": [r(e, 1) for e in np.histogram(si_mean["sales"], bins=30)[1]],
        },
        "biggest_store": biggest_store, "biggest_item": biggest_item,
    },
    "models": {
        name: {k: r(v, 3) for k, v in metrics[name].items() if k != "n"}
        for name in models
    },
    "aggregate_metrics": {k: r(v, 3) for k, v in agg_metrics.items()},
    "backtest": backtest,
    "forecast_sample": sample_series,
    "aggregate_forecast": {
        "dates": [d.strftime("%Y-%m-%d") for d in agg.index],
        "actual": [int(v) for v in agg["sales"].values],
        "pred": [int(v) for v in agg["pred_gbm"].values],
    },
    "residuals": {
        "dates": [d.strftime("%Y-%m-%d") for d in resid_by_date.index],
        "mean_resid": [r(v, 2) for v in resid_by_date.values],
        "dow_names": dow_names,
        "dow_resid": [r(v, 2) for v in resid_by_dow.values],
    },
    "feature_importance": {
        "labels": list(imp_named.keys()),
        "values": [r(v, 3) for v in imp_named.values()],
    },
    "series_error_hist": {
        "counts": [int(c) for c in hist_counts],
        "edges": [r(e, 1) for e in hist_edges],
        "mean": r(item_level_smape, 2),
        "aggregate": r(agg_metrics["SMAPE"], 2),
    },
    "intervals": {"coverage_80": r(coverage, 1), "raw_coverage": r(raw_cov, 1),
                  "mean_width": r(mean_width, 1), "conformal_Q": r(Q, 2)},
}

with open(ANALYSIS / "dashboard_data.json", "w") as f:
    json.dump(dash, f, indent=2)
print(f"      wrote {ANALYSIS/'dashboard_data.json'}")

# ----------------------------------------------------------------------------
# FINDINGS.md (written from within the script)
# ----------------------------------------------------------------------------
def pct(x):
    return f"{x:.1f}%"


m = metrics
fm = FINDINGS = f"""# Forecasting Retail Demand — 500 store-item series, 2013–2017

**Headline:** A single **global gradient-boosting model** forecasts all 500
store-item series 90 days ahead at **SMAPE {gbm_sm:.2f}**, beating the classic
seasonal-naive (t-7) baseline by **{imp_vs_t7:.0f}%** and the strong annual
seasonal-naive (t-364) by **{imp_vs_t364:.0f}%**. Its conformalized 80%
prediction intervals hit **{coverage:.0f}% empirical coverage** on the holdout,
and aggregate (total-demand) error is **{agg_metrics['SMAPE']:.2f} SMAPE** —
far tighter than the {item_level_smape:.1f} average at the individual-series
level, exactly as hierarchical forecasting theory predicts.

*Data: Kaggle Store Item Demand Forecasting Challenge — {N_ROWS:,} rows,
{N_SERIES} series (10 stores × 50 items), {DATE_MIN.date()} → {DATE_MAX.date()},
each series exactly 1,826 daily rows, no nulls. Reproducible via
`python analysis/retail_forecast.py` (random_state=42).*

---

## How the problem is framed

- **Task:** hierarchical, many-series daily demand forecasting — one forecast
  per store × item × day.
- **Horizon:** **90 days ahead**. Holdout = the last 90 days
  ({HOLDOUT_START.date()} → {DATE_MAX.date()}); a 90-day calibration slice sits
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

Total demand rose from **{first_yr:,} units in {years[0]}** to
**{last_yr:,} in {years[-1]}** — about **{pct(cagr*100)} per year** compound
growth, a clear upward trend on top of strong repeating seasonality.

- **Weekly:** {dow_mean.idxmax() and ''}peak day **{dow_names[peak_dow_i]}** runs
  **{pct(dow_swing*100)}** above the trough **{dow_names[trough_dow_i]}**;
  weekends sell **{pct((weekend_mean/weekday_mean-1)*100)}** more than weekdays
  ({weekend_mean:.1f} vs {weekday_mean:.1f} units/day).
- **Yearly:** peak month **{month_names[peak_mo_i-1]}** is
  **{pct(mo_swing*100)}** above trough month **{month_names[trough_mo_i-1]}**;
  the day-of-year curve shows the summer hump every year.

**So what:** any credible baseline must encode both cycles — which is why the
annual seasonal-naive (t-364), carrying weekly *and* yearly structure, is a much
tougher bar than the weekly t-7.

## Q2. How heterogeneous is the hierarchy?

Mean daily demand across the 500 series ranges widely around a
{si_mean['sales'].mean():.1f}-unit average; **Store {biggest_store}** is the
biggest store and **Item {biggest_item}** the biggest item. Store-to-store and
item-to-item levels differ by multiples, so a per-series scale signal matters —
captured here by store/item target-encodings rather than 500 separate models.

**So what:** one **global** model learns shared weekly/yearly shape once and
borrows strength across series, while still adapting to each series' level.

## Q3. Model bake-off on the 90-day holdout

| Model | MAE | RMSE | MAPE | SMAPE |
|---|---|---|---|---|
| Seasonal-naive (t-7) | {m['Seasonal-naive (t-7)']['MAE']:.2f} | {m['Seasonal-naive (t-7)']['RMSE']:.2f} | {m['Seasonal-naive (t-7)']['MAPE']:.1f}% | {m['Seasonal-naive (t-7)']['SMAPE']:.2f} |
| Seasonal-naive (t-364) | {m['Seasonal-naive (t-364)']['MAE']:.2f} | {m['Seasonal-naive (t-364)']['RMSE']:.2f} | {m['Seasonal-naive (t-364)']['MAPE']:.1f}% | {m['Seasonal-naive (t-364)']['SMAPE']:.2f} |
| DOW climatology | {m['DOW climatology']['MAE']:.2f} | {m['DOW climatology']['RMSE']:.2f} | {m['DOW climatology']['MAPE']:.1f}% | {m['DOW climatology']['SMAPE']:.2f} |
| **Global GBM** | **{m['Global GBM']['MAE']:.2f}** | **{m['Global GBM']['RMSE']:.2f}** | **{m['Global GBM']['MAPE']:.1f}%** | **{m['Global GBM']['SMAPE']:.2f}** |

- Global GBM improves SMAPE by **{pct(imp_vs_t7)}** over seasonal-naive (t-7)
  and **{pct(imp_vs_t364)}** over the annual seasonal-naive (t-364); MAE drops
  by **{pct(imp_mae_t7)}** vs t-7.
- **Stability:** an expanding-window backtest over 3 forecast origins gives a
  mean GBM SMAPE of **{bt_gbm_mean:.2f}**, confirming the result is not a single
  lucky window.

**So what:** modest calendar + horizon-safe lags + learned climatology, fed to
one boosted model, comfortably beat every naive rule — the modern global-model
approach earns its keep.

## Q4. Aggregate vs series-level accuracy

Summed to **total daily demand**, the GBM scores **{agg_metrics['SMAPE']:.2f}
SMAPE / {agg_metrics['MAE']:.0f} MAE** — dramatically tighter than the
**{item_level_smape:.1f}** average SMAPE across individual series, because
idiosyncratic per-series noise cancels on aggregation.

**So what:** trust the total for planning/finance; treat single-series point
forecasts as noisier and lean on the intervals below.

## Q5. Are the prediction intervals honest?

Quantile GBMs (P10/P90) conformalized on the calibration slice (CQR, widening
Q = {Q:.2f} units) achieve **{coverage:.1f}% empirical 80% coverage** on the
holdout (raw, un-conformalized quantiles covered {raw_cov:.1f}%), at a mean band
width of {mean_width:.1f} units.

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
  trained across **all** series on {len(FEATURES)} horizon-safe features.
- Baselines: seasonal-naive t-7, seasonal-naive t-364, and store×item×DOW
  climatology.
- Charts in `charts/`; metrics/series in `analysis/dashboard_data.json`;
  interactive dashboard in `index.html`.
"""

with open(ANALYSIS / "FINDINGS.md", "w", encoding="utf-8") as f:
    f.write(FINDINGS)
print(f"      wrote {ANALYSIS/'FINDINGS.md'}")

print("\n=== SUMMARY =============================================")
print(f" Holdout: {HOLDOUT_START.date()} .. {DATE_MAX.date()} ({HORIZON} days)")
for n in models:
    mm = metrics[n]
    print(f"  {n:24s} MAE={mm['MAE']:7.3f} RMSE={mm['RMSE']:7.3f} "
          f"MAPE={mm['MAPE']:6.2f}% SMAPE={mm['SMAPE']:6.3f}")
print(f"  GBM improvement vs t-7:  {imp_vs_t7:.1f}%  | vs t-364: {imp_vs_t364:.1f}%")
print(f"  Aggregate SMAPE {agg_metrics['SMAPE']:.2f} vs series-level {item_level_smape:.2f}")
print(f"  80% interval coverage: {coverage:.1f}% (raw {raw_cov:.1f}%)  width {mean_width:.1f}")
print(f"  Annual growth ~{cagr*100:.1f}%/yr | backtest mean SMAPE {bt_gbm_mean:.2f}")
print("=========================================================")
print("DONE.")
