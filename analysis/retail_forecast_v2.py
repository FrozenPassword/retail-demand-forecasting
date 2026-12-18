"""Custom-window retail demand forecasting pipeline.

Generates precomputed forecasts for every valid training cutoff month. The
dashboard lets the user choose a cutoff and an arbitrary 1-12 month forecast
window inside that cutoff's information set.

Outputs:
  analysis/dashboard_data_v2.json  - dashboard payload
  analysis/FINDINGS_v2.md          - human readable logic and results
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "public_2021_2026" / "raw" / "retail_sales_forecast_dataset.csv"
OUT_JSON = ROOT / "analysis" / "dashboard_data_v2.json"
OUT_REPORT = ROOT / "analysis" / "FINDINGS_v2.md"

SOURCE_URL = "https://www.kaggle.com/datasets/mmumairkhattak/retail-sales-forecast-dataset-2026"
SOURCE_LICENSE = "MIT"
HORIZON = 12
MIN_HISTORY = 24
PANEL_END = "2027-12"
RANDOM_STATE = 42
TARGET = "Units_Sold"
DEFAULT_TRAIN_END = "2025-10"
DEFAULT_START = "2025-12"
DEFAULT_END = "2026-11"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def smape(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    denom = np.abs(y) + np.abs(p)
    denom = np.where(denom == 0, 1e-9, denom)
    return float(np.mean(2.0 * np.abs(p - y) / denom) * 100.0)


def round_or_none(x, digits=2):
    if x is None:
        return None
    if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
        return None
    return round(float(x), digits)


def metrics(y, p) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return {"mae": 0.0, "rmse": 0.0, "mape": 0.0, "smape": 0.0, "n": 0}
    nonzero = y != 0
    mape = float(np.mean(np.abs((y[nonzero] - p[nonzero]) / y[nonzero])) * 100.0) if nonzero.any() else 0.0
    return {
        "mae": round(float(mean_absolute_error(y, p)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y, p))), 4),
        "mape": round(mape, 4),
        "smape": round(smape(y, p), 4),
        "n": int(len(y)),
    }


def load_clean():
    df = pd.read_csv(RAW, parse_dates=["Date"])
    info = {
        "raw_rows": int(len(df)),
        "raw_columns": list(df.columns),
        "raw_date_range": [str(df["Date"].min().date()), str(df["Date"].max().date())],
        "raw_sha256": sha256_file(RAW),
    }
    steps = []
    before = len(df)
    df = df.drop_duplicates(subset=["Transaction_ID"])
    steps.append({"rule": "按 Transaction_ID 去重", "rows_removed": before - len(df)})
    before = len(df)
    df = df.dropna(subset=["Date", TARGET, "Sales_Amount"])
    steps.append({"rule": "删除 Date/Units_Sold/Sales_Amount 缺失行", "rows_removed": before - len(df)})
    before = len(df)
    df = df[df[TARGET] >= 0]
    steps.append({"rule": "删除负销量异常行", "rows_removed": before - len(df)})
    df = df.sort_values("Date").reset_index(drop=True)
    df["ym"] = df["Date"].dt.to_period("M")
    df["month"] = df["Date"].dt.month
    df["year"] = df["Date"].dt.year
    season_map = {12: "冬季", 1: "冬季", 2: "冬季", 3: "春季", 4: "春季", 5: "春季",
                  6: "夏季", 7: "夏季", 8: "夏季", 9: "秋季", 10: "秋季", 11: "秋季"}
    df["season"] = df["month"].map(season_map)
    return df, info, steps


def build_panel(df: pd.DataFrame):
    sum_agg = {
        "units": (TARGET, "sum"), "sales": ("Sales_Amount", "sum"),
        "txn_count": ("Transaction_ID", "count"),
        "online_orders": ("Online_Orders", "sum"), "returns": ("Returns", "sum"),
    }
    mean_agg = {
        "promo_rate": ("Promotion", lambda s: (s == "Yes").mean()),
        "holiday_rate": ("Holiday", lambda s: (s == "Yes").mean()),
        "avg_discount": ("Discount_Percent", "mean"),
        "avg_footfall": ("Customer_Footfall", "mean"),
        "avg_marketing": ("Marketing_Spend", "mean"),
        "avg_inventory": ("Inventory_Level", "mean"),
        "avg_competitor_price": ("Competitor_Price", "mean"),
        "avg_economic_index": ("Economic_Index", "mean"),
        "avg_satisfaction": ("Customer_Satisfaction", "mean"),
        "avg_supplier_rating": ("Supplier_Rating", "mean"),
        "avg_unit_price": ("Unit_Price", "mean"),
    }
    observed_months = pd.period_range(df["ym"].min(), df["ym"].max(), freq="M")
    panel_months = pd.period_range(df["ym"].min(), pd.Period(PANEL_END, freq="M"), freq="M")
    all_cats = sorted(df["Product_Category"].dropna().unique().tolist())
    grid = pd.MultiIndex.from_product([panel_months, all_cats], names=["ym", "Product_Category"])

    agg = df.groupby(["ym", "Product_Category"]).agg(**sum_agg, **mean_agg).reset_index()
    agg = agg.set_index(["ym", "Product_Category"]).reindex(grid).reset_index()
    for c in sum_agg:
        agg[c] = agg[c].fillna(0)
    for c in mean_agg:
        agg[c] = agg[c].fillna(agg.groupby("Product_Category")[c].transform("mean"))
    agg["has_actual"] = agg["ym"].isin(set(observed_months)).astype(int)
    agg = agg.sort_values(["Product_Category", "ym"]).reset_index(drop=True)
    first = panel_months[0]
    agg["t"] = (agg["ym"].dt.year - first.year) * 12 + (agg["ym"].dt.month - first.month)
    agg["month"] = agg["ym"].dt.month
    agg["year"] = agg["ym"].dt.year
    agg["quarter"] = agg["ym"].dt.quarter
    agg["sin1"] = np.sin(2 * np.pi * agg["month"] / 12)
    agg["cos1"] = np.cos(2 * np.pi * agg["month"] / 12)
    agg["sin2"] = np.sin(4 * np.pi * agg["month"] / 12)
    agg["cos2"] = np.cos(4 * np.pi * agg["month"] / 12)

    for lag in (12, 24):
        agg[f"units_lag{lag}"] = agg.groupby("Product_Category")["units"].shift(lag)
    for w in (3, 6):
        agg[f"units_roll{w}"] = (
            agg.groupby("Product_Category")["units"]
            .transform(lambda s: s.shift(HORIZON).rolling(w, min_periods=1).mean())
        )
    for c in mean_agg:
        agg[f"{c}_lag12"] = agg.groupby("Product_Category")[c].shift(HORIZON)
    numeric_features = [
        "t", "month", "year", "quarter", "sin1", "cos1", "sin2", "cos2",
        "units_lag12", "units_lag24", "units_roll3", "units_roll6",
    ] + [f"{c}_lag12" for c in mean_agg]
    frame = pd.get_dummies(agg[numeric_features + ["Product_Category"]],
                           columns=["Product_Category"], prefix="cat")
    feature_names = list(frame.columns)
    X_all = frame.astype(float).fillna(0.0).values
    y_all = agg["units"].astype(float).values
    panel_months = pd.period_range(df["ym"].min(), pd.Period(PANEL_END, freq="M"), freq="M")
    return agg, panel_months, observed_months, all_cats, feature_names, X_all, y_all, mean_agg


def aligned_total(test_df, values, actual=False):
    out = []
    for ti in sorted(test_df["t"].unique()):
        m = (test_df["t"].values == ti)
        if actual:
            m = m & (test_df["has_actual"].values == 1)
        vals = np.asarray(values)[m]
        out.append(round_or_none(vals.sum()) if len(vals) else None)
    return out


def aligned_category(test_df, values, cat, actual=False):
    out = []
    for ti in sorted(test_df["t"].unique()):
        m = (test_df["t"].values == ti) & (test_df["Product_Category"].values == cat)
        if actual:
            m = m & (test_df["has_actual"].values == 1)
        vals = np.asarray(values)[m]
        out.append(round_or_none(vals[0]) if len(vals) else None)
    return out


def run_scenario(train_end: str, agg, panel_months, observed_months, all_cats,
                 feature_names, X_all, y_all, mean_agg):
    month_index = {str(p): i for i, p in enumerate(panel_months)}
    observed_set = {str(p) for p in observed_months}
    train_t = month_index[train_end]
    new_t = train_t + 1
    new_month = str(panel_months[new_t]) if new_t < len(panel_months) else None
    has_new = new_month in observed_set

    start_t = new_t + 1 if has_new else new_t
    max_t = (train_t + HORIZON + 1) if has_new else (train_t + HORIZON)
    end_t = min(start_t + HORIZON - 1, max_t, len(panel_months) - 1)
    forecast_months = [str(panel_months[i]) for i in range(start_t, end_t + 1)]

    train_idx = np.where(agg["t"].values <= train_t)[0]
    test_idx = np.where((agg["t"].values >= start_t) & (agg["t"].values <= end_t))[0]
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_test, y_test = X_all[test_idx], y_all[test_idx]
    train_df = agg.iloc[train_idx].copy()
    test_df = agg.iloc[test_idx].copy()
    has_actual = test_df["has_actual"].values.astype(bool)
    y_actual = np.where(has_actual, y_test, np.nan)

    growth = {}
    for cat, g in train_df.groupby("Product_Category"):
        first12 = g.sort_values("t")["units"].head(12).sum()
        last12 = g.sort_values("t")["units"].tail(12).sum()
        growth[cat] = float((last12 / first12) ** (1 / 2) - 1) if first12 > 0 else 0.0
    seasonal_pred = test_df["units_lag12"].fillna(0).values.astype(float)
    trend_pred = seasonal_pred * (1.0 + test_df["Product_Category"].map(growth).fillna(0).values.astype(float))
    ma_pred = test_df["units_roll3"].fillna(0).values.astype(float)

    cal_start = train_t - 5
    q_train_idx = np.where(train_df["t"].values <= cal_start - 1)[0]
    cal_idx = np.where(train_df["t"].values >= cal_start)[0]
    q10 = HistGradientBoostingRegressor(loss="quantile", quantile=0.1, max_iter=200, learning_rate=0.08,
                                        max_leaf_nodes=15, l2_regularization=1.0, random_state=RANDOM_STATE)
    q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, max_iter=200, learning_rate=0.08,
                                        max_leaf_nodes=15, l2_regularization=1.0, random_state=RANDOM_STATE)
    q10.fit(X_train[q_train_idx], y_train[q_train_idx])
    q90.fit(X_train[q_train_idx], y_train[q_train_idx])
    cal_y = y_train[cal_idx]
    scores = np.maximum(np.maximum(q10.predict(X_train[cal_idx]) - cal_y,
                                   cal_y - q90.predict(X_train[cal_idx])), 0.0)
    offset = float(np.quantile(scores, 0.80))
    raw_low, raw_high = q10.predict(X_test), q90.predict(X_test)
    adj_low, adj_high = raw_low - offset, raw_high + offset

    model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.07, max_leaf_nodes=15,
                                          min_samples_leaf=10, l2_regularization=1.0,
                                          random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    eval_idx = np.where(has_actual)[0]
    if len(eval_idx) == 0:
        eval_idx = np.arange(max(0, len(test_idx) - 84), len(test_idx))
    model_metrics = metrics(y_test[eval_idx], pred[eval_idx])
    baselines = {
        "季节朴素（t-12）": metrics(y_test[eval_idx], seasonal_pred[eval_idx]),
        "趋势朴素（t-12 × 类别增长率）": metrics(y_test[eval_idx], trend_pred[eval_idx]),
        "3 月移动平均（t-12~t-14）": metrics(y_test[eval_idx], ma_pred[eval_idx]),
    }
    base_smape = baselines["季节朴素（t-12）"]["smape"]
    improvement = round((base_smape - model_metrics["smape"]) / base_smape * 100, 2) if base_smape else 0.0

    cov_mask = has_actual
    raw_cov = float(np.mean((y_test[cov_mask] >= raw_low[cov_mask]) &
                            (y_test[cov_mask] <= raw_high[cov_mask])) * 100) if cov_mask.any() else 0.0
    adj_cov = float(np.mean((y_test[cov_mask] >= adj_low[cov_mask]) &
                            (y_test[cov_mask] <= adj_high[cov_mask])) * 100) if cov_mask.any() else 0.0

    perm_idx = np.where(has_actual)[0]
    perm_basis = "预测期实际值"
    if len(perm_idx) == 0:
        perm_idx = np.arange(max(0, len(train_idx) - 84), len(train_idx))
        perm_basis = "训练末期（预测期无实际值）"
    perm = permutation_importance(model, X_all[perm_idx], y_all[perm_idx], n_repeats=5,
                                  random_state=RANDOM_STATE, scoring="neg_mean_absolute_error")
    importance = sorted([{"feature": feature_names[i], "importance": round(float(-perm.importances_mean[i]), 4)}
                         for i in range(len(feature_names))], key=lambda d: d["importance"], reverse=True)
    scaler = StandardScaler().fit(X_train)
    surrogate = Ridge(alpha=1.0).fit(scaler.transform(X_train), model.predict(X_train))
    scaled_test = scaler.transform(X_test)
    local = []
    for i in range(len(test_idx)):
        contrib = scaled_test[i] * surrogate.coef_
        order = np.argsort(np.abs(contrib))[::-1][:5]
        local.append({
            "category": str(test_df.iloc[i]["Product_Category"]),
            "month": str(panel_months[int(test_df.iloc[i]["t"])]),
            "actual": round_or_none(y_actual[i]),
            "predicted": round(float(pred[i]), 2),
            "top_factors": [{"feature": feature_names[j], "value": round(float(X_test[i, j]), 4),
                             "contribution": round(float(contrib[j]), 4),
                             "direction": "正向" if contrib[j] > 0 else "负向"}
                            for j in order if abs(contrib[j]) > 1e-9],
        })

    totals = {
        "actual": aligned_total(test_df, y_actual, actual=True),
        "pred": aligned_total(test_df, pred),
        "raw_low": aligned_total(test_df, raw_low),
        "raw_high": aligned_total(test_df, raw_high),
        "low": aligned_total(test_df, adj_low),
        "high": aligned_total(test_df, adj_high),
        "seasonal": aligned_total(test_df, seasonal_pred),
        "trend": aligned_total(test_df, trend_pred),
        "ma": aligned_total(test_df, ma_pred),
    }

    categories = []
    cat_metrics = []
    for cat in all_cats:
        m = test_df["Product_Category"].values == cat
        ev = m & has_actual
        cm = metrics(y_test[ev], pred[ev])
        f_sum = float(pred[m].sum())
        cat_metrics.append({
            "category": cat,
            "train_units": round(float(train_df[train_df["Product_Category"] == cat]["units"].sum()), 2),
            "forecast_units": round(f_sum, 2),
            "lower": round(float(adj_low[m].sum()), 2),
            "upper": round(float(adj_high[m].sum()), 2),
            "smape": cm["smape"],
            "share": round(f_sum / float(pred.sum()) * 100, 2) if pred.sum() else 0.0,
        })
        categories.append({
            "category": cat,
            "actual": aligned_category(test_df, y_actual, cat, actual=True),
            "pred": aligned_category(test_df, pred, cat),
            "raw_low": aligned_category(test_df, raw_low, cat),
            "raw_high": aligned_category(test_df, raw_high, cat),
            "low": aligned_category(test_df, adj_low, cat),
            "high": aligned_category(test_df, adj_high, cat),
            "seasonal": aligned_category(test_df, seasonal_pred, cat),
            "trend": aligned_category(test_df, trend_pred, cat),
            "ma": aligned_category(test_df, ma_pred, cat),
        })

    default_start = str(panel_months[start_t])
    default_end = str(panel_months[end_t])
    split_rule = (f"训练截至 {train_end}"
                  + (f"；模拟 {new_month} 数据到达" if has_new else "；无新数据月")
                  + f"；可选预测窗口 {forecast_months[0]} ~ {forecast_months[-1]}"
                  + f"（最长 {HORIZON} 个月）")

    return {
        "id": train_end,
        "train_end": train_end,
        "new_data_month": new_month if has_new else None,
        "has_new_data": bool(has_new),
        "forecast_min": forecast_months[0],
        "forecast_max": forecast_months[-1],
        "default_start": default_start,
        "default_end": default_end,
        "forecast_months": forecast_months,
        "train_period": f"{train_df['ym'].min()} ~ {train_end}",
        "known_through": new_month if has_new else train_end,
        "model": {
            "algorithm": "HistGradientBoostingRegressor",
            "params": {"max_iter": 250, "learning_rate": 0.07, "max_leaf_nodes": 15,
                       "min_samples_leaf": 10, "l2_regularization": 1.0, "random_state": RANDOM_STATE},
            "target": "品类-月度销量（Units_Sold）",
            "horizon_months": HORIZON,
            "interval": "P10/P90 分位数回归 + conformal 校准（alpha=0.20）",
            "conformal_offset": round(offset, 4),
            "raw_interval_coverage": round(raw_cov, 2),
            "calibrated_interval_coverage": round(adj_cov, 2),
            "raw_interval_width": round(float(np.mean(raw_high - raw_low)), 2),
            "calibrated_interval_width": round(float(np.mean(adj_high - adj_low)), 2),
            "importance_basis": perm_basis,
            "evaluable_months": int(test_df[has_actual]["ym"].nunique()),
        },
        "metrics": {
            "model": model_metrics,
            "baselines": baselines,
            "improvement_vs_seasonal_naive_pct": improvement,
            "interval_coverage": {"raw": round(raw_cov, 2), "calibrated": round(adj_cov, 2)},
        },
        "charts": {"totals": totals, "categories": categories},
        "category_metrics": cat_metrics,
        "explanation": {
            "global_importance": importance[:15],
            "local_explanations": local,
        },
        "split_rule": split_rule,
    }


def build_drilldown(df: pd.DataFrame, observed_months, panel_months, all_cats):
    chart_months = list(observed_months) + [p for p in panel_months if p not in set(observed_months)]
    chart_months = [str(p) for p in chart_months]
    n = len(chart_months)
    period_idx = {p: i for i, p in enumerate(chart_months)}
    cat_2025 = df[df["year"] == 2025].groupby("Product_Category")[TARGET].sum()
    total_cat_2025 = float(cat_2025.sum())
    nodes = []

    def cat_shares(sub: pd.DataFrame) -> list[float]:
        s = sub[sub["year"] == 2025].groupby("Product_Category")[TARGET].sum()
        if total_cat_2025 <= 0:
            return [0.0] * len(all_cats)
        return [round(float(s.get(c, 0.0)) / float(cat_2025.get(c, 1.0)), 6) for c in all_cats]

    def monthly_series(sub: pd.DataFrame) -> list[float | None]:
        s = sub.groupby("ym")[TARGET].sum()
        out = [None] * n
        for p, v in s.items():
            key = str(p)
            if key in period_idx:
                out[period_idx[key]] = round(float(v), 2)
        return out

    def add(node_id, parent, level, name, dims, sub):
        nodes.append({
            "id": node_id, "parent": parent, "level": level, "name": name, "dims": dims,
            "units": round(float(sub[TARGET].sum()), 2),
            "sales": round(float(sub["Sales_Amount"].sum()), 2),
            "txn_count": int(len(sub)),
            "share": round(float(sub[TARGET].sum()) / float(df[TARGET].sum()) * 100, 3),
            "actual_monthly": monthly_series(sub),
            "cat_shares": cat_shares(sub),
        })

    add("root", None, "root", "全部数据", {}, df)
    for region, rsub in df.groupby("Region"):
        rid = f"r:{region}"
        add(rid, "root", "region", region, {"region": region}, rsub)
        for city, csub in rsub.groupby("City"):
            cid = f"c:{region}:{city}"
            add(cid, rid, "city", city, {"region": region, "city": city}, csub)
            for stype, tsub in csub.groupby("Store_Type"):
                tid = f"t:{region}:{city}:{stype}"
                add(tid, cid, "store_type", stype,
                    {"region": region, "city": city, "store_type": stype,
                     "store_count": int(tsub["Store_ID"].nunique())}, tsub)
                for cat, cats in tsub.groupby("Product_Category"):
                    scid = f"tc:{region}:{city}:{stype}:{cat}"
                    add(scid, tid, "type_category", cat,
                        {"region": region, "city": city, "store_type": stype, "category": cat}, cats)
                    top = cats.groupby(["Product_ID", "Product_Subcategory", "Brand"])[TARGET].sum()
                    top = top.sort_values(ascending=False).head(3)
                    for (pid, subcat, brand), _ in top.items():
                        psub = cats[(cats["Product_ID"] == pid) & (cats["Product_Subcategory"] == subcat)]
                        add(f"p:{region}:{city}:{stype}:{cat}:{pid}", scid, "product",
                            f"{pid} · {subcat} · {brand}",
                            {"region": region, "city": city, "store_type": stype,
                             "category": cat, "product": pid, "subcategory": subcat, "brand": brand}, psub)

    dims = {
        "regions": sorted(df["Region"].unique().tolist()),
        "cities": sorted(df["City"].unique().tolist()),
        "stores": sorted(df["Store_ID"].unique().tolist()),
        "store_types": sorted(df["Store_Type"].unique().tolist()),
        "categories": all_cats,
        "products": sorted(df["Product_ID"].unique().tolist()),
        "subcategories": sorted(df["Product_Subcategory"].unique().tolist()),
        "brands": sorted(df["Brand"].unique().tolist()),
        "demand_levels": sorted(df["Demand_Level"].unique().tolist()),
    }
    idx = {k: {v: i for i, v in enumerate(vals)} for k, vals in dims.items()}
    records = []
    for r in df.itertuples(index=False):
        d = r._asdict()
        records.append([
            r.Date.strftime("%Y-%m-%d"), idx["regions"][r.Region], idx["cities"][r.City],
            idx["stores"][r.Store_ID], idx["store_types"][r.Store_Type], idx["categories"][r.Product_Category],
            idx["products"][r.Product_ID], idx["subcategories"][r.Product_Subcategory], idx["brands"][r.Brand],
            float(d[TARGET]), float(r.Unit_Price), float(r.Discount_Percent),
            1 if r.Promotion == "Yes" else 0, 1 if r.Holiday == "Yes" else 0,
            float(r.Sales_Amount), idx["demand_levels"][r.Demand_Level],
        ])
    raw = {
        "fields": ["date", "region", "city", "store", "store_type", "category", "product",
                   "subcategory", "brand", "qty", "unit_price", "discount", "promotion",
                   "holiday", "sales_amount", "demand_level"],
        "dims": dims,
        "records": records,
    }
    return nodes, raw, chart_months


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--default-train-end", default=DEFAULT_TRAIN_END,
                        help="默认训练截止月，例如 2025-10")
    parser.add_argument("--default-start", default=DEFAULT_START,
                        help="默认预测起始月，例如 2025-12")
    parser.add_argument("--default-end", default=DEFAULT_END,
                        help="默认预测结束月，例如 2026-11")
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()

    df, raw_info, clean_steps = load_clean()
    agg, panel_months, observed_months, all_cats, feature_names, X_all, y_all, mean_agg = build_panel(df)
    observed_months_str = [str(p) for p in observed_months]
    valid_cutoffs = observed_months_str[MIN_HISTORY - 1:]
    if args.default_train_end not in valid_cutoffs:
        raise SystemExit(f"默认训练截止月 {args.default_train_end} 无效，需为 {valid_cutoffs[0]} ~ {valid_cutoffs[-1]}")

    scenarios = []
    for cutoff in valid_cutoffs:
        scenarios.append(run_scenario(cutoff, agg, panel_months, observed_months, all_cats,
                                      feature_names, X_all, y_all, mean_agg))
    default = next((s for s in scenarios if s["id"] == args.default_train_end), scenarios[-1])
    default_start = args.default_start if args.default_start in default["forecast_months"] else default["default_start"]
    default_end = args.default_end if args.default_end in default["forecast_months"] else default["default_end"]
    if default_start > default_end:
        default_start, default_end = default["default_start"], default["default_end"]

    nodes, raw, chart_months = build_drilldown(df, observed_months, panel_months, all_cats)

    lineage_steps = [
        {"id": "S1", "name": "公开数据下载", "type": "source", "input": SOURCE_URL,
         "output": str(RAW.relative_to(ROOT)).replace("\\", "/"), "rows_in": None,
         "rows_out": raw_info["raw_rows"], "rule": "Kaggle 公开数据集，MIT 许可",
         "hash": raw_info["raw_sha256"], "code_ref": "analysis/retail_forecast_v2.py"},
        {"id": "S2", "name": "清洗与校验", "type": "clean", "input": "S1", "output": "cleaned transactions",
         "rows_in": raw_info["raw_rows"], "rows_out": int(len(df)),
         "rule": "；".join(x["rule"] for x in clean_steps),
         "hash": hashlib.sha256(str(clean_steps).encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:cleaning"},
        {"id": "S3", "name": "品类-月度聚合", "type": "aggregate", "input": "S2", "output": "category-month panel",
         "rows_in": int(len(df)), "rows_out": int(len(agg)),
         "rule": "按 Product_Category × 月份聚合；销量/销售额/交易数求和，比例与价格类字段取均值；面板扩展到 2027-12 仅用于未来特征",
         "hash": hashlib.sha256(agg["units"].astype(str).str.cat().encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:aggregation"},
        {"id": "S4", "name": "无泄漏特征工程", "type": "feature", "input": "S3", "output": "model matrix",
         "rows_in": int(len(agg)), "rows_out": int(X_all.shape[0]),
         "rule": "滞后 t-12/t-24，滚动均值先平移 12 月；外部变量取 t-12 值；日历与 Fourier 项在预测时已知",
         "hash": hashlib.sha256(",".join(feature_names).encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:features"},
        {"id": "S5", "name": "自定义窗口切分", "type": "split", "input": "S4", "output": "train/test per cutoff",
         "rows_in": int(X_all.shape[0]), "rows_out": int(len(X_all) * len(scenarios)),
         "rule": "每个训练截止月：训练至该月；若有新数据月则信息可见至次月；可选预测窗口最长 12 个月",
         "hash": hashlib.sha256(",".join(s["id"] for s in scenarios).encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:split"},
        {"id": "S6", "name": "模型训练与区间校准", "type": "model", "input": "S5", "output": "point + P10/P90 + conformal",
         "rows_in": int(len(agg)), "rows_out": int(len(scenarios)),
         "rule": "HistGradientBoostingRegressor 点预测；分位数回归 P10/P90；训练末期 6 个月做 conformal 校准",
         "hash": hashlib.sha256(str(default["model"]["conformal_offset"]).encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:model"},
        {"id": "S7", "name": "评估与解释", "type": "evaluate", "input": "S6", "output": "metrics + explanations + dashboard",
         "rows_in": int(len(agg)), "rows_out": int(len(scenarios) * 84),
         "rule": "MAE/RMSE/MAPE/SMAPE；三类基线；置换重要性；Ridge 局部代理解释；未来月无实际值时不参与评估",
         "hash": hashlib.sha256(json.dumps(default["metrics"], sort_keys=True).encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:evaluate"},
    ]

    payload = {
        "meta": {
            "generated_at": started,
            "project": "零售需求预测 · 自定义窗口看板",
            "language": "zh-CN",
            "horizon_months": HORIZON,
            "default_scenario": default["id"],
            "default_start": default_start,
            "default_end": default_end,
            "scenario_ids": [s["id"] for s in scenarios],
            "valid_train_months": valid_cutoffs,
            "months": observed_months_str,
            "chart_months": chart_months,
            "note": "训练截至月与预测起止月由看板选择；仅使用选择时点可见的信息构造特征。",
        },
        "source": {
            "name": "Retail Sales Forecast Dataset 2026", "url": SOURCE_URL, "license": SOURCE_LICENSE,
            "retrieved_at": started, "raw_rows": raw_info["raw_rows"],
            "raw_columns": len(raw_info["raw_columns"]), "raw_date_range": raw_info["raw_date_range"],
            "raw_sha256": raw_info["raw_sha256"], "synthetic": True,
        },
        "lineage": {
            "steps": lineage_steps,
            "cleaning_rules": clean_steps,
            "aggregation_rule": "Product_Category × 月份；销量/销售额/交易数求和，比例与价格类字段取均值",
            "feature_rules": [
                "日历：月、年、季度、季节、sin/cos 年度周期",
                "滞后：t-12、t-24（>= 预测跨度 12）",
                "滚动：3/6 月均值先平移 12 月再计算",
                "外部变量：促销率、节假日率、折扣、客流、营销、库存、竞品价、经济指数等均取 t-12 值",
                "类别标识：one-hot 编码",
                "未来月份只用于构造滞后特征，不以未来销量作为标签",
            ],
        },
        "scenarios": scenarios,
        "default": default,
        "drilldown": {
            "levels": ["root", "region", "city", "store_type", "type_category", "product"],
            "nodes": nodes,
        },
        "raw": raw,
        "explanation_logic": [
            "训练截止月由用户选择；必须存在数据且至少 24 个月历史。",
            "若训练截止月的次月数据已到达，则作为可见的新数据月；否则不假设有新数据。",
            "预测起止月由用户选择；起始不得早于训练截止次月，区间最长 12 个月且不超出该场景的信息边界。",
            f"所有销量衍生特征至少滞后 {HORIZON} 月，避免把未来信息泄漏进模型。",
            "外部变量同样滞后 12 月，等价于在预测起点只能使用已知信息。",
            "基线使用季节朴素、趋势朴素、3 月移动平均；模型必须显著优于基线才有意义。",
            "区间先由 P10/P90 分位数模型给出，再用训练末期做 conformal 校准。",
            "局部解释用 Ridge 代理模型近似树模型预测：贡献 = 标准化特征值 × 代理系数。",
            "钻取节点预测 = Σ 品类预测 × 节点 2025 年该品类占全局品类的份额。",
        ],
        "limitations": [
            "公开数据为合成数据，不代表真实零售市场。",
            "数据实际覆盖 2023-01 至 2026-12；未提供同粒度 2021-2022 开放数据。",
            "25,000 笔交易分散在 100 店 × 500 商品，日粒度极稀疏，因此主模型在品类-月度粒度建模。",
            "训练截止月需至少 24 个月历史；早于 2024-12 的月份虽有数据但不足以形成完整滞后特征。",
            "预测超出 2026-12 的月份无实际值，不能计算误差，只能展示预测与区间。",
            "钻取节点的预测由品类预测 × 节点份额映射得到，不是为每个节点单独训练的模型。",
            "局部贡献为代理模型近似，不等同于树模型的精确 SHAP 值。",
        ],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    report = f"""# 零售需求预测 · 自定义窗口说明

生成时间：{started}

## 1. 数据

- 来源：{SOURCE_URL}
- 许可：{SOURCE_LICENSE}（合成数据）
- 原始记录：{raw_info['raw_rows']:,} 行，{len(raw_info['raw_columns'])} 列，日期 {raw_info['raw_date_range'][0]} ~ {raw_info['raw_date_range'][1]}
- 建模粒度：品类 × 月（{len(all_cats)} 个品类 × {len(observed_months)} 个实际月份 = {len(all_cats) * len(observed_months)} 个面板单元）

## 2. 自定义窗口协议

1. 用户选择训练截至月 T；系统校验该月是否存在数据且历史不少于 {MIN_HISTORY} 个月。
2. 若 T+1 月数据已到达，则作为可见的新数据月；否则信息只到 T。
3. 用户选择预测起止月；起始不得早于 T+1，区间最长 {HORIZON} 个月，且不超出信息边界。
4. 所有销量与外部特征至少滞后 {HORIZON} 月，避免未来信息泄漏。
5. 预测超出 2026-12 的月份无实际值，不参与误差计算。

默认窗口：训练至 **{default['train_end']}**，预测 **{default_start} ~ {default_end}**。

## 3. 默认窗口结果

- 模型 SMAPE：**{default['metrics']['model']['smape']}**（全可选窗口；看板按用户窗口实时重算）
- 季节朴素基线 SMAPE：{default['metrics']['baselines']['季节朴素（t-12）']['smape']}
- 改善：{default['metrics']['improvement_vs_seasonal_naive_pct']}%
- 原始区间覆盖率：{default['model']['raw_interval_coverage']}%
- 校准后覆盖率：{default['model']['calibrated_interval_coverage']}%，校准偏移 {default['model']['conformal_offset']}

## 4. 全部训练截止月

| 训练截止 | 新数据月 | 可选预测窗口 | 默认窗口 | 全窗口模型 SMAPE | 基线 SMAPE | 改善 |
|---|---|---|---|---:|---:|---:|
"""
    for s in scenarios:
        report += (f"| {s['train_end']} | {s['new_data_month'] or '-'} | "
                   f"{s['forecast_min']} ~ {s['forecast_max']} | "
                   f"{s['default_start']} ~ {s['default_end']} | "
                   f"{s['metrics']['model']['smape']} | "
                   f"{s['metrics']['baselines']['季节朴素（t-12）']['smape']} | "
                   f"{s['metrics']['improvement_vs_seasonal_naive_pct']}% |\n")
    report += "\n## 5. 局限\n\n"
    for x in payload["limitations"]:
        report += f"- {x}\n"
    OUT_REPORT.write_text(report, encoding="utf-8")

    print(f"[OK] wrote {OUT_JSON.relative_to(ROOT)}")
    print(f"[OK] wrote {OUT_REPORT.relative_to(ROOT)}")
    print(f"[OK] scenarios={len(scenarios)} default={default['id']} nodes={len(nodes)} raw_records={len(raw['records'])}")
    print(f"[SUMMARY] default_window={default_start}~{default_end} smape={default['metrics']['model']['smape']} "
          f"baseline={default['metrics']['baselines']['季节朴素（t-12）']['smape']} "
          f"improvement={default['metrics']['improvement_vs_seasonal_naive_pct']}%")


if __name__ == "__main__":
    main()
