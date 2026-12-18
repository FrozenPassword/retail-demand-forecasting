"""Retail demand forecasting pipeline for the public Kaggle 2023-2026 dataset.

Outputs:
  analysis/dashboard_data_v2.json  - all data required by the Chinese dashboard
  analysis/FINDINGS_v2.md          - human readable logic and result report
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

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
RANDOM_STATE = 42
TARGET = "Units_Sold"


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


def metrics(y, p) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    nonzero = y != 0
    mape = float(np.mean(np.abs((y[nonzero] - p[nonzero]) / y[nonzero])) * 100.0) if nonzero.any() else 0.0
    return {
        "mae": round(float(mean_absolute_error(y, p)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y, p))), 4),
        "mape": round(mape, 4),
        "smape": round(smape(y, p), 4),
    }


def month_labels(periods) -> list[str]:
    return [str(x) for x in periods]


def r2(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)


def main() -> None:
    started = datetime.now(timezone.utc).isoformat()
    raw_hash = sha256_file(RAW)
    df = pd.read_csv(RAW, parse_dates=["Date"])
    raw_rows = int(len(df))
    raw_cols = list(df.columns)
    raw_min = str(df["Date"].min().date())
    raw_max = str(df["Date"].max().date())

    # ---------------- 1. cleaning ----------------
    clean_steps = []
    before = len(df)
    df = df.drop_duplicates(subset=["Transaction_ID"])
    clean_steps.append({"rule": "按 Transaction_ID 去重", "rows_removed": before - len(df)})
    before = len(df)
    df = df.dropna(subset=["Date", TARGET, "Sales_Amount"])
    clean_steps.append({"rule": "删除 Date/Units_Sold/Sales_Amount 缺失行", "rows_removed": before - len(df)})
    before = len(df)
    df = df[df[TARGET] >= 0]
    clean_steps.append({"rule": "删除负销量异常行", "rows_removed": before - len(df)})
    df = df.sort_values("Date").reset_index(drop=True)
    df["ym"] = df["Date"].dt.to_period("M")
    df["month"] = df["Date"].dt.month
    df["year"] = df["Date"].dt.year
    df["quarter"] = df["Date"].dt.quarter
    season_map = {12: "冬季", 1: "冬季", 2: "冬季", 3: "春季", 4: "春季", 5: "春季",
                  6: "夏季", 7: "夏季", 8: "夏季", 9: "秋季", 10: "秋季", 11: "秋季"}
    df["season"] = df["month"].map(season_map)
    clean_rows = int(len(df))

    # ---------------- 2. category-month aggregation ----------------
    sum_agg = {
        "units": (TARGET, "sum"),
        "sales": ("Sales_Amount", "sum"),
        "txn_count": ("Transaction_ID", "count"),
        "online_orders": ("Online_Orders", "sum"),
        "returns": ("Returns", "sum"),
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
    agg = df.groupby(["ym", "Product_Category"]).agg(**sum_agg, **mean_agg).reset_index()
    all_months = pd.period_range(df["ym"].min(), df["ym"].max(), freq="M")
    all_cats = sorted(df["Product_Category"].dropna().unique().tolist())
    grid = pd.MultiIndex.from_product([all_months, all_cats], names=["ym", "Product_Category"])
    agg = agg.set_index(["ym", "Product_Category"]).reindex(grid).reset_index()
    sum_cols = list(sum_agg.keys())
    mean_cols = list(mean_agg.keys())
    for c in sum_cols:
        agg[c] = agg[c].fillna(0)
    for c in mean_cols:
        agg[c] = agg[c].fillna(agg.groupby("Product_Category")[c].transform("mean"))
    agg = agg.sort_values(["Product_Category", "ym"]).reset_index(drop=True)
    agg["t"] = (agg["ym"].dt.year - all_months[0].year) * 12 + (agg["ym"].dt.month - all_months[0].month)
    agg["month"] = agg["ym"].dt.month
    agg["year"] = agg["ym"].dt.year
    agg["quarter"] = agg["ym"].dt.quarter
    agg["season"] = agg["month"].map(season_map)
    agg["sin1"] = np.sin(2 * np.pi * agg["month"] / 12)
    agg["cos1"] = np.cos(2 * np.pi * agg["month"] / 12)
    agg["sin2"] = np.sin(4 * np.pi * agg["month"] / 12)
    agg["cos2"] = np.cos(4 * np.pi * agg["month"] / 12)

    # ---------------- 3. leakage-safe features ----------------
    for lag in (12, 24):
        agg[f"units_lag{lag}"] = agg.groupby("Product_Category")["units"].shift(lag)
    for w in (3, 6):
        agg[f"units_roll{w}"] = (
            agg.groupby("Product_Category")["units"]
            .transform(lambda s: s.shift(HORIZON).rolling(w, min_periods=1).mean())
        )
    for c in mean_cols:
        agg[f"{c}_lag12"] = agg.groupby("Product_Category")[c].shift(HORIZON)
    ext_lag_cols = [f"{c}_lag12" for c in mean_cols]
    numeric_features = [
        "t", "month", "year", "quarter", "sin1", "cos1", "sin2", "cos2",
        "units_lag12", "units_lag24", "units_roll3", "units_roll6",
    ] + ext_lag_cols
    frame = pd.get_dummies(agg[numeric_features + ["Product_Category"]], columns=["Product_Category"], prefix="cat")
    feature_names = list(frame.columns)
    X_all = frame.astype(float).fillna(0.0).values
    y_all = agg["units"].astype(float).values

    max_t = int(agg["t"].max())
    train_mask = agg["t"] <= max_t - HORIZON
    test_mask = agg["t"] > max_t - HORIZON
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_test, y_test = X_all[test_idx], y_all[test_idx]
    train_df = agg.iloc[train_idx].copy()
    test_df = agg.iloc[test_idx].copy()

    # ---------------- 4. baselines ----------------
    growth = {}
    for cat, g in train_df.groupby("Product_Category"):
        first12 = g.sort_values("t")["units"].head(12).sum()
        last12 = g.sort_values("t")["units"].tail(12).sum()
        growth[cat] = float((last12 / first12) ** (1 / 2) - 1) if first12 > 0 else 0.0
    seasonal_pred = test_df["units_lag12"].fillna(0).values.astype(float)
    trend_pred = seasonal_pred * (1.0 + test_df["Product_Category"].map(growth).fillna(0).values.astype(float))
    ma_pred = test_df["units_roll3"].fillna(0).values.astype(float)

    # ---------------- 5. quantile + conformal interval ----------------
    q_cut = int(train_df["t"].max()) - 5
    q_train_idx = np.where(train_df["t"].values <= q_cut)[0]
    cal_idx = np.where(train_df["t"].values > q_cut)[0]
    q10 = HistGradientBoostingRegressor(loss="quantile", quantile=0.1, max_iter=200,
                                        learning_rate=0.08, max_leaf_nodes=15,
                                        l2_regularization=1.0, random_state=RANDOM_STATE)
    q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, max_iter=200,
                                        learning_rate=0.08, max_leaf_nodes=15,
                                        l2_regularization=1.0, random_state=RANDOM_STATE)
    q10.fit(X_train[q_train_idx], y_train[q_train_idx])
    q90.fit(X_train[q_train_idx], y_train[q_train_idx])
    cal_low = q10.predict(X_train[cal_idx])
    cal_high = q90.predict(X_train[cal_idx])
    cal_y = y_train[cal_idx]
    scores = np.maximum(cal_low - cal_y, cal_y - cal_high)
    scores = np.maximum(scores, 0.0)
    conformal_offset = float(np.quantile(scores, 0.80))
    raw_low = q10.predict(X_test)
    raw_high = q90.predict(X_test)
    adj_low = raw_low - conformal_offset
    adj_high = raw_high + conformal_offset

    raw_cov = float(np.mean((y_test >= raw_low) & (y_test <= raw_high)) * 100)
    adj_cov = float(np.mean((y_test >= adj_low) & (y_test <= adj_high)) * 100)
    raw_width = float(np.mean(raw_high - raw_low))
    adj_width = float(np.mean(adj_high - adj_low))

    # ---------------- 6. point model ----------------
    model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.07, max_leaf_nodes=15,
                                          min_samples_leaf=10, l2_regularization=1.0,
                                          random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    model_metrics = metrics(y_test, pred)
    baseline_metrics = {
        "季节朴素（t-12）": metrics(y_test, seasonal_pred),
        "趋势朴素（t-12 × 类别增长率）": metrics(y_test, trend_pred),
        "3 月移动平均（t-12~t-14）": metrics(y_test, ma_pred),
    }
    improvement = round((baseline_metrics["季节朴素（t-12）"]["smape"] - model_metrics["smape"])
                        / baseline_metrics["季节朴素（t-12）"]["smape"] * 100, 2)

    # aggregate by month across all categories
    agg_time = test_df[["t", "units", "Product_Category"]].copy()
    agg_time["pred"] = pred
    agg_time["low"] = adj_low
    agg_time["high"] = adj_high
    monthly = agg_time.groupby("t").agg(actual=("units", "sum"), pred=("pred", "sum"),
                                        low=("low", "sum"), high=("high", "sum")).reset_index().sort_values("t")
    agg_metrics = metrics(monthly["actual"], monthly["pred"])

    # ---------------- 7. explanations ----------------
    perm = permutation_importance(model, X_test, y_test, n_repeats=5,
                                  random_state=RANDOM_STATE, scoring="neg_mean_absolute_error")
    importance = sorted(
        [{"feature": feature_names[i], "importance": round(float(-perm.importances_mean[i]), 4)}
         for i in range(len(feature_names))],
        key=lambda d: d["importance"], reverse=True,
    )
    scaler = StandardScaler().fit(X_train)
    surrogate = Ridge(alpha=1.0).fit(scaler.transform(X_train), model.predict(X_train))
    scaled_test = scaler.transform(X_test)
    local_explanations = []
    for i, row_idx in enumerate(test_idx):
        contrib = scaled_test[i] * surrogate.coef_
        order = np.argsort(np.abs(contrib))[::-1][:5]
        items = []
        for j in order:
            if abs(contrib[j]) < 1e-9:
                continue
            items.append({
                "feature": feature_names[j],
                "value": round(float(X_test[i, j]), 4),
                "contribution": round(float(contrib[j]), 4),
                "direction": "正向" if contrib[j] > 0 else "负向",
            })
        local_explanations.append({
            "category": str(test_df.iloc[i]["Product_Category"]),
            "month": str(test_df.iloc[i]["ym"]),
            "actual": round(float(y_test[i]), 2),
            "predicted": round(float(pred[i]), 2),
            "top_factors": items,
        })

    # ---------------- 8. drilldown nodes ----------------
    all_period_idx = {p: i for i, p in enumerate(all_months)}
    n_months = len(all_months)
    cat_forecast = {}
    for cat in all_cats:
        m = test_df["Product_Category"] == cat
        cat_forecast[cat] = {
            "pred": pred[m.values].astype(float),
            "low": adj_low[m.values].astype(float),
            "high": adj_high[m.values].astype(float),
        }

    def monthly_series(sub: pd.DataFrame) -> list[float]:
        s = sub.groupby("ym")[TARGET].sum()
        out = [0.0] * n_months
        for p, v in s.items():
            if p in all_period_idx:
                out[all_period_idx[p]] = float(v)
        return [round(x, 2) for x in out]

    def forecast_for(sub: pd.DataFrame) -> tuple[list[float], list[float], list[float]]:
        # shares are calculated from 2025 actuals; forecast is category forecast x share
        y2025 = sub[sub["year"] == 2025].groupby("Product_Category")[TARGET].sum()
        total2025 = float(y2025.sum())
        out_p = np.zeros(HORIZON)
        out_l = np.zeros(HORIZON)
        out_h = np.zeros(HORIZON)
        for cat, v in y2025.items():
            if cat not in cat_forecast or total2025 <= 0:
                continue
            share = float(v) / total2025
            out_p += cat_forecast[cat]["pred"] * share
            out_l += cat_forecast[cat]["low"] * share
            out_h += cat_forecast[cat]["high"] * share
        if total2025 <= 0:
            for cat in cat_forecast:
                out_p += cat_forecast[cat]["pred"] / max(len(cat_forecast), 1)
                out_l += cat_forecast[cat]["low"] / max(len(cat_forecast), 1)
                out_h += cat_forecast[cat]["high"] / max(len(cat_forecast), 1)
        return ([round(x, 2) for x in out_p], [round(x, 2) for x in out_l],
                [round(x, 2) for x in out_h])

    nodes = []
    total_units = float(df[TARGET].sum())

    def add_node(node_id, parent, level, name, dims, sub):
        units = float(sub[TARGET].sum())
        sales = float(sub["Sales_Amount"].sum())
        y2025 = float(sub[sub["year"] == 2025][TARGET].sum())
        y2026 = float(sub[sub["year"] == 2026][TARGET].sum())
        yoy = round((y2026 - y2025) / y2025 * 100, 2) if y2025 > 0 else None
        fp, fl, fh = forecast_for(sub)
        nodes.append({
            "id": node_id,
            "parent": parent,
            "level": level,
            "name": name,
            "dims": dims,
            "units": round(units, 2),
            "sales": round(sales, 2),
            "txn_count": int(len(sub)),
            "share": round(units / total_units * 100, 3) if total_units else 0,
            "yoy_2026_vs_2025": yoy,
            "actual_monthly": monthly_series(sub),
            "forecast_monthly": fp,
            "lower_monthly": fl,
            "upper_monthly": fh,
        })

    add_node("root", None, "root", "全部零售需求", {}, df)
    for region, rsub in df.groupby("Region"):
        rid = f"r:{region}"
        add_node(rid, "root", "region", region, {"region": region}, rsub)
        for city, csub in rsub.groupby("City"):
            cid = f"c:{region}:{city}"
            add_node(cid, rid, "city", city, {"region": region, "city": city}, csub)
            for stype, tsub in csub.groupby("Store_Type"):
                tid = f"t:{region}:{city}:{stype}"
                add_node(tid, cid, "store_type", stype,
                         {"region": region, "city": city, "store_type": stype,
                          "store_count": int(tsub["Store_ID"].nunique())}, tsub)
                for cat, cats in tsub.groupby("Product_Category"):
                    scid = f"tc:{region}:{city}:{stype}:{cat}"
                    add_node(scid, tid, "type_category", cat,
                             {"region": region, "city": city, "store_type": stype, "category": cat,
                              "store_count": int(cats["Store_ID"].nunique())}, cats)
                    top = cats.groupby(["Product_ID", "Product_Subcategory", "Brand"])[TARGET].sum()
                    top = top.sort_values(ascending=False).head(3)
                    for (pid, subcat, brand), _ in top.items():
                        psub = cats[(cats["Product_ID"] == pid) & (cats["Product_Subcategory"] == subcat)]
                        pid_node = f"p:{region}:{city}:{stype}:{cat}:{pid}"
                        add_node(pid_node, scid, "product", f"{pid} · {subcat} · {brand}",
                                 {"region": region, "city": city, "store_type": stype,
                                  "category": cat, "product": pid, "subcategory": subcat, "brand": brand}, psub)

    # ---------------- 9. lineage ----------------
    lineage_steps = [
        {"id": "S1", "name": "公开数据下载", "type": "source", "input": SOURCE_URL,
         "output": str(RAW.relative_to(ROOT)).replace("\\", "/"),
         "rows_in": None, "rows_out": raw_rows,
         "rule": "Kaggle 公开数据集 retail_sales_forecast_dataset.csv，MIT 许可",
         "hash": raw_hash, "code_ref": "analysis/retail_forecast_v2.py"},
        {"id": "S2", "name": "清洗与校验", "type": "clean", "input": "S1", "output": "cleaned transactions",
         "rows_in": raw_rows, "rows_out": clean_rows,
         "rule": "；".join(x["rule"] for x in clean_steps),
         "hash": hashlib.sha256(str(clean_steps).encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:cleaning"},
        {"id": "S3", "name": "品类-月度聚合", "type": "aggregate", "input": "S2", "output": "category-month panel",
         "rows_in": clean_rows, "rows_out": int(len(agg)),
         "rule": "按 Product_Category × 月份聚合销量/销售额/交易数，均值字段取月内平均；缺失网格补 0 或品类均值",
         "hash": hashlib.sha256(agg["units"].astype(str).str.cat().encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:aggregation"},
        {"id": "S4", "name": "无泄漏特征工程", "type": "feature", "input": "S3", "output": "model matrix",
         "rows_in": int(len(agg)), "rows_out": int(X_all.shape[0]),
         "rule": f"预测跨度 H={HORIZON} 月；销量滞后 t-12/t-24，滚动均值先平移 12 月；外部变量使用 t-12 值；日历与 Fourier 项在预测时已知",
         "hash": hashlib.sha256(",".join(feature_names).encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:features"},
        {"id": "S5", "name": "时间切分", "type": "split", "input": "S4", "output": "train/test",
         "rows_in": int(X_all.shape[0]), "rows_out": int(len(train_idx) + len(test_idx)),
         "rule": f"训练 2023-01..2025-12（{len(train_idx)} 行），测试 2026-01..2026-12（{len(test_idx)} 行），不随机打乱",
         "hash": hashlib.sha256(f"{len(train_idx)}-{len(test_idx)}".encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:split"},
        {"id": "S6", "name": "模型训练与校准", "type": "model", "input": "S5", "output": "point + P10/P90 + conformal offset",
         "rows_in": int(len(train_idx)), "rows_out": int(len(test_idx)),
         "rule": "HistGradientBoostingRegressor 点预测；分位数回归 P10/P90；用训练末期 6 个月做 conformal 校准",
         "hash": hashlib.sha256(f"{conformal_offset:.6f}".encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:model"},
        {"id": "S7", "name": "评估与解释", "type": "evaluate", "input": "S6", "output": "metrics + explanations + dashboard",
         "rows_in": int(len(test_idx)), "rows_out": int(len(local_explanations)),
         "rule": "MAE/RMSE/MAPE/SMAPE；季节朴素/趋势朴素/移动平均基线；置换重要性；Ridge 局部代理解释",
         "hash": hashlib.sha256(json.dumps(model_metrics, sort_keys=True).encode()).hexdigest()[:16],
         "code_ref": "analysis/retail_forecast_v2.py:evaluate"},
    ]

    # ---------------- 10. payload ----------------
    category_series = []
    for cat in all_cats:
        sub = agg[agg["Product_Category"] == cat]
        catm = pd.DataFrame({"t": sub["t"], "actual": sub["units"],
                             "pred": np.nan, "cat": cat})
        cat_series_full = []
        for p in all_months:
            row = sub[sub["ym"] == p]
            cat_series_full.append(round(float(row["units"].iloc[0]), 2) if len(row) else 0.0)
        category_series.append({"category": cat, "actual": cat_series_full})

    for c in category_series:
        cat = c["category"]
        m = test_df["Product_Category"] == cat
        c["forecast"] = [None] * max_t + [None] * 1
        c["forecast"] = [None] * len(all_months)
        c["lower"] = [None] * len(all_months)
        c["upper"] = [None] * len(all_months)
        for i, ti in enumerate(test_df["t"][m.values]):
            c["forecast"][int(ti)] = round(float(pred[m.values][i]), 2)
            c["lower"][int(ti)] = round(float(adj_low[m.values][i]), 2)
            c["upper"][int(ti)] = round(float(adj_high[m.values][i]), 2)

    total_actual = [round(float(agg[agg["ym"] == p]["units"].sum()), 2) for p in all_months]
    total_forecast = [None] * len(all_months)
    total_lower = [None] * len(all_months)
    total_upper = [None] * len(all_months)
    for i, ti in enumerate(monthly["t"]):
        total_forecast[int(ti)] = round(float(monthly.iloc[i]["pred"]), 2)
        total_lower[int(ti)] = round(float(monthly.iloc[i]["low"]), 2)
        total_upper[int(ti)] = round(float(monthly.iloc[i]["high"]), 2)

    region_share = df.groupby("Region")[TARGET].sum().sort_values(ascending=False)
    region_payload = [{"name": k, "units": round(float(v), 2),
                       "share": round(float(v) / float(df[TARGET].sum()) * 100, 2)}
                      for k, v in region_share.items()]
    store_type_share = df.groupby("Store_Type")[TARGET].sum().sort_values(ascending=False)
    store_type_payload = [{"name": k, "units": round(float(v), 2),
                           "share": round(float(v) / float(df[TARGET].sum()) * 100, 2)}
                          for k, v in store_type_share.items()]
    demand_level = df["Demand_Level"].value_counts().to_dict()

    payload = {
        "meta": {
            "generated_at": started,
            "project": "零售需求预测 · 公开数据重跑版",
            "language": "zh-CN",
            "horizon_months": HORIZON,
            "train_period": f"{train_df['ym'].min()} ~ {train_df['ym'].max()}",
            "test_period": f"{test_df['ym'].min()} ~ {test_df['ym'].max()}",
            "random_state": RANDOM_STATE,
            "note": "公开数据集实际覆盖 2023-01 至 2026-12；未找到同粒度、开放下载的 2021-2022 数据，故未外推或编造。",
        },
        "source": {
            "name": "Retail Sales Forecast Dataset 2026",
            "url": SOURCE_URL,
            "license": SOURCE_LICENSE,
            "retrieved_at": started,
            "raw_rows": raw_rows,
            "raw_columns": len(raw_cols),
            "raw_date_range": [raw_min, raw_max],
            "raw_sha256": raw_hash,
            "synthetic": True,
        },
        "lineage": {
            "steps": lineage_steps,
            "cleaning_rules": clean_steps,
            "aggregation_rule": "Product_Category × 月份；销量/销售额/交易数求和，比例与价格类字段取均值",
            "feature_rules": [
                "日历：月、年、季度、季节、sin/cos 年度周期",
                f"滞后：t-12、t-24（>= 预测跨度 {HORIZON}）",
                f"滚动：3/6 月均值先平移 {HORIZON} 月再计算",
                "外部变量：促销率、节假日率、折扣、客流、营销、库存、竞品价、经济指数等均取 t-12 值",
                "类别标识：one-hot 编码",
            ],
        },
        "model": {
            "algorithm": "HistGradientBoostingRegressor",
            "params": {"max_iter": 250, "learning_rate": 0.07, "max_leaf_nodes": 15,
                       "min_samples_leaf": 10, "l2_regularization": 1.0, "random_state": RANDOM_STATE},
            "target": "品类-月度销量（Units_Sold）",
            "horizon_months": HORIZON,
            "interval": "P10/P90 分位数回归 + conformal 校准（alpha=0.20）",
            "conformal_offset": round(conformal_offset, 4),
            "raw_interval_coverage": round(raw_cov, 2),
            "calibrated_interval_coverage": round(adj_cov, 2),
            "raw_interval_width": round(raw_width, 2),
            "calibrated_interval_width": round(adj_width, 2),
        },
        "metrics": {
            "model": model_metrics,
            "aggregate_model": agg_metrics,
            "baselines": baseline_metrics,
            "improvement_vs_seasonal_naive_pct": improvement,
            "interval_coverage": {"raw": round(raw_cov, 2), "calibrated": round(adj_cov, 2)},
        },
        "charts": {
            "months": month_labels(all_months),
            "total_actual": total_actual,
            "total_forecast": total_forecast,
            "total_lower": total_lower,
            "total_upper": total_upper,
            "categories": category_series,
            "region_share": region_payload,
            "store_type_share": store_type_payload,
            "demand_level": demand_level,
        },
        "explanation": {
            "global_importance": importance[:15],
            "local_explanations": local_explanations,
            "logic": [
                "时间切分按月份，不随机打乱；测试期 2026 年在训练中从未出现。",
                f"所有销量衍生特征至少滞后 {HORIZON} 月，避免把未来信息泄漏进模型。",
                "外部变量同样滞后 12 月，等价于在 2025 年末预测 2026 年时只能使用已知信息。",
                "基线使用季节朴素、趋势朴素、3 月移动平均；模型必须显著优于基线才有意义。",
                "区间先由 P10/P90 分位数模型给出，再用训练末期做 conformal 校准，覆盖率以留出集实测为准。",
                "局部解释用 Ridge 代理模型近似树模型预测：贡献 = 标准化特征值 × 代理系数，仅用于解释方向。",
            ],
        },
        "drilldown": {
            "levels": ["root", "region", "city", "store_type", "type_category", "product"],
            "nodes": nodes,
        },
        "limitations": [
            "公开数据集为合成数据，不代表真实零售市场。",
            "数据实际覆盖 2023-01 至 2026-12，未提供同粒度 2021-2022 开放数据。",
            "25,000 笔交易分散在 100 店 × 500 商品，日粒度极稀疏，因此主模型在品类-月度粒度建模。",
            "钻取节点的 2026 年预测由品类预测 × 该节点 2025 年品类占比得到，非独立训练的子模型。",
            "局部贡献为代理模型近似，不等同于树模型的精确 SHAP 值。",
        ],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # ---------------- 11. report ----------------
    report = f"""# 零售需求预测 · 公开数据重跑版说明

生成时间：{started}

## 1. 数据与范围

- 来源：{SOURCE_URL}
- 许可：{SOURCE_LICENSE}（合成数据）
- 原始记录：{raw_rows:,} 行，{len(raw_cols)} 列，日期 {raw_min} ~ {raw_max}
- 清洗后：{clean_rows:,} 行
- 建模粒度：品类 × 月（7 个品类 × 48 个月 = {len(agg)} 个面板单元）
- 训练：{payload['meta']['train_period']}（{len(train_idx)} 行）
- 测试：{payload['meta']['test_period']}（{len(test_idx)} 行）

> 说明：公开数据集实际从 2023 年开始。未找到同粒度、可公开下载的 2021–2022 数据，因此不编造或外推该区间。

## 2. 为什么改用品类-月度

原始交易仅 {raw_rows:,} 笔，分散在 100 门店 × 500 商品 × 48 个月。日粒度下大量单元格为 0，直接做 500 条日序列会过拟合噪声。聚合到品类-月度后，每个单元平均有足够交易支撑，且仍保留品类、区域、门店的钻取维度。

## 3. 特征与防泄漏

- 日历特征：月、年、季度、季节、sin/cos 年度周期。
- 滞后特征：t-12、t-24。
- 滚动均值：3 月、6 月，均先平移 12 月再计算。
- 外部变量：促销率、节假日率、折扣、客流、营销支出、库存、竞品价、经济指数、满意度、供应商评分、单价，全部取 t-12 值。
- 类别标识：one-hot。

预测跨度 H=12。所有依赖销量或当月经营的变量都至少滞后 12 月，等价于“站在 2025 年末预测 2026 年”。

## 4. 模型与区间

- 点预测：HistGradientBoostingRegressor，参数见 JSON `model.params`。
- 基线：季节朴素 t-12、趋势朴素 t-12×品类年增长、3 月移动平均。
- 区间：P10/P90 分位数回归，训练集末期 6 个月做 conformal 校准，alpha=0.20。
- 校准偏移：{conformal_offset:.4f}；原始覆盖率 {raw_cov:.1f}%，校准后 {adj_cov:.1f}%。

## 5. 结果

| 模型 | MAE | RMSE | MAPE | SMAPE |
|---|---:|---:|---:|---:|
"""
    for name, m in baseline_metrics.items():
        report += f"| {name} | {m['mae']} | {m['rmse']} | {m['mape']}% | {m['smape']} |\n"
    report += f"| **全局 GBM** | **{model_metrics['mae']}** | **{model_metrics['rmse']}** | **{model_metrics['mape']}%** | **{model_metrics['smape']}** |\n\n"
    report += f"- 相对季节朴素基线的 SMAPE 改善：{improvement}%\n"
    report += f"- 月度总量聚合 SMAPE：{agg_metrics['smape']}\n\n"

    report += "## 6. 全局特征重要性（置换法）\n\n"
    report += "| 特征 | 重要性（MAE 增加） |\n|---|---:|\n"
    for item in importance[:10]:
        report += f"| {item['feature']} | {item['importance']} |\n"
    report += "\n## 7. 钻取与血缘\n\n"
    report += "- 钻取路径：全部 → 区域 → 城市 → 门店类型 → 品类 → Top3 商品。\n"
    report += "- 每个节点保留 48 个月实际销量与 2026 年品类预测映射；节点预测 = 品类预测 × 节点 2025 年品类占比。\n"
    report += "- 血缘记录 7 个步骤，包含输入/输出、行数、规则、代码位置与哈希。\n\n"
    report += "## 8. 局限\n\n"
    for x in payload["limitations"]:
        report += f"- {x}\n"
    OUT_REPORT.write_text(report, encoding="utf-8")

    print(f"[OK] wrote {OUT_JSON.relative_to(ROOT)}")
    print(f"[OK] wrote {OUT_REPORT.relative_to(ROOT)}")
    print(f"[SUMMARY] train={len(train_idx)} test={len(test_idx)} model_smape={model_metrics['smape']} "
          f"baseline_smape={baseline_metrics['季节朴素（t-12）']['smape']} improvement={improvement}%")
    print(f"[SUMMARY] interval coverage raw={raw_cov:.1f}% calibrated={adj_cov:.1f}% offset={conformal_offset:.4f}")
    print(f"[SUMMARY] drilldown_nodes={len(nodes)}")


if __name__ == "__main__":
    main()
