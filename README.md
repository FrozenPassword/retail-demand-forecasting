# 零售需求预测 · 自定义窗口看板

本 Fork 在原始项目基础上，使用公开零售数据构建**训练截至月与预测起止月可选的预测看板**，支持最长 12 个月预测、数据血缘追溯、品类明细、基础交易钻取与模型结果解释。

## 当前版本速览

- **数据**：Kaggle [Retail Sales Forecast Dataset 2026](https://www.kaggle.com/datasets/mmumairkhattak/retail-sales-forecast-dataset-2026)（合成数据，MIT 许可），25,000 笔交易，100 门店 × 500 商品，实际覆盖 **2023-01 ~ 2026-12**。
- **范围说明**：公开渠道未找到同粒度、可公开下载的 2021–2022 数据，因此不编造、不外推该区间。
- **建模粒度**：品类 × 月（7 个品类 × 48 个月 = 336 个面板单元）。原始日粒度过于稀疏，不适合 500 条日序列。
- **自定义窗口**：顶部选择训练截至月；预测起止月可在月份轴上拖拽两端圆点选择，也可点击月份轴或输入月份后点“应用窗口”。训练截至月选择器覆盖数据范围前后各 12 个月，选到无数据月份（如 2022-06）会弹窗提示“没有数据”并给出实际覆盖范围，选到有数据但不足 24 个月的月份会提示“历史不足”，两种情况均自动恢复为上一个有效月份。预测窗口最长 12 个月，不超出该场景信息边界。
- **拖拽实时预览**：拖拽过程中仅刷新预览条（区间、月数、预测销量、SMAPE、较基线改善、区间覆盖率、可评估月数），基于预计算数组即时求和，不重绘图表；松开鼠标才执行一次完整重算与全部图表更新。
- **默认窗口**：训练至 **2025-10**；若 **2025-11** 数据已到达，默认预测 **2025-12 ~ 2026-11**。
- **模型**：`HistGradientBoostingRegressor`；基线：季节朴素 t-12、趋势朴素、3 月移动平均。
- **默认窗口结果**：SMAPE **11.52**，相对季节朴素基线 15.18 改善 **24.07%**；指标按当前窗口实时重算。
- **看板**：7 个标签页（总览 / 数据血缘 / 钻取分析 / 预测与模型 / 诊断与解释 / 指标说明 / 方法说明），含品类明细表、基础数据钻取表与全链路血缘。
- **指标说明页签**：12 张卡片，逐一给出 SMAPE、较基线改善、区间覆盖率、区间宽度、可评估月份、MAE、RMSE、MAPE、预测销量/训练销量、局部贡献、置换重要性、钻取节点预测的定义、公式、用当前窗口真实数据逐步计算的过程和解读要点；切换窗口后样例数字实时更新。

## 运行当前版本

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python analysis/retail_forecast_v2.py
.venv\Scripts\python analysis/build_dashboard_v2.py
```

流水线预计算全部有效训练截止月（**2024-12 ~ 2026-12**）的预测结果；看板顶部选择训练截至月后，可拖拽预测月份轴两端圆点即时切换窗口，也可输入月份后点“应用窗口”，无需重跑 Python。完整逻辑见 `analysis/FINDINGS_v2.md`。

## 新增文件

- `analysis/retail_forecast_v2.py`：清洗、聚合、特征、自定义窗口训练、区间校准、评估、血缘与钻取导出。
- `analysis/build_dashboard_v2.py`：把 `dashboard_data_v2.json` 注入 `index.html`。
- `analysis/dashboard_data_v2.json`：看板全部数据、场景、血缘、钻取、品类指标与基础交易。
- `analysis/FINDINGS_v2.md`：自定义窗口协议、模型逻辑与结果报告。
- `data/public_2021_2026/raw/`：下载的公开原始数据。

## 数据血缘、品类与钻取

- **血缘**：7 步（下载 → 清洗 → 聚合 → 特征 → 切分 → 训练校准 → 评估），每步含输入/输出、行数、规则、哈希、代码位置；切换窗口时同步显示当前切分规则。
- **品类维度**：总览与“预测与模型”页均新增品类明细表，含品类、训练销量、预测销量、区间、SMAPE、预测占比。
- **钻取路径**：全部 → 区域 → 城市 → 门店类型 → 品类 → Top3 商品；树表新增“品类”列。
- **基础数据钻取**：任意节点下方可查看匹配的基础交易明细（日期、门店、商品、销量、价格、促销、销售额等）。
- **节点预测**：Σ 品类预测 × 节点 2025 年该品类占全局品类的份额；随窗口切换实时重算。
- **结果解释**：置换重要性看全局，Ridge 代理模型看局部贡献；公式与边界在看板“方法说明”和 `FINDINGS_v2.md` 中。

## 当前版本局限

- 公开数据为合成数据，不代表真实零售市场。
- 实际覆盖 2023–2026，未提供同粒度 2021–2022 开放数据。
- 25,000 笔交易分散在 100 店 × 500 商品，因此改用品类-月度粒度。
- 训练截至月需至少 24 个月历史；早于 2024-12 的月份虽有数据但无法形成完整滞后特征。
- 预测超出 2026-12 的月份无实际值，不能计算误差，只能展示预测与区间。
- 钻取节点的预测由品类预测按份额映射，不是为每个节点单独训练的模型。
- 局部贡献为代理模型近似，不等同于精确 SHAP 值。

---

## 原始项目说明（历史版本，2013–2017）

# Forecasting Retail Demand — 500 store-item series (2013–2017)

A **hierarchical, many-series time-series forecasting** project: predict daily unit sales for **500 store-item combinations** (10 stores × 50 items, ~913,000 rows, 5 years) using a single *global* model. The point isn't one hero number — it's **doing many-series forecasting correctly**: a real baseline to beat, strictly time-ordered validation, one global model instead of 500 fragile per-series ones, point forecasts *and* calibrated prediction intervals, and honest error metrics on a period the model never saw.

### 🛒 [**→ Open the live interactive dashboard**](https://hashtro9-rgb.github.io/retail-demand-forecasting/)

[![Retail demand forecasting dashboard](dashboard_preview.png)](https://hashtro9-rgb.github.io/retail-demand-forecasting/)

*A dark "market-terminal" dashboard — no-scroll, **5 tabs / 15 interactive charts** (Demand & Trend · Seasonality · Hierarchy · Forecast & Models · Diagnostics) with hover tooltips, a store-item series picker, and a heatmap colour-mode toggle. Built with Chart.js. Click the image to explore it live.*

---

## 提交代码（Fork 工作流）

本仓库是 [`hashtro9-rgb/retail-demand-forecasting`](https://github.com/hashtro9-rgb/retail-demand-forecasting) 的 Fork。改代码时按下面流程，方便同步上游并向原仓库提 PR。

### 1. 确认远程仓库

```bash
git remote -v
```

应看到：

- `origin` → 你的 Fork（推送代码用）
- `upstream` → `hashtro9-rgb/retail-demand-forecasting`（同步原仓库用）

如缺少 `upstream`：

```bash
git remote add upstream https://github.com/hashtro9-rgb/retail-demand-forecasting.git
```

### 2. 改代码并提交

```bash
git switch -c feat/your-change     # 或 fix/your-change
# 编辑文件
git add <改动的文件>
git commit -m "feat: 简短说明本次改动"
git push -u origin feat/your-change
```

### 3. 提交 PR（可选）

如果只是自己迭代，跳过此步。若要合并回原仓库：在 GitHub 打开你的 Fork，基于刚推送的分支向 `upstream/main` 发起 Pull Request，说明改动内容和验证方式。

### 4. 同步上游改动

```bash
git fetch upstream
git switch main
git merge upstream/main
git push origin main
```

### 提交前检查

- 每个提交只做一件事，标题使用 `feat:` / `fix:` / `docs:` / `refactor:` / `test:` 前缀。
- 改动原始分析脚本后，重跑 `python analysis/retail_forecast.py`；改动新版流水线后，重跑 `analysis/retail_forecast_v2.py` 与 `analysis/build_dashboard_v2.py`，确认 `dashboard_data_v2.json`、`FINDINGS_v2.md` 和 `index.html` 与代码一致。
- 不要提交密钥、Token 或本地缓存文件。
- 大文件（如重新生成的 `charts/*.png`）仅在确实需要时提交。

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
