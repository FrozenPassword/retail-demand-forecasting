"""Build the Chinese custom-window dashboard index.html."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "analysis" / "dashboard_data_v2.json"
OUT = ROOT / "index.html"


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>零售需求预测 · 自定义窗口看板</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root{
  --bg:#0b1020;--panel:#121a2e;--panel2:#18223a;--text:#e8edf7;--muted:#94a3b8;
  --accent:#38bdf8;--accent2:#a78bfa;--good:#34d399;--bad:#f87171;--warn:#fbbf24;
  --border:#243044;--shadow:0 8px 30px rgba(0,0,0,.28);
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:"Microsoft YaHei","PingFang SC",system-ui,-apple-system,sans-serif;line-height:1.55}
a{color:var(--accent);text-decoration:none}
header{padding:20px 28px 14px;border-bottom:1px solid var(--border);background:linear-gradient(135deg,#0d1730,#111b33)}
header h1{margin:0;font-size:23px;letter-spacing:.5px}
header .sub{margin-top:6px;color:var(--muted);font-size:13px}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;background:rgba(56,189,248,.12);color:var(--accent);border:1px solid rgba(56,189,248,.35);font-size:12px;margin-right:8px}
.scenario-bar{display:flex;align-items:center;gap:10px;margin-top:12px;flex-wrap:wrap}
.scenario-bar label{font-size:12px;color:var(--muted);display:flex;align-items:center;gap:6px}
select,input.search,input[type=month]{background:var(--panel2);border:1px solid var(--border);color:var(--text);padding:7px 10px;border-radius:8px;font-size:13px}
input[type=month]{color-scheme:dark}
.range-card{margin-top:12px;padding:10px 14px;background:rgba(18,26,46,.75);border:1px solid var(--border);border-radius:10px;max-width:1100px}
.range-head{display:flex;justify-content:space-between;align-items:center;gap:12px;font-size:12px;color:var(--muted);margin-bottom:8px}
.range-label{color:var(--accent);font-weight:600}
.range-preview{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-top:8px;padding:6px 10px;background:rgba(56,189,248,.06);border:1px solid rgba(56,189,248,.18);border-radius:8px;font-size:12px;color:var(--muted);min-height:30px}
.range-preview .rp-item{color:var(--text)}
.range-preview .rp-item b{color:var(--accent);font-weight:600}
.range-preview .rp-tag{color:var(--accent2);font-size:11px}
.range-preview.dragging{border-color:rgba(56,189,248,.5);background:rgba(56,189,248,.10)}
.range-track{position:relative;height:34px;margin:0 14px;cursor:pointer;user-select:none;touch-action:none}
.range-track:before{content:"";position:absolute;left:0;right:0;top:15px;height:4px;background:var(--border);border-radius:99px}
.range-fill{position:absolute;top:15px;height:4px;background:linear-gradient(90deg,var(--accent),var(--accent2));border-radius:99px}
.range-handle{position:absolute;top:6px;width:22px;height:22px;border-radius:50%;background:var(--panel2);border:2px solid var(--accent);box-shadow:0 2px 10px rgba(0,0,0,.35);transform:translateX(-50%);cursor:grab;touch-action:none;z-index:3}
.range-handle:active{cursor:grabbing;box-shadow:0 0 0 5px rgba(56,189,248,.18)}
.range-handle.end{border-color:var(--accent2)}
.range-ticks{position:absolute;left:0;right:0;top:28px;display:flex;justify-content:space-between;pointer-events:none}
.range-tick{font-size:10px;color:var(--muted);transform:translateX(-50%);white-space:nowrap}
.range-tick.active{color:var(--text)}
.tabs{display:flex;gap:4px;padding:10px 28px 0;border-bottom:1px solid var(--border);overflow-x:auto}
.tabs button{background:transparent;border:0;color:var(--muted);padding:10px 16px;cursor:pointer;font-size:14px;white-space:nowrap;border-bottom:2px solid transparent}
.tabs button:hover{color:var(--text)}
.tabs button.active{color:var(--accent);border-bottom-color:var(--accent)}
main{padding:20px 28px 40px;max-width:1600px;margin:0 auto}
.tab-pane{display:none}.tab-pane.active{display:block}
.grid{display:grid;gap:16px}.g2{grid-template-columns:repeat(2,minmax(0,1fr))}.g3{grid-template-columns:repeat(3,minmax(0,1fr))}.g4{grid-template-columns:repeat(4,minmax(0,1fr))}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;box-shadow:var(--shadow)}
.card h3{margin:0 0 12px;font-size:15px;font-weight:600}
.card .desc{color:var(--muted);font-size:12px;margin:-6px 0 12px}
.kpi{background:linear-gradient(145deg,var(--panel2),var(--panel));border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.kpi .label{color:var(--muted);font-size:12px}.kpi .value{font-size:21px;font-weight:700;margin-top:4px}.kpi .hint{font-size:11px;color:var(--muted);margin-top:4px}
.good{color:var(--good)}.bad{color:var(--bad)}.warn{color:var(--warn)}.accent{color:var(--accent)}
.chart-box{position:relative;height:300px}.chart-box.small{height:240px}.chart-box.tall{height:350px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--border);vertical-align:top}
th{color:var(--muted);font-weight:600;position:sticky;top:0;background:var(--panel)}
tr:hover td{background:rgba(255,255,255,.02)}
.scroll{max-height:420px;overflow:auto;border:1px solid var(--border);border-radius:8px}
.lineage{display:flex;align-items:stretch;gap:8px;flex-wrap:wrap}
.step{flex:1 1 145px;min-width:145px;background:var(--panel2);border:1px solid var(--border);border-radius:10px;padding:12px;cursor:pointer;transition:.15s}
.step:hover{border-color:var(--accent);transform:translateY(-2px)}
.step .sid{font-size:11px;color:var(--accent)}.step .sname{font-weight:600;margin:4px 0;font-size:13px}.step .stype{font-size:11px;color:var(--muted)}
.arrow{align-self:center;color:var(--muted);font-size:18px}
.split{display:grid;grid-template-columns:420px minmax(0,1fr);gap:16px}
.tree-wrap{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px;max-height:680px;overflow:auto}
.tree-row{display:flex;align-items:center;gap:6px;padding:5px 6px;border-radius:6px;cursor:pointer;font-size:13px}
.tree-row:hover{background:rgba(255,255,255,.04)}.tree-row.selected{background:rgba(56,189,248,.14);color:var(--accent)}
.tree-caret{width:14px;text-align:center;color:var(--muted);user-select:none}
.tree-name{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tree-cat{width:74px;color:var(--accent2);font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tree-meta{font-size:11px;color:var(--muted);width:64px;text-align:right}
.search{width:100%;margin-bottom:10px}
.btn{background:var(--panel2);border:1px solid var(--border);color:var(--text);padding:6px 10px;border-radius:7px;cursor:pointer;font-size:12px}
.btn:hover{border-color:var(--accent)}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;background:rgba(167,139,250,.12);color:var(--accent2);font-size:11px;margin-right:5px}
.formula{background:var(--panel2);border-left:3px solid var(--accent);padding:10px 12px;border-radius:6px;font-family:Consolas,Monaco,monospace;font-size:12px;color:#cbd5e1;overflow-x:auto;margin:8px 0}
.mtag{display:inline-block;font-size:11px;padding:2px 8px;border-radius:999px;background:rgba(56,189,248,.12);color:var(--accent);border:1px solid rgba(56,189,248,.35);font-weight:400;vertical-align:middle}
.mdef{color:var(--muted);font-size:13px;line-height:1.6;margin-bottom:10px}
.mex{margin-top:10px;padding:10px 12px;border-radius:8px;background:rgba(56,189,248,.06);border:1px solid rgba(56,189,248,.18);font-size:12px;line-height:1.9}
.mex b{display:block;color:var(--accent);margin-bottom:4px}
.mex .step{display:block;padding-left:2px}
.mread{margin-top:10px;font-size:12px;color:var(--muted);line-height:1.7}.mread b{color:var(--text)}
.note{font-size:12px;color:var(--muted)}ul{padding-left:20px;margin:8px 0}li{margin:4px 0;font-size:13px}
.kv{display:grid;grid-template-columns:130px 1fr;gap:6px 12px;font-size:13px}.kv .k{color:var(--muted)}
@media(max-width:1100px){.g4{grid-template-columns:repeat(2,1fr)}.g3{grid-template-columns:repeat(2,1fr)}.split{grid-template-columns:1fr}}
@media(max-width:700px){.g2,.g3,.g4{grid-template-columns:1fr}main{padding:14px}header{padding:16px}}
</style>
</head>
<body>
<header>
  <h1><span class="badge">自定义窗口</span>零售需求预测 · 交互式看板</h1>
  <div class="sub">公开零售数据 ｜ 品类 × 月建模 ｜ 训练截至月与预测起止月自选 ｜ 全链路血缘与基础数据钻取</div>
  <div class="scenario-bar">
    <label for="trainEndInput">训练截至月 <input type="month" id="trainEndInput"></label>
    <label for="startInput">预测起始 <input type="month" id="startInput"></label>
    <label for="endInput">预测结束 <input type="month" id="endInput"></label>
    <button class="btn" id="applyBtn">应用窗口</button>
    <span class="note" id="scenarioHint"></span>
  </div>
  <div class="range-card">
    <div class="range-head"><span>预测窗口拖拽选择（拖动两端圆点，或点击月份轴）</span><span class="range-label" id="rangeLabel"></span></div>
    <div class="range-track" id="rangeTrack">
      <div class="range-fill" id="rangeFill"></div>
      <div class="range-handle start" id="handleStart" title="拖动选择起始月"></div>
      <div class="range-handle end" id="handleEnd" title="拖动选择结束月"></div>
      <div class="range-ticks" id="rangeTicks"></div>
    </div>
    <div class="range-preview" id="rangePreview"></div>
  </div>
</header>
<nav class="tabs">
  <button class="active" data-tab="overview">总览</button>
  <button data-tab="lineage">数据血缘</button>
  <button data-tab="drill">钻取分析</button>
  <button data-tab="model">预测与模型</button>
  <button data-tab="explain">诊断与解释</button>
  <button data-tab="metrics">指标说明</button>
  <button data-tab="method">方法说明</button>
</nav>
<main>
<section class="tab-pane active" id="tab-overview">
  <div class="grid g4" id="kpis"></div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card"><h3>月度总需求：实际 vs 预测</h3><div class="desc">阴影为校准后的 80% 预测区间；仅当前选择窗口有预测线</div><div class="chart-box tall"><canvas id="chartTotal"></canvas></div></div>
    <div class="card"><h3>各品类月度实际销量</h3><div class="desc">实际数据止于 2026-12；未来月份只在预测图中展示</div><div class="chart-box tall"><canvas id="chartCat"></canvas></div></div>
  </div>
  <div class="card" style="margin-top:16px">
    <h3>品类维度明细（当前窗口）</h3>
    <div class="desc">按品类查看训练销量、当前窗口预测、区间、SMAPE 与预测占比</div>
    <div class="scroll"><table id="catTableOverview"></table></div>
  </div>
  <div class="grid g3" style="margin-top:16px">
    <div class="card"><h3>区域销量占比</h3><div class="chart-box small"><canvas id="chartRegion"></canvas></div></div>
    <div class="card"><h3>门店类型销量占比</h3><div class="chart-box small"><canvas id="chartStoreType"></canvas></div></div>
    <div class="card"><h3>需求等级分布</h3><div class="chart-box small"><canvas id="chartDemand"></canvas></div></div>
  </div>
</section>

<section class="tab-pane" id="tab-lineage">
  <div class="card"><h3>数据血缘链路（点击查看输入、输出、规则与哈希）</h3><div class="lineage" id="lineageFlow"></div></div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card"><h3>步骤详情</h3><div id="lineageDetail" class="kv"></div></div>
    <div class="card"><h3>清洗与特征规则</h3><div id="lineageRules"></div></div>
  </div>
  <div class="card" style="margin-top:16px"><h3>全部步骤明细</h3><div class="scroll"><table id="lineageTable"></table></div></div>
</section>

<section class="tab-pane" id="tab-drill">
  <div class="split">
    <div class="tree-wrap">
      <input id="treeSearch" class="search" placeholder="搜索区域 / 城市 / 门店类型 / 品类 / 商品">
      <div style="display:flex;font-size:11px;color:var(--muted);padding:0 6px 6px"><span style="flex:1">节点</span><span style="width:74px">品类</span><span style="width:64px;text-align:right">销量</span></div>
      <div id="tree"></div>
    </div>
    <div>
      <div class="card"><h3 id="nodeTitle">选择一个节点开始钻取</h3><div class="desc">全部 → 区域 → 城市 → 门店类型 → 品类 → Top3 商品；可继续钻取到基础交易数据</div><div id="nodeKpis" class="grid g4"></div><div id="nodeDims" class="note" style="margin-top:10px"></div></div>
      <div class="card" style="margin-top:16px"><h3>节点实际与预测（随窗口切换）</h3><div class="desc">节点预测 = Σ 品类预测 × 节点 2025 年该品类占全局品类的份额</div><div class="chart-box tall"><canvas id="chartNode"></canvas></div></div>
      <div class="card" style="margin-top:16px"><h3>基础数据钻取</h3><div class="desc" id="rawInfo">选择节点后展示对应交易明细</div><div class="scroll"><table id="rawTable"></table></div></div>
    </div>
  </div>
</section>

<section class="tab-pane" id="tab-model">
  <div class="grid g2">
    <div class="card"><h3>模型配置（当前训练截止月）</h3><div id="modelInfo" class="kv"></div></div>
    <div class="card"><h3>指标对比（当前窗口重算）</h3><div class="scroll"><table id="metricTable"></table></div></div>
  </div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card"><h3>SMAPE 对比（越低越好）</h3><div class="chart-box small"><canvas id="chartMetric"></canvas></div></div>
    <div class="card"><h3>当前窗口各品类预测</h3><div class="chart-box small"><canvas id="chartCatForecast"></canvas></div></div>
  </div>
  <div class="card" style="margin-top:16px"><h3>品类维度明细</h3><div class="scroll"><table id="catTableModel"></table></div></div>
  <div class="card" style="margin-top:16px"><h3>区间校准效果（当前窗口）</h3><div id="intervalInfo"></div></div>
</section>

<section class="tab-pane" id="tab-explain">
  <div class="grid g2">
    <div class="card"><h3>全局特征重要性（置换法）</h3><div class="desc" id="impBasis"></div><div class="chart-box tall"><canvas id="chartImportance"></canvas></div></div>
    <div class="card"><h3>模型结果为什么可信</h3><div id="logicCards"></div></div>
  </div>
  <div class="card" style="margin-top:16px">
    <h3>局部解释（代理模型贡献）</h3><div class="desc">贡献 = 标准化特征值 × Ridge 代理系数；正值推高预测，负值拉低预测</div>
    <div style="margin-bottom:10px"><select id="explainCat" class="btn"></select></div>
    <div class="scroll"><table id="explainTable"></table></div>
  </div>
</section>

<section class="tab-pane" id="tab-metrics">
  <div class="card"><h3>指标说明与计算样例</h3><div class="desc">每个指标均给出定义、公式、以及用当前窗口真实数据逐步计算的过程。切换窗口后样例自动更新。</div></div>
  <div class="grid g2" id="metricCards" style="margin-top:16px"></div>
</section>

<section class="tab-pane" id="tab-method">
  <div class="grid g2">
    <div class="card"><h3>数据与范围</h3><div id="sourceInfo"></div><h3 style="margin-top:16px">建模粒度</h3><p class="note">原始交易 25,000 笔，分布在 100 门店 × 500 商品 × 48 个月。日粒度下大量单元格为零，直接拟合 500 条日序列会过拟合噪声。因此聚合成 7 个品类 × 48 个月。</p></div>
    <div class="card"><h3>自定义窗口协议</h3><ul><li>顶部选择训练截至月；系统校验数据存在且历史不少于 24 个月，否则弹窗提示重选。</li><li>若截止月次月数据已到达，则作为可见的新数据月。</li><li>预测起止月可直接拖拽月份轴两端圆点，或点击月份轴；也可输入月份后点“应用窗口”。</li><li>预测窗口最长 12 个月，不超出该场景信息边界。</li><li>超出 2026-12 的预测月份无实际值，不参与误差计算。</li><li>所有销量与外部特征至少滞后 12 个月，避免未来信息泄漏。</li></ul><h3 style="margin-top:16px">防泄漏特征</h3><ul id="featureRules"></ul></div>
  </div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card"><h3>公式说明</h3><div class="formula">SMAPE = 100/n × Σ 2|预测 - 实际| / (|预测| + |实际|)</div><div class="formula">区间 = [P10 - c, P90 + c]；c = 校准集 max(P10 - y, y - P90, 0) 的 80% 分位数</div><div class="formula">局部贡献_j = β_j × z_j；z 为标准化特征，β 为代理模型系数</div><div class="formula">钻取预测 = Σ_c 品类预测_c × 节点 2025 年品类份额_c</div></div>
    <div class="card"><h3>局限与边界</h3><ul id="limitations"></ul></div>
  </div>
</section>
</main>

<script>
const DATA = __DATA__;
const charts = {};
const chartMonths = DATA.meta.chart_months;
const chartMonthIndex = {};
chartMonths.forEach((m,i)=>chartMonthIndex[m]=i);
const scenarioById = {};
DATA.scenarios.forEach(s=>scenarioById[s.id]=s);
let base = scenarioById[DATA.meta.default_scenario];
let current = null;
let selectedId = 'root';
const expanded = new Set(['root']);
const fmt = n => (n===null||n===undefined||Number.isNaN(n)) ? '-' : Number(n).toLocaleString('zh-CN',{maximumFractionDigits:1});
const pct = n => (n===null||n===undefined||Number.isNaN(n)) ? '-' : Number(n).toFixed(1)+'%';
const monthNum = m => {const a=m.split('-');return Number(a[0])*12+Number(a[1]);};
const monthDiff = (a,b) => monthNum(b)-monthNum(a);
const shiftMonth = (m,d) => {const n=monthNum(m)+d;return String(Math.floor((n-1)/12)).padStart(4,'0')+'-'+String(((n-1)%12)+1).padStart(2,'0');};
const inWindow = (m,s,e) => monthDiff(s,m)>=0 && monthDiff(m,e)>=0;
function monthRange(s,e){const out=[];let x=monthNum(s), y=monthNum(e);for(;x<=y;x++)out.push(String(Math.floor((x-1)/12)).padStart(4,'0')+'-'+String(((x-1)%12)+1).padStart(2,'0'));return out;}

function mkChart(id, config){
  const el = document.getElementById(id);
  if(!el || typeof Chart === 'undefined') return;
  if(charts[id]) charts[id].destroy();
  charts[id] = new Chart(el, config);
}
const baseOptions = {
  responsive:true, maintainAspectRatio:false,
  plugins:{legend:{labels:{color:'#94a3b8',boxWidth:12}},tooltip:{}},
  scales:{x:{ticks:{color:'#94a3b8',maxTicksLimit:16},grid:{color:'rgba(148,163,184,.08)'}},
          y:{ticks:{color:'#94a3b8'},grid:{color:'rgba(148,163,184,.08)'}}}
};

/* tabs */
document.querySelectorAll('.tabs button').forEach(b=>b.addEventListener('click',()=>{
  document.querySelectorAll('.tabs button').forEach(x=>x.classList.remove('active'));
  document.querySelectorAll('.tab-pane').forEach(x=>x.classList.remove('active'));
  b.classList.add('active'); document.getElementById('tab-'+b.dataset.tab).classList.add('active');
  Object.values(charts).forEach(c=>c.resize());
}));

function metricOf(pairs){
  const v=pairs.filter(x=>x[0]!==null&&x[0]!==undefined&&x[1]!==null&&x[1]!==undefined);
  if(!v.length) return {mae:0,rmse:0,mape:0,smape:0,n:0};
  const y=v.map(x=>Number(x[0])), p=v.map(x=>Number(x[1]));
  const n=y.length;
  const mae=y.reduce((s,x,i)=>s+Math.abs(p[i]-x),0)/n;
  const rmse=Math.sqrt(y.reduce((s,x,i)=>s+(p[i]-x)**2,0)/n);
  const nz=y.map((x,i)=>[x,p[i]]).filter(x=>x[0]!==0);
  const mape=nz.length?nz.reduce((s,x)=>s+Math.abs((x[0]-x[1])/x[0]),0)/nz.length*100:0;
  const smape=y.reduce((s,x,i)=>s+2*Math.abs(p[i]-x)/(Math.abs(x)+Math.abs(p[i])||1e-9),0)/n*100;
  return {mae:+mae.toFixed(4),rmse:+rmse.toFixed(4),mape:+mape.toFixed(4),smape:+smape.toFixed(4),n};
}
function pairsFor(baseWindow, catIdx, predKey){
  const c=catIdx===null?null:base.charts.categories[catIdx];
  const out=[];
  baseWindow.forEach(i=>{
    const actual=c?c.actual[i]:base.charts.totals.actual[i];
    const pred=c?c[predKey][i]:base.charts.totals[predKey][i];
    if(actual!==null&&actual!==undefined&&pred!==null&&pred!==undefined) out.push([actual,pred]);
  });
  return out;
}
function seriesFor(source, start, end){
  const out=Array(chartMonths.length).fill(null);
  base.forecast_months.forEach((m,i)=>{if(inWindow(m,start,end)){const j=chartMonthIndex[m];if(j!==undefined)out[j]=source[i];}});
  return out;
}
function buildView(s, start, end){
  const fm=s.forecast_months;
  const wi=[];
  fm.forEach((m,i)=>{if(inWindow(m,start,end))wi.push(i);});
  if(!wi.length)return null;
  const t=s.charts.totals;
  const view={
    ...s,
    forecast_start:start, forecast_end:end,
    charts:{totals:{},categories:[]},
    metrics:{model:null,aggregate_model:null,baselines:{},improvement_vs_seasonal_naive_pct:0,interval_coverage:{raw:0,calibrated:0}},
    model:{...s.model},
    category_metrics:[],
    explanation:{global_importance:s.explanation.global_importance,local_explanations:[]}
  };
  view.charts.totals={
    actual:seriesFor(t.actual,start,end),
    forecast:seriesFor(t.pred,start,end),
    lower:seriesFor(t.low,start,end),
    upper:seriesFor(t.high,start,end)
  };
  s.charts.categories.forEach(c=>{
    view.charts.categories.push({
      category:c.category,
      actual:seriesFor(c.actual,start,end),
      forecast:seriesFor(c.pred,start,end),
      lower:seriesFor(c.low,start,end),
      upper:seriesFor(c.high,start,end)
    });
  });
  view.metrics.model=metricOf(wi.flatMap(i=>s.charts.categories.map((c,ci)=>[c.actual[i],c.pred[i]])));
  ['seasonal','trend','ma'].forEach(k=>{
    view.metrics.baselines[k==='seasonal'?'季节朴素（t-12）':k==='trend'?'趋势朴素（t-12 × 类别增长率）':'3 月移动平均（t-12~t-14）']=
      metricOf(wi.flatMap(i=>s.charts.categories.map(c=>[c.actual[i],c[k][i]])));
  });
  const aggPairs=[];
  wi.forEach(i=>{
    let a=null,p=null;
    s.charts.categories.forEach(c=>{
      if(c.actual[i]!==null&&c.actual[i]!==undefined)a=(a||0)+c.actual[i];
      if(c.pred[i]!==null&&c.pred[i]!==undefined)p=(p||0)+c.pred[i];
    });
    if(a!==null&&p!==null)aggPairs.push([a,p]);
  });
  view.metrics.aggregate_model=metricOf(aggPairs);
  const baseSmape=view.metrics.baselines['季节朴素（t-12）'].smape;
  view.metrics.improvement_vs_seasonal_naive_pct=baseSmape?+((baseSmape-view.metrics.model.smape)/baseSmape*100).toFixed(2):0;
  let inRaw=0,inAdj=0,covN=0,rawW=0,adjW=0,wN=0;
  s.charts.categories.forEach(c=>wi.forEach(i=>{
    const a=c.actual[i],rlo=c.raw_low[i],rhi=c.raw_high[i],lo=c.low[i],hi=c.high[i];
    if(a!==null&&a!==undefined&&lo!==null&&lo!==undefined&&hi!==null&&hi!==undefined){
      covN++;
      if(a>=lo&&a<=hi)inAdj++;
      if(rlo!==null&&rlo!==undefined&&rhi!==null&&rhi!==undefined&&a>=rlo&&a<=rhi)inRaw++;
    }
    if(rlo!==null&&rlo!==undefined&&rhi!==null&&rhi!==undefined){rawW+=rhi-rlo;wN++;}
    if(lo!==null&&lo!==undefined&&hi!==null&&hi!==undefined)adjW+=hi-lo;
  }));
  view.model.calibrated_interval_coverage=covN?+(inAdj/covN*100).toFixed(2):0;
  view.model.raw_interval_coverage=covN?+(inRaw/covN*100).toFixed(2):0;
  view.model.calibrated_interval_width=wN?+(adjW/wN).toFixed(2):0;
  view.model.raw_interval_width=wN?+(rawW/wN).toFixed(2):0;
  view.metrics.interval_coverage={raw:view.model.raw_interval_coverage,calibrated:view.model.calibrated_interval_coverage};
  const totalPred=wi.reduce((sum,i)=>sum+s.charts.categories.reduce((a,c)=>a+(c.pred[i]||0),0),0);
  s.category_metrics.forEach((cm,ci)=>{
    const c=s.charts.categories[ci];
    const pairs=wi.map(i=>[c.actual[i],c.pred[i]]);
    const m=metricOf(pairs);
    const fp=wi.reduce((a,i)=>a+(c.pred[i]||0),0);
    view.category_metrics.push({
      ...cm,
      forecast_units:+fp.toFixed(2),
      lower:+wi.reduce((a,i)=>a+(c.low[i]||0),0).toFixed(2),
      upper:+wi.reduce((a,i)=>a+(c.high[i]||0),0).toFixed(2),
      smape:m.smape,
      share:totalPred?+(fp/totalPred*100).toFixed(2):0
    });
  });
  view.explanation.local_explanations=s.explanation.local_explanations.filter(x=>inWindow(x.month,start,end));
  view.evaluable_months=wi.filter(i=>s.charts.totals.actual[i]!==null&&s.charts.totals.actual[i]!==undefined).length;
  view.split_rule=`训练截至 ${s.train_end}`+(s.has_new_data?`；模拟 ${s.new_data_month} 数据到达`:'；无新数据月')+`；预测 ${start} ~ ${end}（${monthDiff(start,end)+1} 个月）`;
  return view;
}

/* draggable forecast range */
let rangeMonths=[], rangeStartIdx=0, rangeEndIdx=0, draggingHandle=null;
const rangePct = i => rangeMonths.length<=1 ? 0 : i/(rangeMonths.length-1)*100;
function updateRangeVisual(){
  const p1=rangePct(rangeStartIdx), p2=rangePct(rangeEndIdx);
  document.getElementById('handleStart').style.left=p1+'%';
  document.getElementById('handleEnd').style.left=p2+'%';
  document.getElementById('rangeFill').style.left=p1+'%';
  document.getElementById('rangeFill').style.width=(p2-p1)+'%';
  document.querySelectorAll('.range-tick').forEach((el,i)=>el.classList.toggle('active',i>=rangeStartIdx&&i<=rangeEndIdx));
  document.getElementById('rangeLabel').textContent=
    `${rangeMonths[rangeStartIdx]||'-'} ~ ${rangeMonths[rangeEndIdx]||'-'}（${rangeEndIdx-rangeStartIdx+1} 个月）`;
}
function setRangeMonths(s,start,end){
  rangeMonths=s.forecast_months.slice();
  const si=rangeMonths.indexOf(start), ei=rangeMonths.indexOf(end);
  rangeStartIdx=si>=0?si:0;
  rangeEndIdx=ei>=0?ei:Math.min(rangeMonths.length-1,rangeStartIdx+11);
  document.getElementById('rangeTicks').innerHTML=rangeMonths.map((m,i)=>
    `<span class="range-tick" data-idx="${i}">${m.slice(2)}</span>`).join('');
  updateRangeVisual(); updateRangePreview(s);
}
function idxFromX(clientX){
  const rect=document.getElementById('rangeTrack').getBoundingClientRect();
  if(!rect.width||!rangeMonths.length)return 0;
  const p=Math.max(0,Math.min(1,(clientX-rect.left)/rect.width));
  return Math.round(p*(rangeMonths.length-1));
}
/* 轻量预览：直接从场景数组按窗口索引求和，不重建 view/图表，供拖拽时实时刷新 */
function quickMetrics(s,start,end){
  s=s||base;
  const fm=s.forecast_months, wi=[];
  fm.forEach((m,i)=>{if(inWindow(m,start,end))wi.push(i);});
  if(!wi.length)return null;
  const cats=s.charts.categories;
  const model=metricOf(wi.flatMap(i=>cats.map(c=>[c.actual[i],c.pred[i]])));
  const sea=metricOf(wi.flatMap(i=>cats.map(c=>[c.actual[i],c.seasonal[i]])));
  const imp=sea.smape?+((sea.smape-model.smape)/sea.smape*100).toFixed(2):0;
  let pred=0,covN=0,inAdj=0;
  wi.forEach(i=>cats.forEach(c=>{
    pred+=(c.pred[i]||0);
    const a=c.actual[i],l=c.low[i],h=c.high[i];
    if(a!==null&&a!==undefined&&l!==null&&l!==undefined&&h!==null&&h!==undefined){covN++;if(a>=l&&a<=h)inAdj++;}
  }));
  const evaluable=wi.filter(i=>s.charts.totals.actual[i]!==null&&s.charts.totals.actual[i]!==undefined).length;
  return {months:wi.length,pred:+pred.toFixed(0),smape:model.smape,imp,
          coverage:covN?+(inAdj/covN*100).toFixed(1):0,evaluable};
}
function updateRangePreview(s){
  const el=document.getElementById('rangePreview');
  const st=rangeMonths[rangeStartIdx], en=rangeMonths[rangeEndIdx];
  if(!st||!en){el.innerHTML='';return;}
  const q=quickMetrics(s,st,en);
  if(!q){el.innerHTML='<span class="rp-tag">窗口无效</span>';return;}
  el.innerHTML=`<span class="rp-tag">${draggingHandle?'实时预览 · 松手后更新全部图表':'当前窗口'}</span>`+
    `<span class="rp-item">区间 <b>${st} ~ ${en}</b></span>`+
    `<span class="rp-item">月数 <b>${q.months}</b></span>`+
    `<span class="rp-item">预测销量 <b>${fmt(q.pred)}</b></span>`+
    `<span class="rp-item">SMAPE <b>${q.smape}</b></span>`+
    `<span class="rp-item">较基线 <b>${q.imp>=0?'-':'+'}${Math.abs(q.imp)}%</b></span>`+
    `<span class="rp-item">区间覆盖 <b>${q.coverage}%</b></span>`+
    `<span class="rp-item">可评估 <b>${q.evaluable}</b> 月</span>`;
}
function setRangeIndex(which,rawIdx){
  if(!rangeMonths.length)return;
  let idx=Math.max(0,Math.min(rangeMonths.length-1,rawIdx));
  if(which==='start'){
    idx=Math.min(idx,rangeEndIdx);
    idx=Math.max(idx,rangeEndIdx-11);
    rangeStartIdx=idx;
  }else{
    idx=Math.max(idx,rangeStartIdx);
    idx=Math.min(idx,rangeStartIdx+11);
    rangeEndIdx=idx;
  }
  document.getElementById('startInput').value=rangeMonths[rangeStartIdx];
  document.getElementById('endInput').value=rangeMonths[rangeEndIdx];
  updateRangeVisual(); updateRangePreview();
}
function bindRange(){
  const track=document.getElementById('rangeTrack');
  const hs=document.getElementById('handleStart'), he=document.getElementById('handleEnd');
  const preview=document.getElementById('rangePreview');
  const endDrag=()=>{
    if(!draggingHandle)return;
    draggingHandle=null;
    preview.classList.remove('dragging');
    updateRangePreview();
    applyWindow();
  };
  hs.addEventListener('pointerdown',e=>{e.preventDefault();draggingHandle='start';preview.classList.add('dragging');updateRangePreview();if(e.pointerId!==undefined&&hs.setPointerCapture)hs.setPointerCapture(e.pointerId);});
  he.addEventListener('pointerdown',e=>{e.preventDefault();draggingHandle='end';preview.classList.add('dragging');updateRangePreview();if(e.pointerId!==undefined&&he.setPointerCapture)he.setPointerCapture(e.pointerId);});
  window.addEventListener('pointermove',e=>{if(draggingHandle)setRangeIndex(draggingHandle,idxFromX(e.clientX));});
  window.addEventListener('pointerup',endDrag);
  window.addEventListener('pointercancel',endDrag);
  track.addEventListener('pointerdown',e=>{
    if(e.target.closest&&e.target.closest('.range-handle'))return;
    const idx=idxFromX(e.clientX);
    const which=Math.abs(idx-rangeStartIdx)<=Math.abs(idx-rangeEndIdx)?'start':'end';
    setRangeIndex(which,idx);
    applyWindow();
  });
}

/* controls */
function fillDefaults(te){
  const s=scenarioById[te]; if(!s)return;
  const st=document.getElementById('startInput'), en=document.getElementById('endInput');
  st.min=s.forecast_min; st.max=s.forecast_max; en.min=s.forecast_min; en.max=s.forecast_max;
  st.value=s.default_start; en.value=s.default_end;
  setRangeMonths(s,s.default_start,s.default_end);
}
function applyWindow(){
  const te=document.getElementById('trainEndInput').value;
  const st=document.getElementById('startInput').value;
  const en=document.getElementById('endInput').value;
  if(!te){alert('请选择训练截至月份。');return;}
  if(!DATA.meta.months.includes(te)){alert(`训练截至月份 ${te} 没有数据。数据仅覆盖 ${DATA.meta.months[0]} ~ ${DATA.meta.months[DATA.meta.months.length-1]}。请重新选择。`);return;}
  const s=scenarioById[te];
  if(!s){alert(`训练截至月份 ${te} 历史不足 24 个月，无法形成完整滞后特征。可选范围 ${DATA.meta.valid_train_months[0]} ~ ${DATA.meta.valid_train_months[DATA.meta.valid_train_months.length-1]}。请重新选择。`);return;}
  if(!st||!en){alert('请选择预测起始月和结束月。');return;}
  if(st<s.forecast_min||st>s.forecast_max){alert(`训练截至 ${te} 时，预测起始月需在 ${s.forecast_min} ~ ${s.forecast_max} 之间。请重新选择。`);return;}
  if(en<s.forecast_min||en>s.forecast_max){alert(`训练截至 ${te} 时，预测结束月需在 ${s.forecast_min} ~ ${s.forecast_max} 之间。请重新选择。`);return;}
  if(en<st){alert('预测结束月不能早于起始月。请重新选择。');return;}
  if(monthDiff(st,en)+1>12){alert('预测窗口最长 12 个月。请缩短起止范围。');return;}
  const v=buildView(s,st,en);
  if(!v){alert('预测窗口无效，请重新选择。');return;}
  base=s; current=v; setRangeMonths(s,st,en); renderAll();
}
function initControls(){
  const te=document.getElementById('trainEndInput');
  const dataMin=DATA.meta.months[0], dataMax=DATA.meta.months[DATA.meta.months.length-1];
  te.min=shiftMonth(dataMin,-12); te.max=shiftMonth(dataMax,12);
  te.value=DATA.meta.default_scenario;
  bindRange();
  fillDefaults(te.value);
  te.addEventListener('change',()=>{
    const v=te.value;
    if(!DATA.meta.months.includes(v)){
      alert(`训练截至月份 ${v} 没有数据。数据仅覆盖 ${DATA.meta.months[0]} ~ ${DATA.meta.months[DATA.meta.months.length-1]}。已恢复为上一个有效月份 ${base.train_end}。`);
      te.value=base.train_end; fillDefaults(te.value); applyWindow(); return;
    }
    if(!scenarioById[v]){
      alert(`训练截至月份 ${v} 历史不足 24 个月，无法形成完整滞后特征。可选范围 ${DATA.meta.valid_train_months[0]} ~ ${DATA.meta.valid_train_months[DATA.meta.valid_train_months.length-1]}。已恢复为上一个有效月份 ${base.train_end}。`);
      te.value=base.train_end; fillDefaults(te.value); applyWindow(); return;
    }
    fillDefaults(v); applyWindow();
  });
  document.getElementById('startInput').addEventListener('change',applyWindow);
  document.getElementById('endInput').addEventListener('change',applyWindow);
  document.getElementById('applyBtn').addEventListener('click',applyWindow);
}

function catTableHtml(){
  return '<thead><tr><th>品类</th><th>训练销量</th><th>预测销量</th><th>区间下界</th><th>区间上界</th><th>SMAPE</th><th>预测占比</th></tr></thead><tbody>'+
    current.category_metrics.map(c=>`<tr><td>${c.category}</td><td>${fmt(c.train_units)}</td><td>${fmt(c.forecast_units)}</td><td>${fmt(c.lower)}</td><td>${fmt(c.upper)}</td><td>${c.smape}</td><td>${pct(c.share)}</td></tr>`).join('')+'</tbody>';
}
function renderKpis(){
  const m=current.metrics.model;
  const items=[
    ['训练截至',current.train_end,'模型只用此时点前数据'],
    ['可见新数据',current.new_data_month||'-',current.has_new_data?'该月实际已到达':'无新数据月'],
    ['预测区间',current.forecast_start+' ~ '+current.forecast_end,`${monthDiff(current.forecast_start,current.forecast_end)+1} 个月`],
    ['可评估月份',current.evaluable_months+' / '+(monthDiff(current.forecast_start,current.forecast_end)+1),'超出数据的月份不计误差'],
    ['模型 SMAPE',m.smape,'品类-月度平均'],
    ['相对基线改善',pct(current.metrics.improvement_vs_seasonal_naive_pct),'vs 季节朴素']
  ];
  document.getElementById('kpis').innerHTML=items.map(x=>`<div class="kpi"><div class="label">${x[0]}</div><div class="value accent">${x[1]}</div><div class="hint">${x[2]}</div></div>`).join('');
  document.getElementById('scenarioHint').textContent=current.split_rule;
}
function renderOverviewCharts(){
  const c=current.charts;
  mkChart('chartTotal',{type:'line',data:{labels:chartMonths,datasets:[
    {label:'实际销量',data:c.totals.actual,borderColor:'#38bdf8',pointRadius:0,tension:.25,borderWidth:2,fill:false},
    {label:'预测销量',data:c.totals.forecast,borderColor:'#f87171',borderDash:[6,4],pointRadius:0,tension:.25,borderWidth:2,fill:false},
    {label:'区间下界',data:c.totals.lower,borderColor:'rgba(248,113,113,.35)',pointRadius:0,borderWidth:1,fill:false},
    {label:'区间上界',data:c.totals.upper,borderColor:'rgba(248,113,113,.35)',pointRadius:0,borderWidth:1,fill:'-1',backgroundColor:'rgba(248,113,113,.10)'}
  ]},options:baseOptions});
  const colors=['#38bdf8','#a78bfa','#34d399','#fbbf24','#f87171','#22d3ee','#f472b6'];
  mkChart('chartCat',{type:'line',data:{labels:chartMonths,datasets:c.categories.map((x,i)=>({label:x.category,data:x.actual,borderColor:colors[i%colors.length],tension:.25,pointRadius:0,borderWidth:1.6,fill:false}))},options:baseOptions});
  const dough=(id,arr)=>mkChart(id,{type:'doughnut',data:{labels:arr.map(x=>x.name),datasets:[{data:arr.map(x=>x.units),backgroundColor:colors,borderColor:'#121a2e'}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{position:'right',labels:{color:'#94a3b8',boxWidth:12}}}}});
  dough('chartRegion',DATA.region_share); dough('chartStoreType',DATA.store_type_share);
  mkChart('chartDemand',{type:'bar',data:{labels:Object.keys(DATA.demand_level),datasets:[{label:'交易数',data:Object.values(DATA.demand_level),backgroundColor:'#a78bfa'}]},options:baseOptions});
  document.getElementById('catTableOverview').innerHTML=catTableHtml();
}

/* lineage */
function renderLineage(){
  const steps=DATA.lineage.steps;
  document.getElementById('lineageFlow').innerHTML=steps.map((s,i)=>(i?'<div class="arrow">→</div>':'')+
    `<div class="step" data-id="${s.id}"><div class="sid">${s.id}</div><div class="sname">${s.name}</div><div class="stype">${s.type}</div></div>`).join('');
  document.querySelectorAll('.step').forEach(el=>el.addEventListener('click',()=>showStep(el.dataset.id)));
  document.getElementById('lineageTable').innerHTML='<thead><tr><th>步骤</th><th>名称</th><th>类型</th><th>输入行数</th><th>输出行数</th><th>规则</th><th>哈希</th><th>代码位置</th></tr></thead><tbody>'+
    steps.map(s=>`<tr><td>${s.id}</td><td>${s.name}</td><td>${s.type}</td><td>${s.rows_in===null?'-':fmt(s.rows_in)}</td><td>${fmt(s.rows_out)}</td><td>${s.rule}</td><td><code>${s.hash}</code></td><td>${s.code_ref}</td></tr>`).join('')+'</tbody>';
  document.getElementById('lineageRules').innerHTML='<h3 style="margin-top:0">清洗规则</h3><ul>'+DATA.lineage.cleaning_rules.map(x=>`<li>${x.rule}：移除 ${x.rows_removed} 行</li>`).join('')+'</ul><h3>特征规则</h3><ul>'+DATA.lineage.feature_rules.map(x=>`<li>${x}</li>`).join('')+'</ul>';
  showStep('S5');
}
function showStep(id){
  const s=DATA.lineage.steps.find(x=>x.id===id); if(!s) return;
  const extra = id==='S5' ? [['当前窗口规则',current.split_rule]] : [];
  document.getElementById('lineageDetail').innerHTML=[['步骤编号',s.id],['名称',s.name],['类型',s.type],['输入',s.input],['输出',s.output],['输入行数',s.rows_in===null?'-':fmt(s.rows_in)],['输出行数',fmt(s.rows_out)],['处理规则',s.rule],['哈希',s.hash],['代码位置',s.code_ref],...extra].map(x=>`<div class="k">${x[0]}</div><div>${x[1]}</div>`).join('');
}

/* drilldown */
const nodes=DATA.drilldown.nodes, byId={}, byParent={};
nodes.forEach(n=>{byId[n.id]=n;const k=n.parent===null?'ROOT':n.parent;(byParent[k]=byParent[k]||[]).push(n);});
function nodeForecast(n, key){
  const out=Array(chartMonths.length).fill(null);
  const cats=current.charts.categories;
  for(let m=0;m<chartMonths.length;m++){
    let v=0, any=false;
    for(let ci=0;ci<cats.length;ci++){
      const f=cats[ci][key][m];
      if(f!==null&&f!==undefined){any=true;v+=f*(n.cat_shares[ci]||0);}
    }
    if(any)out[m]=+v.toFixed(2);
  }
  return out;
}
function renderTree(){
  const q=(document.getElementById('treeSearch').value||'').trim().toLowerCase();
  const host=document.getElementById('tree');
  if(q){
    const hits=nodes.filter(n=>n.name.toLowerCase().includes(q)||JSON.stringify(n.dims).toLowerCase().includes(q)).slice(0,80);
    host.innerHTML='<div class="note" style="margin-bottom:8px">匹配 '+hits.length+' 个节点（最多 80）</div>'+hits.map(n=>treeRow(n,0)).join('');
  }else{
    function walk(parent,depth){return (byParent[parent]||[]).sort((a,b)=>b.units-a.units).map(n=>{
      const kids=(byParent[n.id]||[]).length, open=expanded.has(n.id);
      const row=treeRow(n,depth,kids,open);
      return row+(open?walk(n.id,depth+1):'');
    }).join('');}
    host.innerHTML=walk('ROOT',0);
  }
  host.querySelectorAll('.tree-row').forEach(r=>r.addEventListener('click',()=>{selectedId=r.dataset.id;renderTree();showNode(selectedId);}));
  host.querySelectorAll('[data-toggle]').forEach(c=>c.addEventListener('click',e=>{e.stopPropagation();const id=c.dataset.toggle;expanded.has(id)?expanded.delete(id):expanded.add(id);renderTree();}));
}
function treeRow(n,depth,kids,open){
  return `<div class="tree-row ${n.id===selectedId?'selected':''}" data-id="${n.id}" style="padding-left:${6+depth*14}px">
    <span class="tree-caret" data-toggle="${n.id}">${kids?(open?'▾':'▸'):'·'}</span>
    <span class="tree-name">${n.name}</span><span class="tree-cat">${n.dims.category||'-'}</span>
    <span class="tree-meta">${fmt(n.units)}</span></div>`;
}
function showNode(id){
  const n=byId[id]; if(!n) return;
  document.getElementById('nodeTitle').textContent=n.name;
  document.getElementById('nodeKpis').innerHTML=[['销量合计',fmt(n.units)],['销售额',fmt(n.sales)],['交易数',fmt(n.txn_count)],['占总销量',pct(n.share)]].map(x=>`<div class="kpi"><div class="label">${x[0]}</div><div class="value">${x[1]}</div></div>`).join('');
  document.getElementById('nodeDims').textContent='维度：'+JSON.stringify(n.dims);
  mkChart('chartNode',{type:'line',data:{labels:chartMonths,datasets:[
    {label:'实际销量',data:n.actual_monthly,borderColor:'#38bdf8',pointRadius:0,tension:.25,borderWidth:2,fill:false},
    {label:'当前窗口预测',data:nodeForecast(n,'forecast'),borderColor:'#f87171',borderDash:[6,4],pointRadius:0,tension:.25,borderWidth:2,fill:false},
    {label:'区间下界',data:nodeForecast(n,'lower'),borderColor:'rgba(248,113,113,.3)',pointRadius:0,borderWidth:1,fill:false},
    {label:'区间上界',data:nodeForecast(n,'upper'),borderColor:'rgba(248,113,113,.3)',pointRadius:0,borderWidth:1,fill:'-1',backgroundColor:'rgba(248,113,113,.10)'}
  ]},options:baseOptions});
  showRaw(n);
}
function showRaw(n){
  const dims=DATA.raw.dims;
  const idx=(k,v)=>dims[k].indexOf(v);
  const recs=DATA.raw.records.filter(r=>{
    const d=n.dims;
    if(d.region && r[1]!==idx('regions',d.region)) return false;
    if(d.city && r[2]!==idx('cities',d.city)) return false;
    if(d.store_type && r[4]!==idx('store_types',d.store_type)) return false;
    if(d.category && r[5]!==idx('categories',d.category)) return false;
    if(d.product && r[6]!==idx('products',d.product)) return false;
    return true;
  });
  const name=(k,i)=>dims[k][i];
  const shown=recs.slice(0,200);
  document.getElementById('rawInfo').textContent='当前节点匹配 '+recs.length+' 条基础交易，展示前 '+shown.length+' 条。';
  document.getElementById('rawTable').innerHTML='<thead><tr><th>日期</th><th>区域</th><th>城市</th><th>门店</th><th>门店类型</th><th>品类</th><th>商品</th><th>子类</th><th>品牌</th><th>销量</th><th>单价</th><th>折扣%</th><th>促销</th><th>节假日</th><th>销售额</th><th>需求等级</th></tr></thead><tbody>'+
    shown.map(r=>`<tr><td>${r[0]}</td><td>${name('regions',r[1])}</td><td>${name('cities',r[2])}</td><td>${name('stores',r[3])}</td><td>${name('store_types',r[4])}</td><td>${name('categories',r[5])}</td><td>${name('products',r[6])}</td><td>${name('subcategories',r[7])}</td><td>${name('brands',r[8])}</td><td>${r[9]}</td><td>${r[10]}</td><td>${r[11]}</td><td>${r[12]?'是':'否'}</td><td>${r[13]?'是':'否'}</td><td>${fmt(r[14])}</td><td>${name('demand_levels',r[15])}</td></tr>`).join('')+'</tbody>';
}

/* model */
function selectedValues(key){
  const idx=chartMonths.findIndex(m=>m===current.forecast_start);
  const len=monthDiff(current.forecast_start,current.forecast_end)+1;
  return current.charts.categories.map(c=>c[key].slice(idx,idx+len));
}
function renderModel(){
  const mo=current.model, mm=current.metrics.model;
  document.getElementById('modelInfo').innerHTML=[['算法',mo.algorithm],['目标',mo.target],['最长预测跨度',mo.horizon_months+' 个月'],['max_iter',mo.params.max_iter],['learning_rate',mo.params.learning_rate],['max_leaf_nodes',mo.params.max_leaf_nodes],['min_samples_leaf',mo.params.min_samples_leaf],['L2 正则',mo.params.l2_regularization],['随机种子',mo.params.random_state],['区间方法',mo.interval],['重要性依据',mo.importance_basis]].map(x=>`<div class="k">${x[0]}</div><div>${x[1]}</div>`).join('');
  let rows='<thead><tr><th>模型</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>SMAPE</th></tr></thead><tbody><tr><td><b>全局 GBM</b></td><td>${mm.mae}</td><td>${mm.rmse}</td><td>${mm.mape}%</td><td>${mm.smape}</td></tr>';
  Object.entries(current.metrics.baselines).forEach(([k,v])=>{rows+=`<tr><td>${k}</td><td>${v.mae}</td><td>${v.rmse}</td><td>${v.mape}%</td><td>${v.smape}</td></tr>`;});
  document.getElementById('metricTable').innerHTML=rows+'</tbody>';
  document.getElementById('catTableModel').innerHTML=catTableHtml();
  const vals=[mm.smape,...Object.values(current.metrics.baselines).map(x=>x.smape)];
  mkChart('chartMetric',{type:'bar',data:{labels:['全局 GBM',...Object.keys(current.metrics.baselines)],datasets:[{label:'SMAPE',data:vals,backgroundColor:['#38bdf8','#64748b','#64748b','#64748b']}]},options:{...baseOptions,plugins:{legend:{display:false}}}});
  const labels=monthRange(current.forecast_start,current.forecast_end);
  mkChart('chartCatForecast',{type:'line',data:{labels,datasets:selectedValues('forecast').map((data,i)=>({label:current.charts.categories[i].category,data,borderWidth:2,pointRadius:0,tension:.25}))},options:baseOptions});
  document.getElementById('intervalInfo').innerHTML=`<ul><li>原始 P10/P90 覆盖率：<b>${pct(mo.raw_interval_coverage)}</b>，宽度 ${fmt(mo.raw_interval_width)}</li><li>校准后覆盖率：<b class="good">${pct(mo.calibrated_interval_coverage)}</b>，宽度 ${fmt(mo.calibrated_interval_width)}，偏移 c=${mo.conformal_offset}</li><li>当前窗口可评估月份：${current.evaluable_months} / ${labels.length}</li></ul>`;
}

/* explanation */
function renderExplain(){
  const imp=current.explanation.global_importance;
  document.getElementById('impBasis').textContent='置换重要性依据：'+current.model.importance_basis+'。数值 = 打乱该特征后 MAE 的增加量。';
  mkChart('chartImportance',{type:'bar',data:{labels:imp.map(x=>x.feature),datasets:[{label:'MAE 增加',data:imp.map(x=>x.importance),backgroundColor:'#a78bfa'}]},options:{...baseOptions,indexAxis:'y',plugins:{legend:{display:false}}}});
  document.getElementById('logicCards').innerHTML=DATA.explanation_logic.map((x,i)=>`<div style="margin-bottom:10px"><span class="pill">逻辑 ${i+1}</span><span style="font-size:13px">${x}</span></div>`).join('');
  const cats=[...new Set(current.explanation.local_explanations.map(x=>x.category))];
  document.getElementById('explainCat').innerHTML='<option value="all">全部品类</option>'+cats.map(c=>`<option value="${c}">${c}</option>`).join('');
  function table(){
    const f=document.getElementById('explainCat').value;
    const list=current.explanation.local_explanations.filter(x=>f==='all'||x.category===f);
    document.getElementById('explainTable').innerHTML='<thead><tr><th>品类</th><th>月份</th><th>实际</th><th>预测</th><th>主要贡献因子</th></tr></thead><tbody>'+list.map(x=>`<tr><td>${x.category}</td><td>${x.month}</td><td>${fmt(x.actual)}</td><td>${fmt(x.predicted)}</td><td>${x.top_factors.map(t=>`<span class="pill">${t.feature} ${t.value} → ${t.contribution}（${t.direction}）</span>`).join('')}</td></tr>`).join('')+'</tbody>';
  }
  document.getElementById('explainCat').addEventListener('change',table); table();
}

/* method */
function renderMethod(){
  const s=DATA.source;
  document.getElementById('sourceInfo').innerHTML=[['数据集',s.name],['来源',`<a href="${s.url}" target="_blank">${s.url}</a>`],['许可',s.license],['原始记录',fmt(s.raw_rows)+' 行 / '+s.raw_columns+' 列'],['实际覆盖',s.raw_date_range[0]+' ~ '+s.raw_date_range[1]],['SHA-256',`<code>${s.raw_sha256}</code>`],['性质','合成数据，不代表真实市场']].map(x=>`<div class="k">${x[0]}</div><div>${x[1]}</div>`).join('');
  document.getElementById('featureRules').innerHTML=DATA.lineage.feature_rules.map(x=>`<li>${x}</li>`).join('');
  document.getElementById('limitations').innerHTML=DATA.limitations.map(x=>`<li>${x}</li>`).join('');
}

/* metrics glossary: definition + formula + live worked example */
function firstEvalPair(){
  const fm=base.forecast_months, cats=base.charts.categories;
  let fallback=null;
  for(let ci=0;ci<cats.length;ci++){
    const c=cats[ci];
    for(let i=0;i<fm.length;i++){
      if(!inWindow(fm[i],current.forecast_start,current.forecast_end))continue;
      const p=c.pred[i];
      if(p===null||p===undefined)continue;
      const a=c.actual[i];
      const row={cat:c.category,month:fm[i],actual:a,pred:p,seasonal:c.seasonal[i],
                 low:c.low[i],high:c.high[i],raw_low:c.raw_low[i],raw_high:c.raw_high[i]};
      if(a!==null&&a!==undefined)return row;
      if(!fallback)fallback=row;
    }
  }
  return fallback;
}
function coverageCount(){
  const fm=base.forecast_months, cats=base.charts.categories;
  let n=0,hit=0,hitRaw=0;
  cats.forEach(c=>fm.forEach((m,i)=>{
    if(!inWindow(m,current.forecast_start,current.forecast_end))return;
    const a=c.actual[i],lo=c.low[i],hi=c.high[i],rlo=c.raw_low[i],rhi=c.raw_high[i];
    if(a===null||a===undefined||lo===null||lo===undefined||hi===null||hi===undefined)return;
    n++; if(a>=lo&&a<=hi)hit++;
    if(rlo!==null&&rlo!==undefined&&rhi!==null&&rhi!==undefined&&a>=rlo&&a<=rhi)hitRaw++;
  }));
  return {n,hit,hitRaw};
}
function mcard(title,tag,def,formula,steps,read){
  return `<div class="card"><h3>${title} <span class="mtag">${tag}</span></h3>`+
    `<div class="mdef"><b style="color:var(--text)">定义：</b>${def}</div><div class="formula">公式：${formula}</div>`+
    `<div class="mex"><b>用当前窗口算一遍</b>${steps.map(s=>`<span class="step">${s}</span>`).join('')}</div>`+
    `<div class="mread"><b>怎么读：</b>${read}</div></div>`;
}
function renderMetrics(){
  const mm=current.metrics.model, mo=current.model, pair=firstEvalPair();
  const len=monthDiff(current.forecast_start,current.forecast_end)+1;
  const labels=monthRange(current.forecast_start,current.forecast_end);
  const cov=coverageCount();
  const imp=current.metrics.improvement_vs_seasonal_naive_pct;
  const baseS=current.metrics.baselines['季节朴素（t-12）'].smape;
  const cards=[];
  const noEval='当前窗口全部超出数据范围，没有实际值，误差类指标不计算。';
  const absDiff=pair&&pair.actual!==null&&pair.actual!==undefined?Math.abs(pair.pred-pair.actual):null;
  const smapeOne=absDiff!==null?200*absDiff/(Math.abs(pair.pred)+Math.abs(pair.actual)||1e-9):null;
  const mapeOne=pair&&pair.actual?absDiff/Math.abs(pair.actual)*100:null;

  cards.push(mcard('SMAPE','越低越好',
    '对称平均绝对百分比误差。衡量预测平均偏离真实值多少百分比，0% 为完美。用相对误差而非绝对件数，因此大店小店可放在同一把尺子上比较。',
    'SMAPE = 100/n × Σ 2|预测 − 实际| / (|预测| + |实际|)',
    pair&&absDiff!==null?[
      `取 ${pair.cat} 品类 ${pair.month}：实际 ${fmt(pair.actual)}，预测 ${fmt(pair.pred)}`,
      `单项 = 2×|${fmt(pair.pred)} − ${fmt(pair.actual)}| / (${fmt(pair.pred)} + ${fmt(pair.actual)}) ×100 = <b>${smapeOne.toFixed(2)}%</b>`,
      `当前窗口 ${mm.n} 个品类-月对全部照此计算并求平均 → 模型 SMAPE = <b>${mm.smape}</b>`
    ]:[noEval],
    '主指标。12% 表示平均错约 12%。分母用两者绝对值之和（对称），高估低估一视同仁；实际与预测都为 0 时该项按 0 处理。'));

  cards.push(mcard('较基线改善','越高越好',
    '模型相对"季节朴素"基线的准确率提升幅度。基线是不看数据、简单用去年同月（t-12）作为预测，作为参照下限。',
    '改善% = (基线 SMAPE − 模型 SMAPE) / 基线 SMAPE × 100',
    [
      `季节朴素基线 SMAPE = <b>${baseS}</b>`,
      `模型 SMAPE = <b>${mm.smape}</b>`,
      `改善 = (${baseS} − ${mm.smape}) / ${baseS} ×100 = <b>${imp}%</b>`
    ],
    '正值表示比"照抄去年"更准。改善越大，说明模型学到的规律越有价值；若为负，说明模型还不如简单基线。'));

  cards.push(mcard('区间覆盖率','越接近 80% 越好',
    '真实值落在预测区间 [下界, 上界] 内的比例。检验区间是否"说到做到"：标 80% 区间，就该约有 80% 的真实值被罩住。',
    '覆盖率 = 落入区间的品类-月数 / 可评估品类-月数 × 100',
    [
      `当前窗口可比对 ${cov.n} 个（可评估月 × 品类）`,
      `校准后命中 ${cov.hit} 个 → ${cov.hit}/${cov.n} ×100 = <b>${mo.calibrated_interval_coverage}%</b>`,
      `原始区间命中 ${cov.hitRaw} 个 → <b>${mo.raw_interval_coverage}%</b>`,
      `校准偏移 c = ${mo.conformal_offset}（把区间整体加宽，使覆盖率靠近 80%）`
    ],
    '太低说明区间太窄、过于自信；太高说明区间太宽、没信息量。校准后应接近目标 80%。'));

  cards.push(mcard('区间宽度','越窄越好',
    '预测区间上界减下界，表示不确定性的大小。宽度和覆盖率要一起看：覆盖率达标的前提下，区间越窄越有用。',
    '宽度 = 上界 − 下界',
    pair&&pair.low!==null&&pair.high!==null?[
      `取 ${pair.cat} 品类 ${pair.month}：区间 [${fmt(pair.low)}, ${fmt(pair.high)}]`,
      `宽度 = ${fmt(pair.high)} − ${fmt(pair.low)} = <b>${fmt(pair.high-pair.low)}</b>`,
      `当前窗口平均宽度：原始 ${fmt(mo.raw_interval_width)}，校准后 <b>${fmt(mo.calibrated_interval_width)}</b>`
    ]:[noEval],
    '校准会加宽区间（偏移量 c），因此校准后宽度大于原始宽度——这是用一点宽度换覆盖率达标。'));

  cards.push(mcard('可评估月份','越大越好',
    '窗口内有真实值、可以计算误差的月份数。超出数据范围（晚于 2026-12）的月份只有预测，没有实际值，不计入误差。',
    '可评估月 = 窗口内 actual 非空的月份数',
    [
      `当前窗口 ${labels[0]} ~ ${labels[labels.length-1]}，共 ${len} 个月`,
      `有实际值的月份：${current.evaluable_months} 个`,
      `无实际值的月份：${len-current.evaluable_months} 个（未来月，只展示预测，不算误差）`
    ],
    '若窗口整体落在未来，可评估月为 0，此时 SMAPE 等指标无意义；看板只展示预测与区间。'));

  cards.push(mcard('MAE','越低越好',
    '平均绝对误差。预测与真实值平均差多少件（同单位）。直观，但受量纲影响，大数值品类会主导。',
    'MAE = Σ|预测 − 实际| / n',
    pair&&absDiff!==null?[
      `取 ${pair.cat} 品类 ${pair.month}：|${fmt(pair.pred)} − ${fmt(pair.actual)}| = <b>${fmt(absDiff)}</b>`,
      `当前窗口 ${mm.n} 个品类-月对取平均 → MAE = <b>${mm.mae}</b>`
    ]:[noEval],
    '单位为"件"。适合直观理解误差规模；跨品类比较时用 SMAPE 更公平。'));

  cards.push(mcard('RMSE','越低越好',
    '均方根误差。先平方再开方，对大误差惩罚更重——偶尔猜错很多会显著抬高 RMSE。',
    'RMSE = √( Σ(预测 − 实际)² / n )',
    pair&&absDiff!==null?[
      `取 ${pair.cat} 品类 ${pair.month}：(预测 − 实际)² = ${fmt(absDiff)}² = <b>${fmt(absDiff*absDiff)}</b>`,
      `全部求平均再开方 → RMSE = <b>${mm.rmse}</b>`
    ]:[noEval],
    '比 MAE 更"怕"离群的大错。若 RMSE 远大于 MAE，说明存在少数误差很大的月份。'));

  cards.push(mcard('MAPE','越低越好',
    '平均绝对百分比误差。按"相对真实值"的百分比算误差。缺点是真实值接近 0 时会放大到很大。',
    'MAPE = 100/n × Σ |预测 − 实际| / |实际|',
    pair&&mapeOne!==null?[
      `取 ${pair.cat} 品类 ${pair.month}：|${fmt(pair.pred)} − ${fmt(pair.actual)}| / ${fmt(pair.actual)} ×100 = <b>${mapeOne.toFixed(2)}%</b>`,
      `全部求平均 → MAPE = <b>${mm.mape}%</b>`
    ]:[noEval],
    '真实值为 0 时该项跳过。正因为这个缺陷，主指标改用对称的 SMAPE。'));

  const cm=current.category_metrics[0];
  if(cm){
    const totalPred=current.category_metrics.reduce((a,x)=>a+x.forecast_units,0);
    cards.push(mcard('预测销量 / 训练销量','看规模',
      '某品类在训练期的实际销量合计，与当前窗口的预测销量合计。预测占比 = 该品类预测销量 ÷ 全部品类预测销量。',
      '预测占比 = 品类预测销量 / 全部品类预测销量 × 100',
      [
        `${cm.category}：训练销量 <b>${fmt(cm.train_units)}</b>，当前窗口预测销量 <b>${fmt(cm.forecast_units)}</b>`,
        `全部品类预测销量合计 = ${fmt(totalPred)}`,
        `预测占比 = ${fmt(cm.forecast_units)} / ${fmt(totalPred)} ×100 = <b>${pct(cm.share)}</b>`
      ],
      '训练销量是历史规模，预测销量是未来窗口体量，二者口径不同（时间跨度不同），不要直接当增长率解读。'));
  }

  const le=current.explanation.local_explanations[0];
  if(le&&le.top_factors&&le.top_factors.length){
    const f=le.top_factors[0];
    cards.push(mcard('局部贡献（代理模型）','解释单条预测',
      '某次预测中，每个特征把预测值往上或往下推了多少。贡献 = 标准化特征值 × Ridge 代理模型系数；正为推高，负为拉低。',
      '局部贡献_j = 标准化特征 z_j × 代理系数 β_j',
      [
        `取 ${le.category} 品类 ${le.month}：实际 ${fmt(le.actual)}，预测 ${fmt(le.predicted)}`,
        `特征 ${f.feature}：标准化值 ${f.value} → 贡献 <b>${f.contribution}（${f.direction}）</b>`,
        `该月前 ${le.top_factors.length} 个主要因子见"诊断与解释"页`
      ],
      '这是代理模型的近似解释，不等同于精确 SHAP 值；用于理解驱动方向，不用于精确归因。'));
  }

  const gi=current.explanation.global_importance.filter(x=>x.importance>0)[0]||current.explanation.global_importance[0];
  if(gi){
    cards.push(mcard('置换重要性','越高越重要',
      '打乱某个特征后模型误差上升多少。误差上升越多，说明模型越依赖该特征。',
      '重要性 = 打乱特征后的 MAE − 原始 MAE',
      [
        `依据：${current.model.importance_basis}`,
        `特征 ${gi.feature}：打乱后 MAE 增加 <b>${gi.importance}</b>`,
        `全部特征按重要性排序见"诊断与解释"页图表`
      ],
      '数值越正越重要；接近 0 表示该特征对当前预测几乎无影响。重要性是全局视角，不代表某一单条预测。'));
  }

  cards.push(mcard('钻取节点预测','份额映射',
    '钻取树里任意节点的预测：先得到品类层预测，再乘以该节点在基准年（2025）的品类份额并求和。',
    '节点预测 = Σ_c 品类预测_c × 节点品类份额_c',
    [
      `取品类 A：当前窗口预测 ${fmt(current.category_metrics[0]?current.category_metrics[0].forecast_units:0)}`,
      `某节点该品类 2025 年份额见"钻取分析"页节点详情`,
      `逐品类相乘后求和，得到该节点各月预测（随窗口切换实时重算）`
    ],
    '节点预测不是为每个节点单独训练的模型，而是由品类预测按历史份额映射得到；适合看结构分布，不保证每个节点的独立精度。'));

  document.getElementById('metricCards').innerHTML=cards.join('');
}

function renderAll(){
  renderKpis(); renderOverviewCharts(); renderLineage();
  showNode(selectedId); renderModel(); renderExplain(); renderMethod(); renderMetrics();
}
initControls();
current=buildView(base,DATA.meta.default_start,DATA.meta.default_end);
renderTree();
renderAll();
</script>
</body>
</html>
"""


def main() -> None:
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    raw = payload["raw"]
    dims = raw["dims"]
    recs = raw["records"]
    total = sum(r[14] for r in recs)
    region_sum = {}
    type_sum = {}
    demand = {}
    for r in recs:
        region_sum[r[1]] = region_sum.get(r[1], 0) + r[14]
        type_sum[r[4]] = type_sum.get(r[4], 0) + r[14]
        demand[r[15]] = demand.get(r[15], 0) + 1
    payload["region_share"] = [{"name": dims["regions"][i], "units": round(v, 2),
                                "share": round(v / total * 100, 2)} for i, v in sorted(region_sum.items(), key=lambda x: -x[1])]
    payload["store_type_share"] = [{"name": dims["store_types"][i], "units": round(v, 2),
                                    "share": round(v / total * 100, 2)} for i, v in sorted(type_sum.items(), key=lambda x: -x[1])]
    payload["demand_level"] = {dims["demand_levels"][i]: v for i, v in demand.items()}

    data_js = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DATA__", data_js)
    OUT.write_text(html, encoding="utf-8")
    print(f"[OK] wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
