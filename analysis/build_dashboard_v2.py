"""Build the Chinese dashboard index.html from dashboard_data_v2.json."""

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
<title>零售需求预测 · 中文看板</title>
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
header{padding:22px 28px 14px;border-bottom:1px solid var(--border);background:linear-gradient(135deg,#0d1730,#111b33)}
header h1{margin:0;font-size:24px;letter-spacing:.5px}
header .sub{margin-top:6px;color:var(--muted);font-size:13px}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;background:rgba(56,189,248,.12);color:var(--accent);border:1px solid rgba(56,189,248,.35);font-size:12px;margin-right:8px}
.tabs{display:flex;gap:4px;padding:10px 28px 0;border-bottom:1px solid var(--border);overflow-x:auto}
.tabs button{background:transparent;border:0;color:var(--muted);padding:10px 16px;cursor:pointer;font-size:14px;white-space:nowrap;border-bottom:2px solid transparent}
.tabs button:hover{color:var(--text)}
.tabs button.active{color:var(--accent);border-bottom-color:var(--accent)}
main{padding:20px 28px 40px;max-width:1600px;margin:0 auto}
.tab-pane{display:none}
.tab-pane.active{display:block}
.grid{display:grid;gap:16px}
.g2{grid-template-columns:repeat(2,minmax(0,1fr))}
.g3{grid-template-columns:repeat(3,minmax(0,1fr))}
.g4{grid-template-columns:repeat(4,minmax(0,1fr))}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;box-shadow:var(--shadow)}
.card h3{margin:0 0 12px;font-size:15px;font-weight:600}
.card .desc{color:var(--muted);font-size:12px;margin:-6px 0 12px}
.kpi{background:linear-gradient(145deg,var(--panel2),var(--panel));border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.kpi .label{color:var(--muted);font-size:12px}
.kpi .value{font-size:22px;font-weight:700;margin-top:4px}
.kpi .hint{font-size:11px;color:var(--muted);margin-top:4px}
.good{color:var(--good)}.bad{color:var(--bad)}.warn{color:var(--warn)}.accent{color:var(--accent)}
.chart-box{position:relative;height:300px}
.chart-box.small{height:240px}
.chart-box.tall{height:360px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--border);vertical-align:top}
th{color:var(--muted);font-weight:600;position:sticky;top:0;background:var(--panel)}
tr:hover td{background:rgba(255,255,255,.02)}
.scroll{max-height:420px;overflow:auto;border:1px solid var(--border);border-radius:8px}
.lineage{display:flex;align-items:stretch;gap:8px;flex-wrap:wrap}
.step{flex:1 1 150px;min-width:150px;background:var(--panel2);border:1px solid var(--border);border-radius:10px;padding:12px;cursor:pointer;transition:.15s}
.step:hover{border-color:var(--accent);transform:translateY(-2px)}
.step .sid{font-size:11px;color:var(--accent)}
.step .sname{font-weight:600;margin:4px 0;font-size:13px}
.step .stype{font-size:11px;color:var(--muted)}
.arrow{align-self:center;color:var(--muted);font-size:18px}
.split{display:grid;grid-template-columns:380px minmax(0,1fr);gap:16px}
.tree-wrap{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px;max-height:680px;overflow:auto}
.tree-row{display:flex;align-items:center;gap:6px;padding:5px 6px;border-radius:6px;cursor:pointer;font-size:13px}
.tree-row:hover{background:rgba(255,255,255,.04)}
.tree-row.selected{background:rgba(56,189,248,.14);color:var(--accent)}
.tree-caret{width:14px;text-align:center;color:var(--muted);user-select:none}
.tree-name{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tree-meta{font-size:11px;color:var(--muted)}
.search{width:100%;background:var(--panel2);border:1px solid var(--border);color:var(--text);padding:8px 10px;border-radius:8px;margin-bottom:10px}
.btn{background:var(--panel2);border:1px solid var(--border);color:var(--text);padding:6px 10px;border-radius:7px;cursor:pointer;font-size:12px}
.btn:hover{border-color:var(--accent)}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;background:rgba(167,139,250,.12);color:var(--accent2);font-size:11px;margin-right:5px}
.formula{background:var(--panel2);border-left:3px solid var(--accent);padding:10px 12px;border-radius:6px;font-family:Consolas,Monaco,monospace;font-size:12px;color:#cbd5e1;overflow-x:auto;margin:8px 0}
.note{font-size:12px;color:var(--muted)}
ul{padding-left:20px;margin:8px 0}li{margin:4px 0;font-size:13px}
.kv{display:grid;grid-template-columns:130px 1fr;gap:6px 12px;font-size:13px}
.kv .k{color:var(--muted)}
@media(max-width:1100px){.g4{grid-template-columns:repeat(2,1fr)}.g3{grid-template-columns:repeat(2,1fr)}.split{grid-template-columns:1fr}}
@media(max-width:700px){.g2,.g3,.g4{grid-template-columns:1fr}main{padding:14px}header{padding:16px}}
</style>
</head>
<body>
<header>
  <h1><span class="badge">公开数据重跑版</span>零售需求预测 · 中文看板</h1>
  <div class="sub">数据源：Kaggle Retail Sales Forecast Dataset 2026 ｜ 建模粒度：品类 × 月 ｜ 预测跨度：12 个月 ｜ 全链路血缘与钻取追溯</div>
</header>
<nav class="tabs">
  <button class="active" data-tab="overview">总览</button>
  <button data-tab="lineage">数据血缘</button>
  <button data-tab="drill">钻取分析</button>
  <button data-tab="model">预测与模型</button>
  <button data-tab="explain">诊断与解释</button>
  <button data-tab="method">方法说明</button>
</nav>
<main>
<!-- ============ 总览 ============ -->
<section class="tab-pane active" id="tab-overview">
  <div class="grid g4" id="kpis"></div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card">
      <h3>月度总需求：实际 vs 预测</h3>
      <div class="desc">2026 年为留出集；阴影为校准后的 80% 预测区间</div>
      <div class="chart-box tall"><canvas id="chartTotal"></canvas></div>
    </div>
    <div class="card">
      <h3>各品类月度实际销量</h3>
      <div class="desc">7 个品类，2023-01 ~ 2026-12</div>
      <div class="chart-box tall"><canvas id="chartCat"></canvas></div>
    </div>
  </div>
  <div class="grid g3" style="margin-top:16px">
    <div class="card"><h3>区域销量占比</h3><div class="chart-box small"><canvas id="chartRegion"></canvas></div></div>
    <div class="card"><h3>门店类型销量占比</h3><div class="chart-box small"><canvas id="chartStoreType"></canvas></div></div>
    <div class="card"><h3>需求等级分布</h3><div class="chart-box small"><canvas id="chartDemand"></canvas></div></div>
  </div>
  <div class="card" style="margin-top:16px">
    <h3>关键结论</h3>
    <ul>
      <li>公开数据实际覆盖 <b>2023-01 ~ 2026-12</b>；未找到可公开下载的同粒度 2021–2022 数据，因此未编造或外推该区间。</li>
      <li>25,000 笔交易分散在 100 门店 × 500 商品，日粒度极稀疏，故主模型在<b>品类-月度</b>粒度建模。</li>
      <li>全局 GBM 的 SMAPE 为 <b id="kpiSmapeInline"></b>，相对季节朴素基线改善 <b id="kpiImproveInline"></b>。</li>
      <li>所有销量与外部特征至少滞后 12 个月，等价于“站在 2025 年末预测 2026 年”。</li>
    </ul>
  </div>
</section>

<!-- ============ 数据血缘 ============ -->
<section class="tab-pane" id="tab-lineage">
  <div class="card">
    <h3>数据血缘链路（点击查看每一步的输入、输出、规则与哈希）</h3>
    <div class="lineage" id="lineageFlow"></div>
  </div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card">
      <h3>步骤详情</h3>
      <div id="lineageDetail" class="kv"></div>
    </div>
    <div class="card">
      <h3>清洗与特征规则</h3>
      <div id="lineageRules"></div>
    </div>
  </div>
  <div class="card" style="margin-top:16px">
    <h3>全部步骤明细</h3>
    <div class="scroll"><table id="lineageTable"></table></div>
  </div>
</section>

<!-- ============ 钻取分析 ============ -->
<section class="tab-pane" id="tab-drill">
  <div class="split">
    <div class="tree-wrap">
      <input id="treeSearch" class="search" placeholder="搜索区域 / 城市 / 门店类型 / 品类 / 商品">
      <div id="tree"></div>
    </div>
    <div>
      <div class="card">
        <h3 id="nodeTitle">选择一个节点开始钻取</h3>
        <div class="desc">路径：全部 → 区域 → 城市 → 门店类型 → 品类 → Top3 商品</div>
        <div id="nodeKpis" class="grid g4"></div>
        <div id="nodeDims" class="note" style="margin-top:10px"></div>
      </div>
      <div class="card" style="margin-top:16px">
        <h3>节点实际与预测</h3>
        <div class="desc">节点预测 = 品类预测 × 该节点 2025 年品类占比；阴影为区间</div>
        <div class="chart-box tall"><canvas id="chartNode"></canvas></div>
      </div>
      <div class="card" style="margin-top:16px">
        <h3>预测逻辑说明</h3>
        <div class="formula">F(node,m) = Σ_c F(category_c,m) × share(node,c,2025)</div>
        <div class="note">区域 / 城市 / 门店类型节点会汇总其下所有品类；品类节点直接采用主模型输出；商品节点按 2025 年商品占比拆分所属品类预测。</div>
      </div>
    </div>
  </div>
</section>

<!-- ============ 预测与模型 ============ -->
<section class="tab-pane" id="tab-model">
  <div class="grid g2">
    <div class="card">
      <h3>模型配置</h3>
      <div id="modelInfo" class="kv"></div>
    </div>
    <div class="card">
      <h3>指标对比（留出集 2026）</h3>
      <div class="scroll"><table id="metricTable"></table></div>
    </div>
  </div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card"><h3>SMAPE 对比（越低越好）</h3><div class="chart-box small"><canvas id="chartMetric"></canvas></div></div>
    <div class="card"><h3>2026 年各品类预测</h3><div class="chart-box small"><canvas id="chartCatForecast"></canvas></div></div>
  </div>
  <div class="card" style="margin-top:16px">
    <h3>区间校准效果</h3>
    <div id="intervalInfo"></div>
  </div>
</section>

<!-- ============ 诊断与解释 ============ -->
<section class="tab-pane" id="tab-explain">
  <div class="grid g2">
    <div class="card">
      <h3>全局特征重要性（置换法）</h3>
      <div class="desc">数值 = 打乱该特征后 MAE 的增加量，越大越重要</div>
      <div class="chart-box tall"><canvas id="chartImportance"></canvas></div>
    </div>
    <div class="card">
      <h3>模型结果为什么可信</h3>
      <div id="logicCards"></div>
    </div>
  </div>
  <div class="card" style="margin-top:16px">
    <h3>局部解释（代理模型贡献）</h3>
    <div class="desc">贡献 = 标准化特征值 × Ridge 代理系数；正值推高预测，负值拉低预测</div>
    <div style="margin-bottom:10px"><select id="explainCat" class="btn"></select></div>
    <div class="scroll"><table id="explainTable"></table></div>
  </div>
</section>

<!-- ============ 方法说明 ============ -->
<section class="tab-pane" id="tab-method">
  <div class="grid g2">
    <div class="card">
      <h3>数据与范围</h3>
      <div id="sourceInfo"></div>
      <h3 style="margin-top:16px">建模粒度</h3>
      <p class="note">原始交易 25,000 笔，分布在 100 门店 × 500 商品 × 48 个月。日粒度下大量单元格为零，直接拟合 500 条日序列会过拟合噪声。因此聚合成 7 个品类 × 48 个月 = 336 个面板单元。</p>
    </div>
    <div class="card">
      <h3>防泄漏设计</h3>
      <ul id="featureRules"></ul>
      <h3 style="margin-top:16px">评估协议</h3>
      <p class="note">按时间切分：2023-01 ~ 2025-12 训练，2026-01 ~ 2026-12 测试，不随机打乱。测试期在训练中从未出现。</p>
    </div>
  </div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card">
      <h3>公式说明</h3>
      <div class="formula">SMAPE = 100/n × Σ 2|预测 - 实际| / (|预测| + |实际|)</div>
      <div class="formula">区间 = [P10 - c, P90 + c]；c = 校准集 max(P10 - y, y - P90, 0) 的 80% 分位数</div>
      <div class="formula">局部贡献_j = β_j × z_j；z 为标准化特征，β 为代理模型系数</div>
      <div class="formula">钻取预测 = Σ_c 品类预测_c × 节点 2025 年品类占比_c</div>
    </div>
    <div class="card">
      <h3>局限与边界</h3>
      <ul id="limitations"></ul>
    </div>
  </div>
</section>
</main>

<script>
const DATA = __DATA__;
const charts = {};
const fmt = n => (n===null||n===undefined||Number.isNaN(n)) ? '-' : Number(n).toLocaleString('zh-CN',{maximumFractionDigits:1});
const pct = n => (n===null||n===undefined) ? '-' : Number(n).toFixed(1)+'%';

function mkChart(id, config){
  const el = document.getElementById(id);
  if(!el || typeof Chart === 'undefined') return;
  if(charts[id]) charts[id].destroy();
  charts[id] = new Chart(el, config);
}
const baseOptions = {
  responsive:true, maintainAspectRatio:false,
  plugins:{legend:{labels:{color:'#94a3b8',boxWidth:12}},tooltip:{}},
  scales:{
    x:{ticks:{color:'#94a3b8',maxTicksLimit:14},grid:{color:'rgba(148,163,184,.08)'}},
    y:{ticks:{color:'#94a3b8'},grid:{color:'rgba(148,163,184,.08)'}}
  }
};

/* ---------- tabs ---------- */
document.querySelectorAll('.tabs button').forEach(b=>{
  b.addEventListener('click',()=>{
    document.querySelectorAll('.tabs button').forEach(x=>x.classList.remove('active'));
    document.querySelectorAll('.tab-pane').forEach(x=>x.classList.remove('active'));
    b.classList.add('active');
    document.getElementById('tab-'+b.dataset.tab).classList.add('active');
    Object.values(charts).forEach(c=>c.resize());
  });
});

/* ---------- overview ---------- */
function renderKpis(){
  const m = DATA.metrics.model, b = DATA.metrics.baselines['季节朴素（t-12）'];
  const items = [
    ['训练区间', DATA.meta.train_period, '36 个月 × 7 品类'],
    ['测试区间', DATA.meta.test_period, '12 个月，完全留出'],
    ['模型 SMAPE', m.smape, '品类-月度平均'],
    ['相对基线改善', pct(DATA.metrics.improvement_vs_seasonal_naive_pct), 'vs 季节朴素 '+b.smape],
    ['校准后区间覆盖率', pct(DATA.model.calibrated_interval_coverage), '目标 80%'],
    ['钻取节点', DATA.drilldown.nodes.length.toLocaleString('zh-CN'), '5 层钻取路径']
  ];
  document.getElementById('kpis').innerHTML = items.map(x=>
    `<div class="kpi"><div class="label">${x[0]}</div><div class="value accent">${x[1]}</div><div class="hint">${x[2]}</div></div>`
  ).join('');
  document.getElementById('kpiSmapeInline').textContent = m.smape;
  document.getElementById('kpiImproveInline').textContent = pct(DATA.metrics.improvement_vs_seasonal_naive_pct);
}
function nullPad(arr, start){ const out=Array(start).fill(null); return out.concat(arr); }
function renderOverviewCharts(){
  const c = DATA.charts;
  mkChart('chartTotal', {type:'line',data:{labels:c.months,datasets:[
    {label:'实际销量',data:c.total_actual,borderColor:'#38bdf8',backgroundColor:'rgba(56,189,248,.08)',tension:.25,pointRadius:0,borderWidth:2,fill:false},
    {label:'预测销量',data:c.total_forecast,borderColor:'#f87171',borderDash:[6,4],tension:.25,pointRadius:0,borderWidth:2,spanGaps:false,fill:false},
    {label:'区间下界',data:c.total_lower,borderColor:'rgba(248,113,113,.35)',pointRadius:0,borderWidth:1,fill:false,spanGaps:false},
    {label:'区间上界',data:c.total_upper,borderColor:'rgba(248,113,113,.35)',pointRadius:0,borderWidth:1,fill:'-1',backgroundColor:'rgba(248,113,113,.10)',spanGaps:false}
  ]},options:baseOptions});
  const colors=['#38bdf8','#a78bfa','#34d399','#fbbf24','#f87171','#22d3ee','#f472b6'];
  mkChart('chartCat',{type:'line',data:{labels:c.months,datasets:c.categories.map((x,i)=>({
    label:x.category,data:x.actual,borderColor:colors[i%colors.length],tension:.25,pointRadius:0,borderWidth:1.6,fill:false
  }))},options:baseOptions});
  const dough=(id,arr)=>mkChart(id,{type:'doughnut',data:{labels:arr.map(x=>x.name),datasets:[{data:arr.map(x=>x.units),backgroundColor:colors,borderColor:'#121a2e'}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{position:'right',labels:{color:'#94a3b8',boxWidth:12}}}}});
  dough('chartRegion',c.region_share);
  dough('chartStoreType',c.store_type_share);
  mkChart('chartDemand',{type:'bar',data:{labels:Object.keys(c.demand_level),datasets:[{label:'交易数',data:Object.values(c.demand_level),backgroundColor:'#a78bfa'}]},options:baseOptions});
}

/* ---------- lineage ---------- */
function renderLineage(){
  const steps=DATA.lineage.steps;
  document.getElementById('lineageFlow').innerHTML = steps.map((s,i)=>
    (i? '<div class="arrow">→</div>':'')+
    `<div class="step" data-id="${s.id}"><div class="sid">${s.id}</div><div class="sname">${s.name}</div><div class="stype">${s.type}</div></div>`
  ).join('');
  document.querySelectorAll('.step').forEach(el=>el.addEventListener('click',()=>showStep(el.dataset.id)));
  document.getElementById('lineageTable').innerHTML =
    '<thead><tr><th>步骤</th><th>名称</th><th>类型</th><th>输入行数</th><th>输出行数</th><th>规则</th><th>哈希</th><th>代码位置</th></tr></thead><tbody>'+
    steps.map(s=>`<tr><td>${s.id}</td><td>${s.name}</td><td>${s.type}</td><td>${s.rows_in===null?'-':fmt(s.rows_in)}</td><td>${fmt(s.rows_out)}</td><td>${s.rule}</td><td><code>${s.hash}</code></td><td>${s.code_ref}</td></tr>`).join('')+
    '</tbody>';
  let rules='<h3 style="margin-top:0">清洗规则</h3><ul>'+DATA.lineage.cleaning_rules.map(x=>`<li>${x.rule}：移除 ${x.rows_removed} 行</li>`).join('')+'</ul>';
  rules+='<h3>特征规则</h3><ul>'+DATA.lineage.feature_rules.map(x=>`<li>${x}</li>`).join('')+'</ul>';
  document.getElementById('lineageRules').innerHTML=rules;
  showStep('S1');
}
function showStep(id){
  const s=DATA.lineage.steps.find(x=>x.id===id); if(!s) return;
  document.getElementById('lineageDetail').innerHTML = [
    ['步骤编号',s.id],['名称',s.name],['类型',s.type],
    ['输入',s.input],['输出',s.output],
    ['输入行数',s.rows_in===null?'-':fmt(s.rows_in)],['输出行数',fmt(s.rows_out)],
    ['处理规则',s.rule],['哈希',s.hash],['代码位置',s.code_ref]
  ].map(x=>`<div class="k">${x[0]}</div><div>${x[1]}</div>`).join('');
}

/* ---------- drilldown ---------- */
const nodes=DATA.drilldown.nodes;
const byId={}; const byParent={};
nodes.forEach(n=>{byId[n.id]=n; const k=n.parent===null?'ROOT':n.parent; (byParent[k]=byParent[k]||[]).push(n);});
const expanded=new Set(); let selectedId='root';
function renderTree(){
  const q=(document.getElementById('treeSearch').value||'').trim().toLowerCase();
  const host=document.getElementById('tree');
  if(q){
    const hits=nodes.filter(n=>n.name.toLowerCase().includes(q)||JSON.stringify(n.dims).toLowerCase().includes(q)).slice(0,80);
    host.innerHTML='<div class="note" style="margin-bottom:8px">匹配 '+hits.length+' 个节点（最多显示 80）</div>'+
      hits.map(n=>`<div class="tree-row ${n.id===selectedId?'selected':''}" data-id="${n.id}"><span class="tree-caret">•</span><span class="tree-name">${n.name}</span><span class="tree-meta">${n.level}</span></div>`).join('');
    host.querySelectorAll('.tree-row').forEach(r=>r.addEventListener('click',()=>{selectedId=r.dataset.id;renderTree();showNode(selectedId);}));
    return;
  }
  function walk(parent,depth){
    const list=(byParent[parent]||[]).sort((a,b)=>b.units-a.units);
    let html='';
    list.forEach(n=>{
      const kids=(byParent[n.id]||[]).length;
      const open=expanded.has(n.id);
      html+=`<div class="tree-row ${n.id===selectedId?'selected':''}" data-id="${n.id}" style="padding-left:${6+depth*14}px">
        <span class="tree-caret" data-toggle="${n.id}">${kids?(open?'▾':'▸'):'·'}</span>
        <span class="tree-name">${n.name}</span>
        <span class="tree-meta">${fmt(n.units)}</span></div>`;
      if(open) html+=walk(n.id,depth+1);
    });
    return html;
  }
  host.innerHTML=walk('ROOT',0);
  host.querySelectorAll('[data-toggle]').forEach(c=>c.addEventListener('click',e=>{
    e.stopPropagation(); const id=c.dataset.toggle;
    if(expanded.has(id)) expanded.delete(id); else expanded.add(id);
    renderTree();
  }));
  host.querySelectorAll('.tree-row').forEach(r=>r.addEventListener('click',()=>{selectedId=r.dataset.id;renderTree();showNode(selectedId);}));
}
function showNode(id){
  const n=byId[id]; if(!n) return;
  document.getElementById('nodeTitle').textContent=n.name;
  const kpis=[['销量合计',fmt(n.units)],['销售额',fmt(n.sales)],['交易数',fmt(n.txn_count)],['2026 同比',n.yoy_2026_vs_2025===null?'-':pct(n.yoy_2026_vs_2025)]];
  document.getElementById('nodeKpis').innerHTML=kpis.map(x=>`<div class="kpi"><div class="label">${x[0]}</div><div class="value">${x[1]}</div></div>`).join('');
  document.getElementById('nodeDims').textContent='占总销量 '+pct(n.share)+' ｜ 维度：'+JSON.stringify(n.dims);
  const labels=DATA.charts.months;
  const pad=v=>Array(Math.max(0,labels.length-v.length)).fill(null).concat(v);
  mkChart('chartNode',{type:'line',data:{labels,datasets:[
    {label:'实际销量',data:n.actual_monthly,borderColor:'#38bdf8',pointRadius:0,tension:.25,borderWidth:2,fill:false},
    {label:'2026 预测',data:pad(n.forecast_monthly),borderColor:'#f87171',borderDash:[6,4],pointRadius:0,tension:.25,borderWidth:2,fill:false},
    {label:'区间下界',data:pad(n.lower_monthly),borderColor:'rgba(248,113,113,.3)',pointRadius:0,borderWidth:1,fill:false},
    {label:'区间上界',data:pad(n.upper_monthly),borderColor:'rgba(248,113,113,.3)',pointRadius:0,borderWidth:1,fill:'-1',backgroundColor:'rgba(248,113,113,.10)'}
  ]},options:baseOptions});
}

/* ---------- model ---------- */
function renderModel(){
  const mo=DATA.model;
  document.getElementById('modelInfo').innerHTML=[
    ['算法',mo.algorithm],['目标',mo.target],['预测跨度',mo.horizon_months+' 个月'],
    ['max_iter',mo.params.max_iter],['learning_rate',mo.params.learning_rate],
    ['max_leaf_nodes',mo.params.max_leaf_nodes],['min_samples_leaf',mo.params.min_samples_leaf],
    ['L2 正则',mo.params.l2_regularization],['随机种子',mo.params.random_state],['区间方法',mo.interval]
  ].map(x=>`<div class="k">${x[0]}</div><div>${x[1]}</div>`).join('');
  const mm=DATA.metrics.model;
  let rows='<thead><tr><th>模型</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>SMAPE</th></tr></thead><tbody>';
  rows+=`<tr><td><b>全局 GBM</b></td><td>${mm.mae}</td><td>${mm.rmse}</td><td>${mm.mape}%</td><td>${mm.smape}</td></tr>`;
  Object.entries(DATA.metrics.baselines).forEach(([k,v])=>{rows+=`<tr><td>${k}</td><td>${v.mae}</td><td>${v.rmse}</td><td>${v.mape}%</td><td>${v.smape}</td></tr>`;});
  rows+='</tbody>';
  document.getElementById('metricTable').innerHTML=rows;
  const names=['全局 GBM',...Object.keys(DATA.metrics.baselines)];
  const vals=[mm.smape,...Object.values(DATA.metrics.baselines).map(x=>x.smape)];
  mkChart('chartMetric',{type:'bar',data:{labels:names,datasets:[{label:'SMAPE',data:vals,backgroundColor:['#38bdf8','#64748b','#64748b','#64748b']}]},options:{...baseOptions,plugins:{legend:{display:false}}}});
  const cats=DATA.charts.categories;
  const sets=cats.map((c,i)=>({label:c.category,data:c.forecast.slice(-12),borderWidth:2,pointRadius:0,tension:.25}));
  mkChart('chartCatForecast',{type:'line',data:{labels:DATA.charts.months.slice(-12),datasets:sets},options:baseOptions});
  document.getElementById('intervalInfo').innerHTML=
    `<ul><li>原始 P10/P90 覆盖率：<b>${pct(DATA.model.raw_interval_coverage)}</b>，平均宽度 ${fmt(DATA.model.raw_interval_width)}</li>
     <li>Conformal 校准后覆盖率：<b class="good">${pct(DATA.model.calibrated_interval_coverage)}</b>，平均宽度 ${fmt(DATA.model.calibrated_interval_width)}，偏移量 c = ${DATA.model.conformal_offset}</li>
     <li>校准逻辑：用训练末期 6 个品类-月样本计算非一致性分数，取 80% 分位数扩展区间；留出集实测覆盖率接近 80% 目标。</li></ul>`;
}

/* ---------- explanation ---------- */
function renderExplain(){
  const imp=DATA.explanation.global_importance;
  mkChart('chartImportance',{type:'bar',data:{labels:imp.map(x=>x.feature),datasets:[{label:'MAE 增加',data:imp.map(x=>x.importance),backgroundColor:'#a78bfa'}]},options:{...baseOptions,indexAxis:'y',plugins:{legend:{display:false}}}});
  document.getElementById('logicCards').innerHTML=DATA.explanation.logic.map((x,i)=>
    `<div style="margin-bottom:10px"><span class="pill">逻辑 ${i+1}</span><span style="font-size:13px">${x}</span></div>`).join('');
  const cats=[...new Set(DATA.explanation.local_explanations.map(x=>x.category))];
  document.getElementById('explainCat').innerHTML='<option value="all">全部品类</option>'+cats.map(c=>`<option value="${c}">${c}</option>`).join('');
  function table(){
    const f=document.getElementById('explainCat').value;
    const list=DATA.explanation.local_explanations.filter(x=>f==='all'||x.category===f);
    document.getElementById('explainTable').innerHTML='<thead><tr><th>品类</th><th>月份</th><th>实际</th><th>预测</th><th>主要贡献因子（标准化值 × 代理系数）</th></tr></thead><tbody>'+
      list.map(x=>`<tr><td>${x.category}</td><td>${x.month}</td><td>${fmt(x.actual)}</td><td>${fmt(x.predicted)}</td><td>${x.top_factors.map(t=>`<span class="pill">${t.feature} ${t.value} → ${t.contribution}（${t.direction}）</span>`).join('')}</td></tr>`).join('')+'</tbody>';
  }
  document.getElementById('explainCat').addEventListener('change',table); table();
}

/* ---------- method ---------- */
function renderMethod(){
  const s=DATA.source;
  document.getElementById('sourceInfo').innerHTML=[
    ['数据集',s.name],['来源',`<a href="${s.url}" target="_blank">${s.url}</a>`],['许可',s.license],
    ['原始记录',fmt(s.raw_rows)+' 行 / '+s.raw_columns+' 列'],['实际覆盖',s.raw_date_range[0]+' ~ '+s.raw_date_range[1]],
    ['SHA-256',`<code>${s.raw_sha256}</code>`],['性质','合成数据，不代表真实市场']
  ].map(x=>`<div class="k">${x[0]}</div><div>${x[1]}</div>`).join('');
  document.getElementById('featureRules').innerHTML=DATA.lineage.feature_rules.map(x=>`<li>${x}</li>`).join('');
  document.getElementById('limitations').innerHTML=DATA.limitations.map(x=>`<li>${x}</li>`).join('');
}

/* ---------- init ---------- */
renderKpis();
renderOverviewCharts();
renderLineage();
expanded.add('root'); renderTree(); showNode('root');
renderModel();
renderExplain();
renderMethod();
</script>
</body>
</html>
"""


def main() -> None:
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    data_js = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DATA__", data_js)
    OUT.write_text(html, encoding="utf-8")
    print(f"[OK] wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
