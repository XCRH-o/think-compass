"""Self-contained bilingual (EN/ZH) HTML and Markdown report generators.

100% configuration-driven with zero hardcoded model names and zero external CDN assets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union


def render_markdown_summary(payload: Dict[str, Any]) -> str:
    """Render a concise GitHub-flavored Markdown summary from an analysis payload."""
    meta = payload.get("meta", {})
    cot = payload.get("cot", {})
    models = cot.get("models", [])
    anc_info = cot.get("anchor_scoring", {})
    anchors = anc_info.get("anchors", [])
    scores = anc_info.get("scores", {})
    fusion = cot.get("matrices", {}).get("fusion_sim", {})
    bd = cot.get("matrices", {}).get("bd", {})
    behav = payload.get("behavior", {})

    lines = [
        "# ThinkCompass Analysis Summary",
        "",
        f"- **Models analyzed**: {len(meta)} (RAW CoT: {len(models)}, Excluded summaries: {len(cot.get('excluded_summaries', []))})",
        f"- **Reference anchors**: {', '.join(meta[a]['label'] for a in anchors if a in meta) or 'None'}",
        "",
    ]

    if models and scores:
        anc_cols = " | ".join(f"Aff({meta[a]['label']})" for a in anchors)
        sep_cols = " | ".join(["---:"] * len(anchors))
        lines.extend(
            [
                "## Anchor Affinities & OOD Verdicts",
                "",
                f"| Model | Verdict | {anc_cols} | Min Anchor BD | Orth BD | Nearest Peer |",
                f"| :--- | :--- | {sep_cols} | ---: | ---: | :--- |",
            ]
        )
        for m in models:
            sc = scores.get(m, {})
            affs = " | ".join(f"{sc.get('affinities', {}).get(a, 0.0):.1f}%" for a in anchors)
            peer = sc.get("nearest_peer", "")
            peer_lbl = meta.get(peer, {}).get("label", peer)
            lines.append(
                f"| {meta[m]['label']} | `{sc.get('verdict', 'n/a')}` | {affs} | "
                f"{sc.get('min_anchor_bd', 0.0):.3f} | {sc.get('orth_bd', 0.0):.3f} | "
                f"{peer_lbl} (BD {sc.get('nearest_peer_bd', 0.0):.2f}) |"
            )
        lines.append("")

    if len(models) >= 2 and fusion:
        lines.extend(["## Closest Model Pairs (Unified Fusion Similarity)", "", "| Model A | Model B | Fusion Sim | Function-Word BD |", "| :--- | :--- | ---: | ---: |"])
        pairs = []
        for i, m1 in enumerate(models):
            for m2 in models[i + 1 :]:
                pairs.append((fusion[m1][m2], bd[m1][m2], m1, m2))
        pairs.sort(reverse=True)
        for sim, bdv, m1, m2 in pairs[:10]:
            lines.append(f"| {meta[m1]['label']} | {meta[m2]['label']} | {sim:.1f}% | {bdv:.3f} |")
        lines.append("")

    if behav:
        lines.extend(["## Agent Behavioral Telemetry", "", "| Model | Trajs | Median Turns | Think Share | Tool Err % | 8-gram Rep % |", "| :--- | ---: | ---: | ---: | ---: | ---: |"])
        for m, bh in behav.items():
            err_s = f"{bh['tool_err_rate_pct']:.1f}%" if bh.get("tool_err_rate_pct") is not None else "—"
            lines.append(
                f"| {meta[m]['label']} | {bh['n_trajs']} | {bh['turns_median']} | "
                f"{bh['thinking_share_pct']}% | {err_s} | {bh['rep8_turn_pct']}% |"
            )
        lines.append("")

    return "\n".join(lines)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="ThinkCompass — Topic-free Chain-of-Thought stylometry, RAW-vs-summary auditing, open-set neural style fingerprinting, and agent behavioral diagnostics.">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' r='14.5' fill='%23ffffff' stroke='%2307171a' stroke-width='2'/%3E%3Cpath d='M23 7L18.5 18.5 9 25 13.5 13.5Z' fill='%2300a5a6'/%3E%3Cpath d='M9 25L13.5 13.5 18.5 18.5Z' fill='%2307171a'/%3E%3C/svg%3E">
<title>ThinkCompass — CoT Stylometry &amp; Agent Diagnostics</title>
<style>
:root{
  --bg:#ffffff;--card:#ffffff;--fog-25:#f7fcfb;--fog-50:#f1f3f4;--fog-100:#e1e9ea;--fog-200:#cdd7d9;--fog-300:#bdc5c7;
  --fog-500:#859498;--fog-700:#5d6a6d;--fog-800:#4b575a;--fog-900:#3b4547;--fog-950:#2c3335;
  --ink:#000000;--ink-deep:#07171a;--muted:#5c737b;--line:#e1e9ea;
  --teal-50:#ebf5f4;--teal-200:#74f0e0;--teal-500:#00a5a6;--teal-700:#04777e;--teal-950:#033841;
  --orange-500:#ea4702;--blue-500:#2e66fb;--good-bg:#f4ffef;--good-fg:#00692a;--warn-bg:#fffbeb;--warn-fg:#92400e;--bad-bg:#fff2f0;--bad-fg:#c81e1e;
}
*{box-sizing:border-box}
html{-webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale}
body{margin:0;font:14.5px/1.6 "Inter",-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--fog-950);font-variant-numeric:tabular-nums}
header{background:rgba(255,255,255,.96);backdrop-filter:blur(8px);box-shadow:inset 0 -2px 0 0 var(--fog-50);position:sticky;top:0;z-index:20}
nav{max-width:1280px;margin:auto;padding:0 24px;min-height:68px;display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.brand{font:700 17px/1 "Inter",-apple-system,sans-serif;letter-spacing:-.025em;color:var(--ink);display:inline-flex;align-items:center;gap:9px;white-space:nowrap}
.brand-tag{font:600 10px/1 "Inter",sans-serif;letter-spacing:.08em;text-transform:uppercase;color:var(--teal-700);background:var(--teal-50);padding:4px 8px;border-radius:999px;border:1px solid #cce8e6}
.tabs{display:inline-flex;align-items:center;gap:4px;background:var(--fog-50);padding:4px;border-radius:999px;flex-wrap:wrap}
.tabs button{border:none;background:transparent;border-radius:999px;padding:6px 14px;font:inherit;font-size:13px;font-weight:600;cursor:pointer;color:var(--fog-900);transition:background .14s,color .14s}
.tabs button:hover{color:var(--teal-700)}
.tabs button.on{background:var(--ink);color:#ffffff}
.btn{border:1px solid var(--fog-200);background:#ffffff;border-radius:6px;padding:6px 12px;font:inherit;font-size:12.5px;font-weight:600;cursor:pointer;color:var(--fog-900);transition:border-color .14s,color .14s}
.btn:hover{border-color:var(--teal-700);color:var(--ink)}
main{max-width:1280px;margin:28px auto 72px;padding:0 24px;display:flex;flex-direction:column;gap:20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:24px 26px}
.kicker{display:inline-flex;align-items:center;gap:7px;font:600 11px/1.3 "Inter",sans-serif;letter-spacing:.06em;text-transform:uppercase;color:var(--fog-800);margin-bottom:6px}
.kicker::before{content:'';width:8px;height:8px;border-radius:50%;background:var(--teal-500);flex:none}
h1,h2,h3{margin:0;line-height:1.3;color:var(--ink);font-weight:600;letter-spacing:-.02em}
h2{font-size:19px}
h3{font-size:15px}
.sub{color:var(--muted);font-size:13px;margin-top:4px}
.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.grid3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.grid4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.kpi{background:var(--fog-25);border:1px solid var(--line);border-radius:8px;padding:14px 16px}
.kpi.white{background:#ffffff}
.kpi small{display:block;color:var(--muted);font-size:11.5px}
.kpi strong{display:block;font-size:22px;font-weight:700;letter-spacing:-.025em;color:var(--ink);margin-top:3px}
.pill{display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;white-space:nowrap}
.pill.hi{background:var(--good-bg);color:var(--good-fg)}
.pill.mid{background:var(--teal-50);color:var(--teal-700)}
.pill.avg{background:var(--warn-bg);color:var(--warn-fg)}
.pill.lo{background:var(--bad-bg);color:var(--bad-fg)}
.bar-wrap{display:flex;align-items:center;gap:8px;margin-top:6px}
.bar{flex:1;height:5px;background:var(--fog-50);border-radius:999px;overflow:hidden}
.bar i{display:block;height:100%;border-radius:999px}
.bar-pct{font-size:10.5px;font-weight:600;color:var(--fog-700);white-space:nowrap}
select{border:1px solid var(--fog-200);border-radius:6px;padding:6px 10px;font:inherit;font-size:13px;background:#ffffff;color:var(--ink)}
select:hover{border-color:var(--teal-700)}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{padding:9px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{background:var(--fog-25);color:var(--fog-800);font-weight:600;font-size:12px;border-bottom:1px solid var(--fog-200);white-space:normal;line-height:1.35}
tbody tr:hover{background:#fafdfd}
.scroll{overflow-x:auto}
.tri-svg{width:100%;max-width:820px;height:auto;display:block;margin:12px auto}
.dna-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 24px;margin-top:12px}
.dna-item{display:flex;flex-direction:column;gap:4px;font-size:12.5px}
.dna-top{display:flex;justify-content:space-between;gap:8px;color:var(--fog-950)}
.fig-foot{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-top:16px;padding-top:12px;border-top:1px solid var(--line);font-size:11.5px;color:var(--fog-500)}
.fig-foot b{color:var(--fog-800)}
pre{background:var(--fog-25);border:1px solid var(--line);border-radius:8px;padding:14px;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.65 ui-monospace,SFMono-Regular,Menlo,monospace;max-height:240px;overflow:auto;color:var(--ink-deep)}
@media(max-width:860px){.grid2,.grid3,.grid4,.dna-grid{grid-template-columns:1fr}nav{padding:10px 16px}main{padding:0 16px}.card{padding:18px}}
</style>
</head>
<body>
<header><nav>
  <span class="brand"><svg width="24" height="24" viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="14.2" fill="#ffffff" stroke="#07171a" stroke-width="1.8"/><path d="M23 7L18.5 18.5 9 25 13.5 13.5Z" fill="#00a5a6"/><path d="M9 25L13.5 13.5 18.5 18.5Z" fill="#07171a"/></svg>ThinkCompass<span class="brand-tag">Report</span></span>
  <div class="tabs" id="navTabs"></div>
  <button class="btn" id="langBtn" type="button">中文 / EN</button>
</nav></header>
<main id="app"></main>
<script>
'use strict';
const DATA = __PAYLOAD__;
let lang = 'en', tab = 'overview';
let pairA = (DATA.cot.models || [])[0] || '';
let pairB = (DATA.cot.models || [])[1] || '';
let matKey = 'fusion_sim';
let activeModel = (DATA.cot.models || Object.keys(DATA.meta || {}))[0] || '';

const I18N = {
  en: {
    tabs: {overview:'Anchor Compass', pair:'Pairwise Compare', matrix:'Similarity Matrix', profile:'Model Profile'},
    kpis: ['Models Analyzed', 'RAW CoT Models', 'Excluded Summaries', 'Reference Anchors'],
    kickerOv: '01 / TRI-ANCHOR STYLE ATLAS',
    kickerPair: '02 / PAIRWISE COMPARISON',
    kickerMat: '03 / SIMILARITY MATRIX',
    kickerProf: '04 / MODEL DOSSIER',
    triTitle: 'Decoupled Anchor Compass (Independent 0–100% Affinities & OOD Center)',
    triSub: 'Each anchor is scored independently (not forced to sum to 100%). Out-of-distribution models fall inside the central dashed OOD ring.',
    oodZone: 'Low-Affinity / OOD Zone',
    affTable: 'Independent Anchor Affinities & QR Orthogonal OOD Diagnostics',
    colModel: 'Model', colVerdict: 'Verdict', colAff: lbl=>`Aff (${lbl})`, colMinBd: 'Min BD', colOrthBd: 'Orth BD', colPeer: 'Nearest Peer',
    pairTitle: 'Direct Pairwise Model Comparison',
    pairSub: 'Compare any two models across lexical, syntactic, neural, discourse, and character-LM dimensions.',
    need2: 'Need at least 2 RAW CoT models for pairwise comparison.',
    matTitle: 'All-Pairs CoT Similarity Matrix',
    matSub: 'Teal intensity indicates stronger similarity (or lower divergence for BD / Δbpc).',
    profTitle: 'Single-Model Stylometric & Behavioral Profile',
    trajsUnit: 'trajectories',
    dnaTitle: 'Side-by-Side Core Style DNA',
    rankOf: (r,t)=>`Rank #${r} / ${t} pairs`,
    tags: {hi:'Very Close', mid:'Similar', avg:'Moderate', lo:'Distinct'},
    verdicts: {anchor:'Anchor', ood:'Independent (OOD)', tight:'Tight Match', hybrid:'Hybrid', biased:'Mild Bias'},
    swap: 'Swap',
    highBetter: 'Higher = Closer', lowBetter: 'Lower = Closer',
    mCards: {
      fusion: 'Unified Fusion Sim', bd: 'Function-Word BD', nox: 'Syntactic Skeleton (NoX)',
      neural: 'Neural Style (Topic-Free)', disc: 'Discourse Markers (25-d)', lm: 'Char 5-gram LM Δbpc'
    },
    traits: ['Articles / 1k', 'Bare "need" %', 'Telegraphic starts %', '"Let me" / 10k', '"Hmm" / 10k', '"Wait" / 10k', 'Em-dash / 10k', 'Markdown bullets %'],
    matOpts: {
      fusion_sim:'Unified Fusion Similarity (%)',
      bd_sim:'Function-Word BD Similarity (%)',
      bd:'Function-Word Absolute BD (Lower = Closer)',
      nox_bc:'Syntactic Skeleton NoX Overlap (%)',
      disc_cos:'25-dim Discourse Cosine',
      style_emb_cos:'Topic-Free SVD Style Embedding Cosine',
      neural_mlp_cos:'Open-Set Neural MLP-64 Cosine',
      neural_bge_cos:'Pretrained BGE-small Semantic Cosine',
      lm_delta_bpc:'Asymmetric 5-gram Char LM Δbpc (Lower = Closer)',
    },
    profCot: 'CoT Style Fingerprint',
    profFw: 'Distinctive Terms (Fightin\' Words)',
    profBeh: 'Behavioral Telemetry',
    profExc: 'Representative CoT Excerpt',
    profStat: {art:'Articles / 1k', letme:'Let me / 10k', bare:'Bare need %', hmm:'Hmm / 10k', slen:'Mean sent len', wait:'Wait / 10k', bul:'Bullets %', dash:'Em-dash / 10k', turns:'Median Turns', share:'Thinking Share', rep8:'8-gram Repetition', wUnit:'w'},
    footLeft: 'Decoupled Anchor Compass',
    footRight: 'Offline self-contained report · Zero external CDN dependencies',
  },
  zh: {
    tabs: {overview:'锚点图谱', pair:'两两模型对比', matrix:'相似度矩阵', profile:'单模型档案'},
    kpis: ['分析模型总数', '原生 RAW CoT 模型', '拦截摘要模型', '参照锚点数'],
    kickerOv: '01 / TRI-ANCHOR STYLE ATLAS',
    kickerPair: '02 / PAIRWISE COMPARISON',
    kickerMat: '03 / SIMILARITY MATRIX',
    kickerProf: '04 / MODEL DOSSIER',
    triTitle: '解耦多锚点风格图谱（独立 0–100% 相似度 & 独立派 OOD 检验）',
    triSub: '各锚点独立打分（不强行归一为 100%）；三项均低或正交残差过高的独立派自动落入中央虚线独立区。',
    oodZone: '低贴合 / 独立区',
    affTable: '各模型独立锚点相似度与 QR 正交 OOD 诊断表',
    colModel: '模型', colVerdict: '归属判定', colAff: lbl=>`对 ${lbl}`, colMinBd: '最近锚点 BD', colOrthBd: '正交残差 BD', colPeer: '全库第一近邻',
    pairTitle: '两两模型直接对比',
    pairSub: '直接选择任意两个模型，从虚词、句法骨架、神经风格、口癖与字符模型多维直比。',
    need2: '至少需要 2 个含原生 RAW CoT 的模型才能进行两两对比。',
    matTitle: '全库模型两两相似度矩阵',
    matSub: '青色越深代表风格越接近（BD 与 Δbpc 指标为数值越低越接近）。',
    profTitle: '单模型语言指纹与行为档案',
    trajsUnit: '条轨迹',
    dnaTitle: '核心语言特征上下直比',
    rankOf: (r,t)=>`全库第 ${r} / ${t} 对`,
    tags: {hi:'极像', mid:'较像', avg:'中等', lo:'差异大'},
    verdicts: {anchor:'参照锚点', ood:'独立派 (OOD)', tight:'单极强贴合', hybrid:'双极混合', biased:'单极偏向'},
    swap: '互换',
    highBetter: '越高越像', lowBetter: '越低越像',
    mCards: {
      fusion: '综合风格相似度', bd: '虚词用词习惯 (BD)', nox: '句式骨架 (NoX)',
      neural: '神经去话题风格', disc: '思考口癖相似 (25维)', lm: '5-gram 字符交叉熵'
    },
    traits: ['冠词密度 (/千词)', 'need 省 to (%)', '电报式起手 (%)', 'Let me (/万词)', 'Hmm (/万词)', 'Wait (/万词)', '破折号 (/万字符)', 'Markdown 列表 (%)'],
    matOpts: {
      fusion_sim:'综合风格相似度 (%)',
      bd_sim:'150 维功能词 BD 相似度 (%)',
      bd:'150 维功能词绝对 BD（越低越像）',
      nox_bc:'去实词句法骨架 NoX 重叠度 (%)',
      disc_cos:'25 维话语标记余弦',
      style_emb_cos:'去话题 SVD 风格嵌入余弦',
      neural_mlp_cos:'开放集神经 MLP-64 风格余弦',
      neural_bge_cos:'预训练 BGE-small 语义余弦',
      lm_delta_bpc:'非对称 5-gram 字符 LM Δbpc（越低越像）',
    },
    profCot: 'CoT 语言风格指纹',
    profFw: '招牌特征词（Fightin\' Words）',
    profBeh: 'Agent 执行行为体检',
    profExc: '典型 CoT 原文抽检',
    profStat: {art:'冠词 / 千词', letme:'Let me / 万词', bare:'need 省 to %', hmm:'Hmm / 万词', slen:'平均句长', wait:'Wait / 万词', bul:'列表行占比', dash:'破折号 / 万字', turns:'中位轮数', share:'思考字数占比', rep8:'8-gram 复读率', wUnit:' 词'},
    footLeft: '解耦多锚点风格图谱',
    footRight: '本地单文件离线报告 · 零外部 CDN 依赖',
  }
};
const T = () => I18N[lang];
const meta = m => DATA.meta[m] || {label:m, color:'#00a5a6', benchmark:'', family:m};
const fmt = (v,d=1) => (v===null||v===undefined||Number.isNaN(v)) ? '—' : Number(v).toFixed(d);
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');

function rankInfo(a, b, mat, lower=false){
  const ms = DATA.cot.models || [];
  const vals = [];
  for(let i=0;i<ms.length;i++) for(let j=i+1;j<ms.length;j++){
    const v = mat?.[ms[i]]?.[ms[j]];
    if(v!==undefined && v!==null && Number.isFinite(v)) vals.push(v);
  }
  const cur = mat?.[a]?.[b];
  if(cur===undefined || cur===null || !vals.length) return {rank:null,total:0,pct:50,cls:'avg',col:'#859498'};
  const better = vals.filter(v => lower ? (v < cur - 1e-9) : (v > cur + 1e-9)).length;
  const pct = Math.round((1 - better / Math.max(1, vals.length - 1)) * 100);
  if(pct>=85) return {rank:better+1,total:vals.length,pct,cls:'hi',col:'#00692a'};
  if(pct>=62) return {rank:better+1,total:vals.length,pct,cls:'mid',col:'#04777e'};
  if(pct>=35) return {rank:better+1,total:vals.length,pct,cls:'avg',col:'#d97706'};
  return {rank:better+1,total:vals.length,pct,cls:'lo',col:'#ea4702'};
}

function renderNav(){
  const t = T();
  document.getElementById('navTabs').innerHTML = Object.entries(t.tabs)
    .map(([k,lbl]) => `<button type="button" class="${tab===k?'on':''}" data-tab="${k}">${lbl}</button>`).join('');
  document.getElementById('navTabs').querySelectorAll('button').forEach(b => {
    b.onclick = () => { tab = b.dataset.tab; render(); };
  });
}

function renderOverview(){
  const t = T(), cot = DATA.cot, ms = cot.models || [], anc = cot.anchor_scoring || {};
  const anchors = anc.anchors || [], scores = anc.scores || {};
  let triHtml = '';
  if(anchors.length === 3){
    const [a0, a1, a2] = anchors;
    // V[0]=Top (a2: Structured/Gemini), V[1]=Bottom-Left (a1: Introspective/Opus), V[2]=Bottom-Right (a0: Telegraphic/GPT)
    const V = [[410,56], [200,419.7], [620,419.7]];
    const C0 = [410, 298.5];
    const m01 = [(V[0][0]+V[1][0])/2, (V[0][1]+V[1][1])/2];
    const m02 = [(V[0][0]+V[2][0])/2, (V[0][1]+V[2][1])/2];
    const m12 = [(V[1][0]+V[2][0])/2, V[1][1]];
    let grids = '';
    for(const u of [0.25, 0.5, 0.75]){
      const l1 = [V[1][0]+u*(V[0][0]-V[1][0]), V[1][1]+u*(V[0][1]-V[1][1])];
      const r1 = [V[2][0]+u*(V[0][0]-V[2][0]), V[2][1]+u*(V[0][1]-V[2][1])];
      const b1 = [V[1][0]+u*(V[2][0]-V[1][0]), V[1][1]];
      const b2 = [V[2][0]-u*(V[2][0]-V[1][0]), V[2][1]];
      grids += `<line x1="${l1[0].toFixed(1)}" y1="${l1[1].toFixed(1)}" x2="${r1[0].toFixed(1)}" y2="${r1[1].toFixed(1)}" stroke="#e1e9ea" stroke-width="1"/>`;
      grids += `<line x1="${l1[0].toFixed(1)}" y1="${l1[1].toFixed(1)}" x2="${b1[0].toFixed(1)}" y2="${b1[1].toFixed(1)}" stroke="#e1e9ea" stroke-width="1"/>`;
      grids += `<line x1="${r1[0].toFixed(1)}" y1="${r1[1].toFixed(1)}" x2="${b2[0].toFixed(1)}" y2="${b2[1].toFixed(1)}" stroke="#e1e9ea" stroke-width="1"/>`;
    }
    let nodes = '';
    ms.forEach(m => {
      const sc = scores[m]; if(!sc) return;
      const pTop = sc.simplex_pulls[a2]||0, pBL = sc.simplex_pulls[a1]||0, pBR = sc.simplex_pulls[a0]||0;
      const pc = Math.max(0, 1 - pTop - pBL - pBR);
      const x = pTop*V[0][0] + pBL*V[1][0] + pBR*V[2][0] + pc*C0[0];
      const y = pTop*V[0][1] + pBL*V[1][1] + pBR*V[2][1] + pc*C0[1];
      const ood = sc.verdict === 'ood';
      const isAnc = sc.verdict === 'anchor';
      const mk = ood
        ? `<polygon points="${x.toFixed(1)},${(y-8).toFixed(1)} ${(x+8).toFixed(1)},${y.toFixed(1)} ${x.toFixed(1)},${(y+8).toFixed(1)} ${(x-8).toFixed(1)},${y.toFixed(1)}" fill="#ffffff" stroke="#ea4702" stroke-width="2.2"/>`
        : `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isAnc?7.5:6}" fill="${meta(m).color}" stroke="#ffffff" stroke-width="2"/>`;
      const lbl = isAnc ? '' : `<text x="${x.toFixed(1)}" y="${(y-12).toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="600" fill="${ood?'#c81e1e':'#07171a'}">${esc(meta(m).label)}</text>`;
      nodes += `<g><title>${esc(meta(m).label)}</title>${mk}${lbl}</g>`;
    });
    triHtml = `<svg class="tri-svg" viewBox="0 0 820 468">
      <polygon points="${V[0]} ${m01} ${C0} ${m02}" fill="#f4f7ff"/>
      <polygon points="${V[1]} ${m01} ${C0} ${m12}" fill="#fff8f5"/>
      <polygon points="${V[2]} ${m02} ${C0} ${m12}" fill="#f4fbfa"/>
      ${grids}
      <line x1="${C0[0]}" y1="${C0[1]}" x2="${m12[0]}" y2="${m12[1]}" stroke="#cdd7d9" stroke-dasharray="4 4"/>
      <line x1="${C0[0]}" y1="${C0[1]}" x2="${m01[0]}" y2="${m01[1]}" stroke="#cdd7d9" stroke-dasharray="4 4"/>
      <line x1="${C0[0]}" y1="${C0[1]}" x2="${m02[0]}" y2="${m02[1]}" stroke="#cdd7d9" stroke-dasharray="4 4"/>
      <circle cx="${C0[0]}" cy="${C0[1]}" r="58" fill="rgba(234,71,2,.045)" stroke="#f5b89e" stroke-dasharray="4 3"/>
      <text x="${C0[0]}" y="${(C0[1]+42).toFixed(1)}" text-anchor="middle" font-size="10" fill="#c81e1e" font-weight="600" opacity="0.82">${t.oodZone}</text>
      <polygon points="${V[0]} ${V[1]} ${V[2]}" fill="none" stroke="#859498" stroke-width="1.4"/>
      <text x="${V[0][0]}" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="${meta(a2).color}">${esc(meta(a2).label)}</text>
      <text x="${V[1][0]-14}" y="442" text-anchor="end" font-size="13.5" font-weight="700" fill="${meta(a1).color}">${esc(meta(a1).label)}</text>
      <text x="${V[2][0]+14}" y="442" text-anchor="start" font-size="13.5" font-weight="700" fill="${meta(a0).color}">${esc(meta(a0).label)}</text>
      ${nodes}
    </svg>`;
  }

  const rows = ms.map(m => {
    const sc = scores[m] || {};
    const vCls = sc.verdict==='ood'?'lo':(sc.verdict==='tight'||sc.verdict==='anchor'?'hi':'mid');
    const affCells = anchors.map(a => `<td><b>${fmt(sc.affinities?.[a],1)}%</b></td>`).join('');
    return `<tr>
      <td><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${meta(m).color};margin-right:7px"></span><b>${esc(meta(m).label)}</b> <small style="color:#5c737b">${esc(meta(m).benchmark)}</small></td>
      <td><span class="pill ${vCls}">${t.verdicts[sc.verdict]||sc.verdict||'—'}</span></td>
      ${affCells}
      <td>${fmt(sc.min_anchor_bd,3)}</td>
      <td>${fmt(sc.orth_bd,3)}</td>
      <td>${sc.nearest_peer?esc(meta(sc.nearest_peer).label):'—'} (${fmt(sc.nearest_peer_bd,2)})</td>
    </tr>`;
  }).join('');

  return `<div class="grid4">
      <div class="kpi"><small>${t.kpis[0]}</small><strong>${Object.keys(DATA.meta).length}</strong></div>
      <div class="kpi"><small>${t.kpis[1]}</small><strong>${ms.length}</strong></div>
      <div class="kpi"><small>${t.kpis[2]}</small><strong>${(cot.excluded_summaries||[]).length}</strong></div>
      <div class="kpi"><small>${t.kpis[3]}</small><strong>${anchors.length}</strong></div>
    </div>
    ${triHtml ? `<section class="card"><span class="kicker">${t.kickerOv}</span><h2>${t.triTitle}</h2><div class="sub">${t.triSub}</div>${triHtml}<div class="fig-foot"><span><b>ThinkCompass</b> · ${t.footLeft}</span><span>${t.footRight}</span></div></section>` : ''}
    <section class="card">
      <h2>${t.affTable}</h2>
      <div class="scroll" style="margin-top:12px"><table>
        <thead><tr><th>${t.colModel}</th><th>${t.colVerdict}</th>${anchors.map(a=>`<th>${t.colAff(esc(meta(a).label))}</th>`).join('')}<th>${t.colMinBd}</th><th>${t.colOrthBd}</th><th>${t.colPeer}</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
    </section>`;
}

function renderPair(){
  const t = T(), ms = DATA.cot.models || [], M = DATA.cot.matrices || {};
  if(ms.length < 2) return `<section class="card"><div class="sub">${t.need2}</div></section>`;
  if(!ms.includes(pairA)) pairA = ms[0];
  if(!ms.includes(pairB) || pairB === pairA) pairB = ms.find(x => x !== pairA);
  const opts = ms.map(m => `<option value="${m}">${esc(meta(m).label)} (${esc(meta(m).benchmark)})</option>`).join('');
  const a = pairA, b = pairB;

  const rFus = rankInfo(a, b, M.fusion_sim, false);
  const rBd = rankInfo(a, b, M.bd, true);
  const rNox = rankInfo(a, b, M.nox_bc, false);
  const mlpMat = M.neural_mlp_cos || M.style_emb_cos;
  const rMlp = rankInfo(a, b, mlpMat, false);
  const rDisc = rankInfo(a, b, M.disc_cos, false);
  const lmMin = Math.min(M.lm_delta_bpc?.[b]?.[a] ?? 0, M.lm_delta_bpc?.[a]?.[b] ?? 0);

  const card = (title, val, dir, ri) => `<div class="kpi white">
    <div class="row"><small style="color:#2c3335;font-weight:600">${title}</small><span class="pill ${ri.cls}">${t.tags[ri.cls]}</span></div>
    <div class="row" style="margin-top:4px"><strong style="font-size:19px">${val}</strong><small>${dir}${ri.rank?` · ${t.rankOf(ri.rank,ri.total)}`:''}</small></div>
    <div class="bar-wrap"><div class="bar"><i style="width:${Math.max(6,ri.pct)}%;background:${ri.col}"></i></div><span class="bar-pct">P${ri.pct}</span></div>
  </div>`;

  const pa = DATA.cot.profiles[a]||{}, pb = DATA.cot.profiles[b]||{};
  const sa = pa.scalars||{}, sb = pb.scalars||{}, da = pa.discourse||{}, db = pb.discourse||{};
  const traits = [
    [t.traits[0], sa.article_per_1k||0, sb.article_per_1k||0, 120, ''],
    [t.traits[1], (sa.need_bare_ratio||0)*100, (sb.need_bare_ratio||0)*100, 100, '%'],
    [t.traits[2], sa.tele_start_pct||0, sb.tele_start_pct||0, 80, '%'],
    [t.traits[3], da.let_me||0, db.let_me||0, 180, ''],
    [t.traits[4], da.hmm||0, db.hmm||0, 140, ''],
    [t.traits[5], da.wait||0, db.wait||0, 140, ''],
    [t.traits[6], sa.em_dash_10k||0, sb.em_dash_10k||0, 30, ''],
    [t.traits[7], sa.bullet_pct||0, sb.bullet_pct||0, 50, '%'],
  ];
  const dna = traits.map(([lbl, va, vb, mx, u]) => {
    const cap = Math.max(mx, va, vb, 1);
    return `<div class="dna-item">
      <div class="dna-top"><b>${lbl}</b><span><b style="color:${meta(a).color}">${fmt(va,1)}${u}</b> <span style="color:#bdc5c7">vs</span> <b style="color:${meta(b).color}">${fmt(vb,1)}${u}</b></span></div>
      <div class="bar"><i style="width:${Math.min(100,Math.max(2,va/cap*100)).toFixed(1)}%;background:${meta(a).color}"></i></div>
      <div class="bar"><i style="width:${Math.min(100,Math.max(2,vb/cap*100)).toFixed(1)}%;background:${meta(b).color}"></i></div>
    </div>`;
  }).join('');

  return `<section class="card">
    <div class="row"><div><span class="kicker">${t.kickerPair}</span><h2>${t.pairTitle}</h2><div class="sub">${t.pairSub}</div></div>
      <div class="row"><select id="selA">${opts}</select><button class="btn" id="swapBtn">${t.swap}</button><select id="selB">${opts}</select></div>
    </div>
    <div class="grid3" style="margin-top:16px">
      ${card(t.mCards.fusion, `${fmt(M.fusion_sim?.[a]?.[b],1)}%`, t.highBetter, rFus)}
      ${card(t.mCards.bd, `${fmt(M.bd_sim?.[a]?.[b],1)}% (BD ${fmt(M.bd?.[a]?.[b],2)})`, t.highBetter, rBd)}
      ${card(t.mCards.nox, `${fmt(M.nox_bc?.[a]?.[b],1)}%`, t.highBetter, rNox)}
      ${card(t.mCards.neural, `${Math.round(((mlpMat?.[a]?.[b]||0)+1)*50)}%`, t.highBetter, rMlp)}
      ${card(t.mCards.disc, `${Math.round(((M.disc_cos?.[a]?.[b]||0)+1)*50)}%`, t.highBetter, rDisc)}
      ${card(t.mCards.lm, `${fmt(lmMin,2)} bpc`, t.lowBetter, {rank:null,total:0,pct:Math.max(10,Math.round(100-lmMin*45)),cls:lmMin<0.45?'hi':(lmMin<0.85?'mid':'lo'),col:'#04777e'})}
    </div>
    <h3 style="margin-top:22px">${t.dnaTitle}</h3>
    <div class="dna-grid">${dna}</div>
  </section>`;
}

function renderMatrix(){
  const t = T(), M = DATA.cot.matrices || {}, ms = DATA.cot.models || [];
  const matOpts = {
    fusion_sim: t.matOpts.fusion_sim,
    bd_sim: t.matOpts.bd_sim,
    bd: t.matOpts.bd,
    nox_bc: t.matOpts.nox_bc,
    disc_cos: t.matOpts.disc_cos,
    style_emb_cos: t.matOpts.style_emb_cos,
    ...(M.neural_mlp_cos?{neural_mlp_cos: t.matOpts.neural_mlp_cos}:{}),
    ...(M.neural_bge_cos?{neural_bge_cos: t.matOpts.neural_bge_cos}:{}),
    lm_delta_bpc: t.matOpts.lm_delta_bpc,
  };
  if(!M[matKey]) matKey = 'fusion_sim';
  const cur = M[matKey] || {};
  const lower = matKey === 'bd' || matKey === 'lm_delta_bpc';
  const vals = ms.flatMap(a => ms.map(b => cur[a]?.[b])).filter(Number.isFinite);
  const mn = Math.min(...vals), mx = Math.max(...vals);
  const cellBg = v => {
    const r = mx > mn ? (v - mn) / (mx - mn) : 0.5;
    const s = lower ? (1 - r) : r;
    return `rgba(0,165,166,${(0.05 + s * 0.36).toFixed(2)})`;
  };
  const body = ms.map(a => `<tr><th>${esc(meta(a).label)}</th>${ms.map(b => {
    const v = cur[a]?.[b];
    return `<td style="background:${cellBg(v)};font-weight:${a===b?700:500}">${fmt(v, matKey.includes('sim')||matKey==='nox_bc'?1:2)}</td>`;
  }).join('')}</tr>`).join('');
  return `<section class="card">
    <div class="row"><div><span class="kicker">${t.kickerMat}</span><h2>${t.matTitle}</h2><div class="sub">${t.matSub}</div></div>
      <select id="matSel">${Object.entries(matOpts).map(([k,l])=>`<option value="${k}" ${k===matKey?'selected':''}>${l}</option>`).join('')}</select>
    </div>
    <div class="scroll" style="margin-top:14px"><table>
      <thead><tr><th>${t.colModel}</th>${ms.map(m=>`<th>${esc(meta(m).label)}</th>`).join('')}</tr></thead>
      <tbody>${body}</tbody>
    </table></div>
  </section>`;
}

function renderProfile(){
  const t = T(), ms = Object.keys(DATA.meta || {});
  if(!ms.includes(activeModel)) activeModel = ms[0];
  const m = activeModel, prof = DATA.cot.profiles?.[m], bh = DATA.behavior?.[m], fw = DATA.cot.fightin_words?.[m] || [];
  const opts = ms.map(x => `<option value="${x}" ${x===m?'selected':''}>${esc(meta(x).label)}</option>`).join('');
  const sc = prof?.scalars || {}, dc = prof?.discourse || {}, ps = t.profStat;
  return `<section class="card">
    <div class="row"><div><span class="kicker">${t.kickerProf}</span><h2>${t.profTitle}</h2><div class="sub">${esc(meta(m).label)} · ${esc(meta(m).benchmark)} · ${meta(m).n_trajectories} ${t.trajsUnit}</div></div>
      <select id="profSel">${opts}</select>
    </div>
    ${prof ? `<div class="grid2" style="margin-top:16px">
      <div class="kpi white">
        <h3>${t.profCot}</h3>
        <table style="margin-top:8px">
          <tr><td>${ps.art}</td><td><b>${fmt(sc.article_per_1k,1)}</b></td><td>${ps.letme}</td><td><b>${fmt(dc.let_me,1)}</b></td></tr>
          <tr><td>${ps.bare}</td><td><b>${fmt((sc.need_bare_ratio||0)*100,1)}%</b></td><td>${ps.hmm}</td><td><b>${fmt(dc.hmm,1)}</b></td></tr>
          <tr><td>${ps.slen}</td><td><b>${fmt(sc.mean_sent_len,1)}${ps.wUnit}</b></td><td>${ps.wait}</td><td><b>${fmt(dc.wait,1)}</b></td></tr>
          <tr><td>${ps.bul}</td><td><b>${fmt(sc.bullet_pct,1)}%</b></td><td>${ps.dash}</td><td><b>${fmt(sc.em_dash_10k,1)}</b></td></tr>
        </table>
      </div>
      <div class="kpi white">
        <h3>${t.profFw}</h3>
        <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:10px">
          ${fw.slice(0,12).map(x=>`<span class="pill mid">${esc(x.term)} (z=${x.z})</span>`).join('') || '<span class="sub">—</span>'}
        </div>
      </div>
    </div>` : ''}
    ${bh ? `<div class="kpi white" style="margin-top:16px">
      <h3>${t.profBeh}</h3>
      <div class="grid3" style="margin-top:10px">
        <div><small>${ps.turns}</small><strong>${bh.turns_median}</strong></div>
        <div><small>${ps.share}</small><strong>${bh.thinking_share_pct}%</strong></div>
        <div><small>${ps.rep8}</small><strong>${bh.rep8_turn_pct}%</strong></div>
      </div>
    </div>` : ''}
    ${prof?.excerpts?.length ? `<h3 style="margin-top:18px">${t.profExc}</h3><pre>${esc(prof.excerpts[0])}</pre>` : ''}
  </section>`;
}

function render(){
  renderNav();
  const app = document.getElementById('app');
  if(tab === 'pair') app.innerHTML = renderPair();
  else if(tab === 'matrix') app.innerHTML = renderMatrix();
  else if(tab === 'profile') app.innerHTML = renderProfile();
  else app.innerHTML = renderOverview();

  const selA = document.getElementById('selA'), selB = document.getElementById('selB'), sw = document.getElementById('swapBtn');
  if(selA){ selA.value = pairA; selA.onchange = () => { const v = selA.value; pairB = (v===pairB?pairA:pairB); pairA = v; render(); }; }
  if(selB){ selB.value = pairB; selB.onchange = () => { const v = selB.value; pairA = (v===pairA?pairB:pairA); pairB = v; render(); }; }
  if(sw){ sw.onclick = () => { [pairA, pairB] = [pairB, pairA]; render(); }; }
  const msel = document.getElementById('matSel');
  if(msel){ msel.onchange = () => { matKey = msel.value; render(); }; }
  const psel = document.getElementById('profSel');
  if(psel){ psel.onchange = () => { activeModel = psel.value; render(); }; }
}
document.getElementById('langBtn').onclick = () => { lang = (lang === 'en' ? 'zh' : 'en'); render(); };
render();
</script>
</body>
</html>
"""


def render_html_report(payload: Dict[str, Any], out_path: Union[str, Path]) -> Path:
    """Write a self-contained offline interactive HTML report."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__PAYLOAD__", raw_json.replace("<", r"\u003c"))
    p.write_text(html, encoding="utf-8")
    return p
