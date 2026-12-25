#!/usr/bin/env python3
"""Live dashboard for a Catan AlphaZero run.

  python3 tools/az_dashboard.py runs/alphazero            # http://127.0.0.1:8780
  python3 tools/az_dashboard.py runs/alphazero --port 8781 --host 0.0.0.0
  python3 tools/az_dashboard.py runs/alphazero --text       # one-shot terminal summary
  python3 tools/az_dashboard.py runs/second --compare runs/alphazero --reference first

--compare overlays an earlier run's win rate against the heuristic bots by
training hours; --reference names the eval opponent (an eval-opponents label,
such as first=az:runs/alphazero/checkpoints/latest.pt) that is a frozen network of that
earlier run, shown as its own head-to-head chart.

Reads metrics.jsonl, eval.jsonl, external_eval.jsonl (outside bots,
tools/external_eval.py), game_stats.json and status.json; no
dependencies beyond the standard library.
"""

from __future__ import annotations

import argparse
import http.server
import json
import math
from pathlib import Path


def read_jsonl(path: Path, limit: int = 4000) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    if len(rows) > limit:
        stride = math.ceil(len(rows) / limit)
        rows = rows[::stride] + [rows[-1]]
    return rows


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


# Interval figures that only mean something when games finished / the learner ran.
GATE_KEYS = ["freshOpeningAccuracy", "freshOpeningPipAccuracy", "freshValueAccEarly", "freshValueAccMid",
             "freshValueAccLate", "freshLeaderAccEarly", "freshLeaderAccMid", "freshLeaderAccLate"]
SELFPLAY_KEYS = ["gamesPerHour", "samplesPerSecond", "evaluationsPerSecond", "turnsPerGame", "freshValueAccuracy",
                 "policyImprovementKl", "priorEntropy", "freshVpMse", "truncatedShare"] + GATE_KEYS
LEARNER_KEYS = ["stepsPerSecond", "policyLoss", "valueLoss", "valueAccuracy"]


def clean(records: list[dict], key: str = "step") -> list[dict]:
    """Drops records a resume superseded: after a crash the run restarts from an
    older checkpoint, so the step goes back and the records past it are void."""
    out: list[dict] = []
    for record in records:
        while out and out[-1].get(key, 0) >= record.get(key, 0):
            out.pop()
        out.append(record)
    return out


def compare_evals(run: Path | None) -> dict | None:
    """The earlier run's heuristic win rates with their training time."""
    if run is None:
        return None
    rows = []
    for e in clean(read_jsonl(run / "eval.jsonl", limit=10 ** 9)):
        r = (e.get("results") or {}).get("heuristic")
        if r and e.get("elapsed") is not None:
            rows.append({"step": e["step"], "elapsed": e["elapsed"], "winRate": r["winRate"], "games": r.get("games")})
    status = read_json(run / "status.json")
    return {"run": str(run), "evals": rows, "network": status.get("network")}


def snapshot(run: Path, compare: Path | None = None, reference: str = "") -> dict:
    keys = ["step", "elapsed", "games", "gamesPerHour", "samplesPerSecond", "evaluationsPerSecond",
            "stepsPerSecond", "turnsPerGame", "policyLoss", "valueLoss", "valueAccuracy", "freshValueAccuracy",
            "policyImprovementKl", "priorEntropy", "freshVpMse", "truncatedShare", "replay", "lr",
            "recordedPerGame", "valueSamplesPerStep", "policyKl", "shadowValueLoss", "shadowValueAccuracy",
            "shadowPolicyKl"] + GATE_KEYS
    metrics = []
    for m in clean(read_jsonl(run / "metrics.jsonl", limit=10 ** 9)):
        row = {k: m.get(k) for k in keys}
        if not m.get("samplesPerSecond"):  # first interval after a start: no finished games yet
            row.update({k: None for k in SELFPLAY_KEYS})
        if not m.get("stepsPerSecond"):
            row.update({k: None for k in LEARNER_KEYS})
        metrics.append(row)
    if len(metrics) > 4000:
        stride = math.ceil(len(metrics) / 4000)
        metrics = metrics[::stride] + [metrics[-1]]
    status = read_json(run / "status.json")
    default_sims = (status.get("config") or {}).get("eval-sims", 0)
    evals = clean(read_jsonl(run / "eval.jsonl", limit=10 ** 9))
    for e in evals:
        e.setdefault("evalSims", default_sims)
    external = sorted(read_jsonl(run / "external_eval.jsonl", limit=10 ** 9), key=lambda e: e.get("step", 0))
    return {"run": str(run), "metrics": metrics, "evals": evals, "external": external,
            "games": read_json(run / "game_stats.json"), "status": status,
            "compare": compare_evals(compare), "reference": reference}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Catan AlphaZero</title>
<style>
:root{--bg:#f7f6f2;--card:#fff;--ink:#1d1d1b;--mute:#6b6a65;--grid:#e6e4dd;--c0:#2f6fb3;--c1:#d9822b;--c2:#3a9a5b;--c3:#b2453c;--c4:#7a5bb5}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--card:#21211e;--ink:#ecebe6;--mute:#9b9a94;--grid:#34332f;--c0:#6aa5e8;--c1:#f0a65a;--c2:#68c58a;--c3:#e57a70;--c4:#a98ae0}}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}
h1{font-size:20px;margin:4px 0 2px} .sub{color:var(--mute);margin-bottom:12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin-bottom:12px}
.tile{background:var(--card);border-radius:10px;padding:10px 12px} .tile b{display:block;font-size:20px;font-variant-numeric:tabular-nums}
.tile span{color:var(--mute);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px}
.card{background:var(--card);border-radius:10px;padding:12px} .card h2{font-size:14px;margin:0 0 6px}
.legend{display:flex;gap:12px;flex-wrap:wrap;color:var(--mute);font-size:12px;margin-top:4px}
.legend i{display:inline-block;width:10px;height:3px;margin-right:4px;vertical-align:middle}
svg{width:100%;height:190px;display:block} text{fill:var(--mute);font-size:10px}
.note{color:var(--mute);font-size:11px;margin-top:4px}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums} td,th{padding:3px 6px;text-align:right;border-bottom:1px solid var(--grid)} td:first-child,th:first-child{text-align:left}
</style></head><body><main>
<h1>Catan AlphaZero</h1><div class="sub" id="sub"></div>
<div class="tiles" id="tiles"></div>
<div class="grid">
<div class="card"><h2>Win rate as one seat vs three copies (25% = even)</h2><svg id="win"></svg><div class="legend" id="winlegend"></div><div class="note">Filled dots: the network with search; hollow: the raw network (its single most likely move). Hover a dot for details.</div></div>
<div class="card" id="refcard" hidden><h2 id="reftitle">Against the old network</h2><svg id="ref"></svg><div class="legend" id="reflegend"></div><div class="note" id="refnote"></div></div>
<div class="card" id="gaincard" hidden><h2>Search gain: the network with the self-play search vs three copies without it</h2><svg id="gain"></svg><div class="legend" id="gainlegend"></div><div class="note">Above the dashed 25% line the search still plays better than the network alone, so self-play still has something to teach. At 25% the run has stopped learning. Bars: 95% interval.</div></div>
<div class="card" id="opencard" hidden><h2>After setup: who names the winner</h2><svg id="open"></svg><div class="legend" id="openlegend"></div><div class="note">New self-play games, at the first decision after setup (25% = guessing). The network's favourite should beat the seat with the most production pips; the old training stayed below it.</div></div>
<div class="card" id="thirdcard" hidden><h2>Value accuracy by third of the game</h2><svg id="third"></svg><div class="legend" id="thirdlegend"></div><div class="note">New self-play games: how often the network's favourite goes on to win, by third of the game (turns).</div></div>
<div class="card" id="shadowcard" hidden><h2>Shadow network: a larger network learning from the same batches</h2><svg id="shadow"></svg><div class="legend" id="shadowlegend"></div><div class="note">Value loss on training batches (each game's result is trained on once, so this is loss on unseen games; lower is better).</div></div>
<div class="card" id="shadowwincard" hidden><h2>Shadow network vs three copies of the main network</h2><svg id="shadowwin"></svg><div class="legend" id="shadowwinlegend"></div><div class="note">Raw networks. Above the dashed 25% line the larger network plays better and should take over self-play.</div></div>
<div class="card" id="hourscard" hidden><h2>Win rate vs the heuristic bots, by training hours</h2><svg id="hours"></svg><div class="legend" id="hourslegend"></div><div class="note">Raw networks, one seat vs three heuristic bots (25% = even). Dots: this run's evaluations; lines: average of the last 5 evaluations.</div></div>
<div class="card"><h2>Outside bots (raw network, no search)</h2><svg id="ext"></svg><div class="legend" id="extlegend"></div><div class="note">Catanatron AlphaBeta: one seat vs three, in Catanatron's engine (25% = even). psro-hard: 1v1 vs catanatron-agents' best agent, in its engine (50% = even). Trades between players are off in both. Bars: 95% interval. The no-trade network scored 59% and 45.5% here.</div></div>
<div class="card"><h2>Value accuracy: picks the eventual winner</h2><svg id="vacc"></svg><div class="legend" id="vacclegend"></div></div>
<div class="card"><h2>Policy loss</h2><svg id="loss"></svg><div class="legend" id="losslegend"></div></div>
<div class="card"><h2>Search improvement over the network (KL, nats)</h2><svg id="kl"></svg><div class="legend" id="kllegend"></div></div>
<div class="card"><h2>Turns per self-play game</h2><svg id="turns"></svg><div class="legend" id="turnslegend"></div></div>
<div class="card"><h2>Self-play positions per second</h2><svg id="tput"></svg><div class="legend" id="tputlegend"></div></div>
<div class="card"><h2>Learner steps per second</h2><svg id="steps"></svg><div class="legend" id="stepslegend"></div></div>
<div class="card"><h2>Self-play games (last 2,000), per player</h2><div id="games"></div></div>
</div></main>
<script>
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt=(v,d=0)=>v==null||isNaN(v)?"–":Math.abs(v)>=1e6?(v/1e6).toFixed(2)+"M":Math.abs(v)>=1e4?(v/1e3).toFixed(1)+"k":(+v).toFixed(d);
function dur(s){s=Math.floor(s||0);return `${Math.floor(s/3600)}h ${String(Math.floor(s/60)%60).padStart(2,"0")}m`}
function chart(id,series,opt={}){
  const svg=document.getElementById(id),W=svg.clientWidth||400,H=190,L=38,R=22,T=8,B=20;
  const pts=series.flatMap(s=>s.data.filter(p=>p[1]!=null&&isFinite(p[1])));
  if(!pts.length){svg.innerHTML=`<text x="${W/2}" y="${H/2}" text-anchor="middle">waiting for data</text>`;return}
  let x0=Math.min(...pts.map(p=>p[0])),x1=Math.max(...pts.map(p=>p[0]));if(x1===x0)x1=x0+1;
  let y0=opt.y0??Math.min(...pts.map(p=>p[1])),y1=opt.y1??Math.max(...pts.map(p=>p[1]));if(y1===y0){y1=y0+1}
  const X=x=>L+(x-x0)/(x1-x0)*(W-L-R),Y=y=>T+(1-(y-y0)/(y1-y0))*(H-T-B);
  let g="";for(let i=0;i<=4;i++){const v=y0+(y1-y0)*i/4;g+=`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="${css('--grid')}"/><text x="${L-4}" y="${Y(v)+3}" text-anchor="end">${opt.pct?Math.round(v*100)+"%":fmt(v,v<10?2:0)}</text>`}
  for(let i=0;i<=4;i++){const v=x0+(x1-x0)*i/4;g+=`<text x="${X(v)}" y="${H-5}" text-anchor="middle">${fmt(v)}</text>`}
  for(const ref of [].concat(opt.ref??[]))g+=`<line x1="${L}" x2="${W-R}" y1="${Y(ref)}" y2="${Y(ref)}" stroke="${css('--mute')}" stroke-dasharray="4 4"/>`;
  for(const s of series){const d=s.data.filter(p=>p[1]!=null&&isFinite(p[1]));if(!d.length)continue;
    g+=`<polyline fill="none" stroke="${s.color}" stroke-width="1.8" points="${d.map(p=>X(p[0])+","+Y(p[1])).join(" ")}"/>`;
    if(s.dots)for(const p of d){const hollow=p[2]&&p[2].hollow;
      if(p[2]&&p[2].low!=null)g+=`<line x1="${X(p[0])}" x2="${X(p[0])}" y1="${Y(p[2].low)}" y2="${Y(p[2].high)}" stroke="${s.color}" stroke-opacity="0.35" stroke-width="3"/>`;
      g+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="3" fill="${hollow?css('--card'):s.color}" stroke="${s.color}" stroke-width="1.5"><title>${s.name} @ step ${fmt(p[0])}: ${opt.pct?(p[1]*100).toFixed(1)+"%":p[1]}${p[2]&&p[2].label?" — "+p[2].label:""}</title></circle>`}}
  svg.innerHTML=g;
  document.getElementById(id+"legend").innerHTML=series.map(s=>`<span><i style="background:${s.color}"></i>${s.name}</span>`).join("");
}
const LABELS={settlements:"settlements still standing",cities:"cities",roads:"roads built",roadLength:"longest road",
  knights:"knights played",devBought:"dev cards bought",vpCards:"VP cards",bankTrades:"bank/harbor trades",
  offersMade:"offers made",playerTrades:"trades with players",resourcesGained:"resources produced"};
function avg(rows,key,n){const v=rows.slice(-n).map(r=>r[key]).filter(x=>x!=null);return v.length?v.reduce((a,b)=>a+b,0)/v.length:null}
async function refresh(){
  const d=await (await fetch("data")).json();const m=d.metrics,last=m[m.length-1]||{},ev=d.evals;
  const st=d.status||{};const running=st.running;const age=st.updated?(Date.now()-Date.parse(st.updated))/1000:null;
  document.getElementById("sub").textContent=`${d.run} · ${running&&age<120?"running":"stopped"} · ${st.network?`w${st.network.width} l${st.network.layers}`:""} · updated ${age==null?"–":Math.round(age)+"s ago"}`;
  const lastEval=ev[ev.length-1];const r=lastEval?lastEval.results:{};
  const tiles=[["step",fmt(last.step)],["training time",dur(last.elapsed)],["self-play games",fmt(last.games)],
    ["games / hour (last 5 min)",fmt(avg(m,"gamesPerHour",10))],["positions / s (last 5 min)",fmt(avg(m,"samplesPerSecond",10))],
    ["turns / game (last 5 min)",fmt(avg(m,"turnsPerGame",10))]];
  const ex=d.external||[];const lastEx=ex[ex.length-1];
  const EXT={catanatron_ab:"Catanatron AlphaBeta (4p)",psro_hard:"psro-hard (1v1)"};
  if(lastEx)for(const k of Object.keys(lastEx.results))tiles.push([`vs ${EXT[k]||k} @ ${fmt(lastEx.step)}`,(lastEx.results[k].winRate*100).toFixed(1)+"%"]);
  const tag=lastEval?` @ ${fmt(lastEval.step)}${lastEval.evalSims?`, ${lastEval.evalSims} sims`:", raw"}`:"";
  for(const k of Object.keys(r))tiles.push([`vs ${k===d.reference?k+" (old network, 25% = even)":k}${tag}`,(r[k].winRate*100).toFixed(1)+"%"]);
  document.getElementById("tiles").innerHTML=tiles.map(t=>`<div class="tile"><b>${t[1]}</b><span>${t[0]}</span></div>`).join("");
  const colors=[css('--c0'),css('--c1'),css('--c2'),css('--c3'),css('--c4')];
  const opps=[...new Set(ev.flatMap(e=>Object.keys(e.results)))].filter(o=>o!=="searchgain"&&o!=="shadow");
  gateCharts(d,colors);shadowCharts(d,colors);
  chart("win",opps.map((o,i)=>({name:o,color:colors[i%5],dots:true,data:ev.filter(e=>e.results[o]).map(e=>[e.step,e.results[o].winRate,
    {hollow:!e.evalSims,label:`${e.results[o].games} games, ${e.evalSims?e.evalSims+" sims":"raw network"}, VP ${(+e.results[o].candidateVp).toFixed(1)} vs ${(+e.results[o].opponentVp).toFixed(1)}`}])})),{pct:true,y0:0,y1:1,ref:0.25});
  chart("ext",Object.keys(EXT).map((k,i)=>({name:`${EXT[k]} (${k==="psro_hard"?"50":"25"}% = even)`,color:colors[(i+2)%5],dots:true,
    data:ex.filter(e=>e.results[k]).map(e=>{const r=e.results[k];return [e.step,r.winRate,{low:r.low,high:r.high,
      label:`${r.games} games, ${(r.low*100).toFixed(0)}–${(r.high*100).toFixed(0)}%, VP ${(+r.candidateVp).toFixed(1)} vs ${(+r.opponentVp).toFixed(1)}`}]})})),{pct:true,y0:0,y1:1,ref:[0.25,0.5]});
  compareCharts(d,colors);
  chart("vacc",[{name:"new self-play games",color:colors[0],data:m.map(x=>[x.step,x.freshValueAccuracy])},{name:"training batches",color:colors[1],data:m.map(x=>[x.step,x.valueAccuracy])}],{pct:true});
  chart("loss",[{name:"policy loss",color:colors[0],data:m.map(x=>[x.step,x.policyLoss])}]);
  chart("kl",[{name:"KL(search target ‖ network prior)",color:colors[2],data:m.map(x=>[x.step,x.policyImprovementKl])}],{y0:0});
  chart("turns",[{name:"turns",color:colors[1],data:m.map(x=>[x.step,x.turnsPerGame])}],{y0:0});
  chart("tput",[{name:"positions / s",color:colors[0],data:m.map(x=>[x.step,x.samplesPerSecond])}],{y0:0});
  chart("steps",[{name:"steps / s",color:colors[3],data:m.map(x=>[x.step,x.stepsPerSecond])}],{y0:0});
  const g=d.games||{};if(g.games){const w=g.winnerProfile||{},a=g.playerProfile||{};
    const rows=Object.keys(LABELS).filter(k=>k in w).map(k=>`<tr><td>${LABELS[k]}</td><td>${(+w[k]).toFixed(2)}</td><td>${(+a[k]).toFixed(2)}</td></tr>`).join("");
    document.getElementById("games").innerHTML=`<table><tr><th></th><th>winner</th><th>all players</th></tr>${rows}
    <tr><td>final VP</td><td>${(+g.winnerVp).toFixed(2)}</td><td>${(+g.loserVp).toFixed(2)} (losers)</td></tr></table>
    <p style="color:var(--mute);font-size:12px">${g.games} games, ${(+g.turnsPerGame).toFixed(0)} turns each. Upgraded settlements count as cities. Win rate by seat order ${g.seatWinRate.map(x=>(x*100).toFixed(0)+"%").join(" / ")} (first to last) · longest road holder wins ${(g.longestRoadHolderWinRate*100).toFixed(0)}% · largest army holder wins ${(g.largestArmyHolderWinRate*100).toFixed(0)}% · unfinished ${(g.truncatedShare*100).toFixed(1)}%</p>`}
}
function movingAvg(points,k=5){return points.map((p,i)=>{const w=points.slice(Math.max(0,i-k+1),i+1);return [p[0],w.reduce((a,q)=>a+q[1],0)/w.length]})}
function binom(p,n){const se=Math.sqrt(Math.max(p*(1-p),1e-9)/Math.max(n,1));return {low:Math.max(0,p-1.96*se),high:Math.min(1,p+1.96*se)}}
function smooth(m,key,k=10){return movingAvg(m.filter(x=>x[key]!=null).map(x=>[x.step,x[key]]),k)}
function gateCharts(d,colors){
  const ev=d.evals,m=d.metrics;
  const rows=ev.filter(e=>e.results.searchgain);
  if(rows.length){document.getElementById("gaincard").hidden=false;
    const data=rows.map(e=>{const r=e.results.searchgain;return [e.step,r.winRate,{...binom(r.winRate,r.games),label:`${r.games} games`}]});
    chart("gain",[{name:"search vs three raw copies",color:colors[2],dots:true,data},{name:"average of last 5",color:colors[0],data:movingAvg(data)}],
      {pct:true,y0:0,y1:Math.max(0.5,...data.map(p=>p[2].high)),ref:0.25})}
  if(m.some(x=>x.freshOpeningAccuracy!=null)){document.getElementById("opencard").hidden=false;
    chart("open",[{name:"the network's favourite",color:colors[0],data:smooth(m,"freshOpeningAccuracy")},
                  {name:"the seat with the most pips",color:colors[1],data:smooth(m,"freshOpeningPipAccuracy")}],{pct:true,ref:0.25});
    document.getElementById("thirdcard").hidden=false;
    chart("third",[["Early","first third",0],["Mid","middle third",2],["Late","last third",3]].flatMap(([k,n,c])=>[
      {name:n,color:colors[c],data:smooth(m,"freshValueAcc"+k)}]),{pct:true})}
}
function shadowCharts(d,colors){
  const ev=d.evals,m=d.metrics;
  if(m.some(x=>x.shadowValueLoss!=null)){document.getElementById("shadowcard").hidden=false;
    chart("shadow",[{name:"main network",color:colors[0],data:smooth(m,"valueLoss",20)},
                    {name:"shadow network",color:colors[3],data:smooth(m.filter(x=>x.shadowValueLoss),"shadowValueLoss",20)}])}
  const rows=ev.filter(e=>e.results.shadow);
  if(rows.length){document.getElementById("shadowwincard").hidden=false;
    const data=rows.map(e=>{const r=e.results.shadow;return [e.step,r.winRate,{...binom(r.winRate,r.games),label:`${r.games} games`}]});
    chart("shadowwin",[{name:"shadow as one seat vs three main networks",color:colors[3],dots:true,data}],{pct:true,y0:0,y1:Math.max(0.5,...data.map(p=>p[2].high)),ref:0.25})}
}
function compareCharts(d,colors){
  const ev=d.evals,ref=d.reference,cmp=d.compare;
  if(ref){const rows=ev.filter(e=>e.results[ref]);document.getElementById("refcard").hidden=false;
    document.getElementById("reftitle").textContent=`Head to head: this network vs three copies of the old one ("${ref}")`;
    const data=rows.map(e=>{const r=e.results[ref];return [e.step,r.winRate,{...binom(r.winRate,r.games),hollow:!e.evalSims,
      label:`${r.games} games, VP ${(+r.candidateVp).toFixed(1)} vs ${(+r.opponentVp).toFixed(1)}`}]});
    const top=Math.max(0.5,...data.map(p=>p[2].high));
    chart("ref",[{name:"win rate as one seat vs three old networks",color:colors[3],dots:true,data},
                 {name:"average of last 5",color:colors[0],data:movingAvg(data)}],{pct:true,y0:0,y1:top,ref:0.25});
    const last=rows[rows.length-1];
    document.getElementById("refnote").textContent=`Above the dashed 25% line = stronger than the old network. Raw networks on both sides; bars: 95% interval.`+
      (last?` Latest (step ${fmt(last.step)}): ${(last.results[ref].winRate*100).toFixed(1)}% over ${last.results[ref].games} games.`:" Waiting for the first evaluation.")}
  if(cmp){document.getElementById("hourscard").hidden=false;
    const mine=ev.filter(e=>e.results.heuristic&&e.elapsed!=null).map(e=>[e.elapsed/3600,e.results.heuristic.winRate]);
    const old=cmp.evals.map(e=>[e.elapsed/3600,e.winRate]);
    const net=st=>st&&st.network?` (w${st.network.width} l${st.network.layers})`:"";
    chart("hours",[{name:`this run${net(d.status)}`,color:colors[3],dots:true,data:mine},
                   {name:`this run, average`,color:colors[3],data:movingAvg(mine)},
                   {name:`${cmp.run}${net(cmp)}, average`,color:colors[0],data:movingAvg(old)}],{pct:true,y0:0,y1:0.7,ref:0.25})}
}
refresh();setInterval(refresh,15000);
</script></body></html>"""


def text_summary(data: dict, evals: int = 8) -> str:
    rows = [m for m in data["metrics"] if m.get("samplesPerSecond")]
    m = rows[-1] if rows else {}
    recent = rows[-10:]

    def mean(key: str) -> float:
        values = [r[key] for r in recent if r.get(key) is not None]
        return sum(values) / len(values) if values else float("nan")

    def pct(key: str) -> str:
        return f"{100 * mean(key):.1f}%"

    lines = [f"{data['run']}: step {m.get('step')}  {(m.get('elapsed') or 0) / 3600:.2f} h  games {m.get('games')}  "
             f"({mean('gamesPerHour') / 1000:.0f}k/h, {mean('stepsPerSecond'):.1f} steps/s, {mean('turnsPerGame'):.0f} turns)",
             f"  last {len(recent)} intervals: value picks winner {pct('freshValueAccuracy')} new games / {pct('valueAccuracy')} "
             f"training batches, value loss {mean('valueLoss'):.3f}, policy loss {mean('policyLoss'):.3f}, "
             f"search KL {mean('policyImprovementKl'):.3f}"]
    if any(r.get("freshOpeningAccuracy") is not None for r in recent):
        lines.append(f"  after setup: network's favourite wins {pct('freshOpeningAccuracy')}, most-pips seat {pct('freshOpeningPipAccuracy')}"
                     f"  |  by third: {pct('freshValueAccEarly')} / {pct('freshValueAccMid')} / {pct('freshValueAccLate')}"
                     f"  (VP leader {pct('freshLeaderAccEarly')} / {pct('freshLeaderAccMid')} / {pct('freshLeaderAccLate')})")
    if any(r.get("shadowValueLoss") for r in recent):
        lines.append(f"  shadow: value loss {mean('shadowValueLoss'):.3f} (main {mean('valueLoss'):.3f}), picks winner "
                     f"{pct('shadowValueAccuracy')} (main {pct('valueAccuracy')}), policy KL {mean('shadowPolicyKl'):.3f} "
                     f"(main {mean('policyKl'):.3f})")
    for e in data["evals"][-evals:]:
        parts = [f"{k} {100 * v['winRate']:.1f}%" for k, v in e["results"].items()]
        lines.append(f"  eval @ {int(e['step'])}: " + "  ".join(parts))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--text", action="store_true")
    parser.add_argument("--compare", type=Path, help="earlier run to overlay by training hours")
    parser.add_argument("--reference", default="", help="eval opponent label that is the earlier run's network")
    args = parser.parse_args()
    if args.text:
        print(text_summary(snapshot(args.run, args.compare, args.reference)))
        return

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/data"):
                body = json.dumps(snapshot(args.run, args.compare, args.reference)).encode()
                kind = "application/json"
            else:
                body = PAGE.encode()
                kind = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: object) -> None:
            pass

    print(f"dashboard for {args.run} on http://{args.host}:{args.port}")
    http.server.ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
