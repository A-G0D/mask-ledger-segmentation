#!/usr/bin/env python3
"""Mask Ledger: binary segmentation evaluation on localhost. MIT license. Stdlib only.
Python 3.11. Usage: python3 app.py 8765  (binds 127.0.0.1 only; no disk writes, no outbound network)."""
import json
import math
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

MAXD, MAXN, MAXBODY, MAXSEED = 32, 48, 1_000_000, 2**31 - 1


def isint(v):
    return type(v) is int


# ---------- synthetic data (seeded, deterministic) ----------
def _blur(f, w, h, rad):
    out = [0.0] * (w * h)
    for y in range(h):
        for x in range(w):
            s = c = 0
            for yy in range(max(0, y - rad), min(h, y + rad + 1)):
                for xx in range(max(0, x - rad), min(w, x + rad + 1)):
                    s += f[yy * w + xx]
                    c += 1
            out[y * w + x] = s / c
    return out


def synth_prob(src, w, h, seed, clean=False):
    """Confidence map (ints 0..255) derived from a source mask with seeded blur, noise, distractor blob."""
    r = random.Random(seed)
    noise = r.uniform(0.04, 0.35)
    rad = r.choice((1, 1, 2))
    lift = r.uniform(0.55, 0.95)
    has_blob = r.random() < 0.5
    bx, by, br = r.uniform(0, w), r.uniform(0, h), r.uniform(2, 4)
    if clean:
        noise, has_blob = 0.02, False
    b = _blur([1.0 if c == "1" else 0.0 for c in src], w, h, rad)
    out = []
    for i, v in enumerate(b):
        x, y = i % w, i // w
        p = 0.1 + lift * v + r.gauss(0, noise)
        if has_blob:
            d = math.hypot(x - bx, y - by)
            if d < br:
                p += 0.55 * (1 - d / br)
        out.append(max(0, min(255, int(p * 255))))
    return out


def _shape(r, w, h, g):
    kind = r.choice(("ell", "rect"))
    cx, cy = r.uniform(4, w - 4), r.uniform(4, h - 4)
    a, b = r.uniform(2, 7), r.uniform(2, 7)
    for y in range(h):
        for x in range(w):
            if kind == "ell":
                hit = ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 <= 1
            else:
                hit = abs(x - cx) <= a and abs(y - cy) <= b
            if hit:
                g[y * w + x] = "1"


def demo_images(seed, n=12, w=24, h=24):
    r = random.Random(seed)
    imgs = []
    for i in range(n):
        g = ["0"] * (w * h)
        if i >= 2:
            for _ in range(1 if i % 3 else 2):
                _shape(r, w, h, g)
        gt = "".join(g)
        s = r.randrange(MAXSEED)
        imgs.append({"name": f"img-{i + 1:02d}", "gt": gt, "seed": s,
                     "prob": synth_prob(gt, w, h, s, clean=(i == 0))})
    return {"w": w, "h": h, "seed": seed, "images": imgs}


# ---------- metrics ----------
def scores(tp, fp, fn):
    """IoU, Dice, flag. Empty handling: GT and prediction both empty -> 1.0 (flagged)."""
    u = tp + fp + fn
    if u == 0:
        return 1.0, 1.0, "both_empty"
    flag = ""
    if tp + fn == 0:
        flag = "gt_empty_fp"
    elif tp + fp == 0:
        flag = "pred_empty"
    return tp / u, 2 * tp / (2 * tp + fp + fn), flag


def _mask(s, n, label):
    if not isinstance(s, str) or len(s) != n or not set(s) <= {"0", "1"}:
        raise ValueError(f"{label} must be a string of {n} characters 0/1")
    return s


def parse(d):
    if not isinstance(d, dict):
        raise ValueError("body must be an object")
    w, h, t = d.get("w"), d.get("h"), d.get("threshold")
    if not (isint(w) and isint(h) and 1 <= w <= MAXD and 1 <= h <= MAXD):
        raise ValueError(f"w and h must be integers 1..{MAXD}")
    if not (isint(t) and 0 <= t <= 255):
        raise ValueError("threshold must be an integer 0..255")
    imgs = d.get("images")
    if not isinstance(imgs, list) or not 1 <= len(imgs) <= MAXN:
        raise ValueError(f"images must be a list of 1..{MAXN}")
    n, out = w * h, []
    for k, im in enumerate(imgs):
        if not isinstance(im, dict):
            raise ValueError("each image must be an object")
        name = im.get("name", f"img-{k + 1}")
        if not isinstance(name, str) or not 1 <= len(name) <= 40 or not name.isprintable():
            raise ValueError("name must be 1..40 printable characters")
        gt = _mask(im.get("gt"), n, "gt")
        sk = im.get("sketch")
        if sk is not None:
            _mask(sk, n, "sketch")
        seed = im.get("seed", k)
        if not (isint(seed) and 0 <= seed <= MAXSEED):
            raise ValueError("seed must be an integer 0..2147483647")
        p = im.get("prob")
        if p is not None and (not isinstance(p, list) or len(p) != n
                              or not all(isint(v) and 0 <= v <= 255 for v in p)):
            raise ValueError(f"prob must be {n} integers 0..255")
        out.append((name, gt, sk, seed, p))
    return w, h, t, out


def evaluate(d):
    w, h, t, imgs = parse(d)
    t0 = time.perf_counter()
    rows, hist = [], []
    for name, gt, sk, seed, p in imgs:
        gen = p is None
        if gen:
            p = synth_prob(sk or gt, w, h, seed)
        ph, nh = [0] * 257, [0] * 257
        for g, v in zip(gt, p):
            (ph if g == "1" else nh)[v] += 1
        for v in range(255, -1, -1):  # suffix sums: count of pixels with prob >= v
            ph[v] += ph[v + 1]
            nh[v] += nh[v + 1]
        hist.append((ph, nh))
        tp, fp = ph[t], nh[t]
        fn, tn = ph[0] - tp, nh[0] - fp
        iou, dice, flag = scores(tp, fp, fn)
        row = {"name": name, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
               "iou": iou, "dice": dice, "flag": flag, "gt_px": ph[0]}
        if gen:
            row["prob"] = p
        rows.append(row)
    sw = {"iou": [], "dice": [], "macro_iou": []}
    for th in range(256):
        TP = FP = FN = 0
        mi = 0.0
        for ph, nh in hist:
            tp, fp = ph[th], nh[th]
            fn = ph[0] - tp
            TP, FP, FN = TP + tp, FP + fp, FN + fn
            mi += scores(tp, fp, fn)[0]
        i, dc, _ = scores(TP, FP, FN)
        sw["iou"].append(round(i, 5))
        sw["dice"].append(round(dc, 5))
        sw["macro_iou"].append(round(mi / len(hist), 5))
    TP, FP, FN = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    mi, md, mf = scores(TP, FP, FN)
    ne = [r for r in rows if r["gt_px"] > 0]
    micro = {"tp": TP, "fp": FP, "fn": FN, "iou": mi, "dice": md, "flag": mf}
    macro = {"iou": sum(r["iou"] for r in rows) / len(rows),
             "dice": sum(r["dice"] for r in rows) / len(rows),
             "iou_nonempty_gt": (sum(r["iou"] for r in ne) / len(ne)) if ne else None,
             "n_empty_gt": len(rows) - len(ne)}
    ms = (time.perf_counter() - t0) * 1000
    return {"threshold": t, "per_image": rows, "micro": micro, "macro": macro,
            "sweep": sw, "ms": round(ms, 3)}


# ---------- HTTP ----------
PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Mask Ledger</title>
<style>
:root{--paper:#f3efe6;--ink:#1c2333;--mut:#6a7183;--line:#d9d3c4;--tp:#1f9d8a;--fp:#e0603a;--fn:#6b5bd6;--card:#fbf9f4}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
h1,h2{font-family:"Iowan Old Style","Palatino Linotype",Georgia,serif;margin:0;letter-spacing:-.01em}
header{display:flex;gap:12px;align-items:center;padding:14px 18px;border-bottom:1px solid var(--line)}
h1{font-size:24px}h2{font-size:17px;margin-bottom:8px}.tag{color:var(--mut);font-size:12.5px}
main{display:grid;gap:14px;padding:14px;max-width:1120px;margin:auto;grid-template-columns:repeat(auto-fit,minmax(310px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}.wide{grid-column:1/-1}
canvas{display:block;max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px;background:#fff;image-rendering:pixelated}
#ed{touch-action:none;cursor:crosshair;width:288px}#ov{width:288px}#sw{width:100%;image-rendering:auto}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}
button,.btn{font:inherit;border:1px solid var(--ink);background:var(--card);color:var(--ink);border-radius:6px;padding:5px 10px;cursor:pointer}
button.on{background:var(--ink);color:#fff}button.go{background:var(--ink);color:#fff;font-weight:600}
input[type=text],input[type=number]{font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:6px;width:96px}
input[type=range]{flex:1;min-width:140px;accent-color:var(--ink)}.num,td.n{font-family:ui-monospace,Menlo,monospace}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:8px;margin:10px 0}
.m{border-left:3px solid var(--ink);padding:2px 8px}.m b{display:block;font:600 22px ui-monospace,Menlo,monospace}.m span{font-size:11.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.06em}
#resultSummary{font-family:Georgia,serif;font-size:15px;min-height:22px}
.lg i{display:inline-block;width:11px;height:11px;border-radius:2px;margin:0 4px 0 10px;vertical-align:-1px}
table{border-collapse:collapse;width:100%}th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left}
th button{border:0;background:none;padding:0;font-weight:700}tbody tr{cursor:pointer}tbody tr.sel{background:#e9e3d2}
.scroll{overflow-x:auto}.err{color:var(--fp)}
</style></head><body>
<header><svg width="38" height="38" viewBox="0 0 38 38" aria-hidden="true"><rect width="38" height="38" rx="8" fill="#1c2333"/><rect x="6" y="6" width="14" height="14" fill="#1f9d8a"/><rect x="20" y="6" width="12" height="14" fill="#e0603a"/><rect x="6" y="20" width="14" height="12" fill="#6b5bd6"/><rect x="20" y="20" width="12" height="12" fill="#f3efe6" opacity=".25"/></svg>
<div><h1>Mask Ledger</h1><div class="tag">Binary segmentation scoring with honest empty-mask rules. Everything runs on this machine.</div></div></header>
<main>
<section class="card"><h2>Draw a pair</h2>
<canvas id="ed" width="288" height="288" aria-label="Mask drawing canvas"></canvas>
<div class="row"><button id="lt" class="on">Truth</button><button id="ls">Prediction sketch</button><button id="tb" class="on">Brush</button><button id="te">Erase</button><button id="clr">Clear</button></div>
<div class="row"><input type="text" id="nm" maxlength="40" placeholder="name" aria-label="Pair name"><input type="number" id="ps" value="1" min="0" max="2147483647" aria-label="Confidence seed"><button id="add" class="go">Add pair</button></div>
<div class="tag">Truth = reference mask. The synthetic confidence map is generated (seeded) from your sketch if you draw one, else from the truth. A blank truth is a valid empty mask.</div></section>
<section class="card"><h2>Inspect</h2><canvas id="ov" width="288" height="288" aria-label="TP FP FN overlay"></canvas>
<div class="lg tag"><i style="background:var(--tp)"></i>TP<i style="background:var(--fp)"></i>FP<i style="background:var(--fn)"></i>FN <span id="selname"></span></div>
<div class="row"><label for="thr">Threshold</label><input type="range" id="thr" min="0" max="255" value="128"><b class="num" id="thv">128</b></div></section>
<section class="card wide"><h2>Results</h2><div id="resultSummary" role="status" aria-live="polite">Loading seeded demo…</div>
<div class="cards"><div class="m"><span>Micro IoU</span><b id="mi">–</b></div><div class="m"><span>Micro Dice</span><b id="md">–</b></div><div class="m"><span>Macro IoU</span><b id="ma">–</b></div><div class="m"><span>Macro IoU (non-empty GT)</span><b id="mn">–</b></div><div class="m"><span>Server time</span><b id="tm">–</b></div></div>
<canvas id="sw" width="640" height="200" aria-label="Threshold sweep chart"></canvas>
<div class="lg tag"><i style="background:#1c2333"></i>micro IoU<i style="background:var(--tp)"></i>micro Dice<i style="background:var(--fn)"></i>macro IoU</div></section>
<section class="card wide"><h2>Worst-case inspection</h2>
<div class="row"><label for="dseed">Demo seed</label><input type="number" id="dseed" value="7" min="0" max="2147483647"><button id="demoRun" class="go">Run seeded demo</button>
<button id="exj">Export JSON</button><button id="exc">Export CSV</button><label class="btn">Import JSON<input id="imp" type="file" accept=".json,application/json" hidden></label></div>
<div class="scroll"><table><thead><tr id="hd"></tr></thead><tbody id="tb2"></tbody></table></div></section>
</main>
<script>
"use strict";
const $=id=>document.getElementById(id);
const C={tp:"#1f9d8a",fp:"#e0603a",fn:"#6b5bd6"};
const S={w:24,h:24,images:[],res:null,sel:0,key:"iou",dir:1};
const D={gt:null,sk:null,layer:"gt",erase:false,down:false};
const cell=()=>Math.floor(288/Math.max(S.w,S.h));
const f3=x=>x==null?"–":x.toFixed(3);
const NOTE={both_empty:"both empty (defined 1.0)",gt_empty_fp:"empty truth, false alarm",pred_empty:"missed everything"};
function resetDraft(){D.gt=new Uint8Array(S.w*S.h);D.sk=new Uint8Array(S.w*S.h)}
async function api(p,body){
  const o=body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{};
  const r=await fetch(p,o);const j=await r.json().catch(()=>({}));
  if(!r.ok)throw new Error(j.error||"HTTP "+r.status);return j}
let busy=false,again=false;
async function run(next,tag){
  next=next||S;if(busy){again=true;return}busy=true;
  try{
    const j=await api("/api/evaluate",{w:next.w,h:next.h,threshold:+$("thr").value,
      images:next.images.map(i=>({name:i.name,gt:i.gt,sketch:i.sketch,seed:i.seed,prob:i.prob}))});
    next.images.forEach((im,k)=>{if(j.per_image[k].prob)im.prob=j.per_image[k].prob});
    const re=next.w!==S.w||next.h!==S.h||!D.gt;
    S.w=next.w;S.h=next.h;S.images=next.images;S.res=j;if(re)resetDraft();
    if(S.sel>=S.images.length)S.sel=0;render(tag);
  }catch(e){const s=$("resultSummary");s.textContent="Error: "+e.message;s.className="err"}
  finally{busy=false;if(again){again=false;run()}}}
function render(tag){
  const r=S.res,m=r.micro,worst=[...r.per_image].sort((a,b)=>a.iou-b.iou)[0];
  $("resultSummary").className="";
  $("resultSummary").textContent=(tag==="demo"?"Seeded demo ":tag==="import"?"Imported set ":"")+
    S.images.length+" pairs at threshold "+r.threshold+": micro IoU "+f3(m.iou)+", Dice "+f3(m.dice)+
    ". Worst: "+worst.name+" (IoU "+f3(worst.iou)+"). Computed in "+r.ms+" ms.";
  $("mi").textContent=f3(m.iou);$("md").textContent=f3(m.dice);$("ma").textContent=f3(r.macro.iou);
  $("mn").textContent=f3(r.macro.iou_nonempty_gt);$("tm").textContent=r.ms+" ms";
  table();drawOv();drawSweep();drawEd()}
function table(){
  const cols=[["name","Image"],["iou","IoU"],["dice","Dice"],["tp","TP"],["fp","FP"],["fn","FN"],["flag","Note"]];
  const hd=$("hd");hd.replaceChildren();
  for(const [k,l] of cols){const th=document.createElement("th"),b=document.createElement("button");
    b.textContent=l+(S.key===k?(S.dir>0?" ▲":" ▼"):"");
    th.setAttribute("aria-sort",S.key===k?(S.dir>0?"ascending":"descending"):"none");
    b.onclick=()=>{if(S.key===k)S.dir*=-1;else{S.key=k;S.dir=(k==="iou"||k==="dice"||k==="name"||k==="flag")?1:-1}table()};
    th.appendChild(b);hd.appendChild(th)}
  const rows=S.res.per_image.map((r,i)=>({...r,i}));
  rows.sort((a,b)=>(a[S.key]<b[S.key]?-1:a[S.key]>b[S.key]?1:0)*S.dir||a.i-b.i);
  const tb=$("tb2");tb.replaceChildren();
  for(const r of rows){const tr=document.createElement("tr");if(r.i===S.sel)tr.className="sel";
    const v=[r.name,f3(r.iou),f3(r.dice),r.tp,r.fp,r.fn,NOTE[r.flag]||""];
    v.forEach((x,j)=>{const td=document.createElement("td");td.textContent=x;if(j>0&&j<6)td.className="n";tr.appendChild(td)});
    tr.onclick=()=>{S.sel=r.i;table();drawOv()};tb.appendChild(tr)}}
function drawOv(){
  const c=$("ov"),x=c.getContext("2d"),im=S.images[S.sel],t=+$("thr").value,s=cell();
  x.clearRect(0,0,288,288);if(!im)return;$("selname").textContent="· "+im.name;
  for(let i=0;i<S.w*S.h;i++){const g=im.gt[i]==="1",p=im.prob[i]>=t;
    x.fillStyle=g&&p?C.tp:p?C.fp:g?C.fn:"rgba(28,35,51,"+(im.prob[i]/255*.22)+")";
    x.fillRect((i%S.w)*s,Math.floor(i/S.w)*s,s,s)}}
function drawSweep(){
  const c=$("sw"),x=c.getContext("2d"),W=c.width,H=c.height,P=28,sw=S.res.sweep;
  x.clearRect(0,0,W,H);x.font="11px ui-monospace,monospace";x.fillStyle="#6a7183";x.strokeStyle="#d9d3c4";
  for(let k=0;k<=4;k++){const y=H-P-(H-2*P)*k/4;x.beginPath();x.moveTo(P,y);x.lineTo(W-8,y);x.stroke();x.fillText((k/4).toFixed(2),0,y+4)}
  x.fillText("0",P,H-8);x.fillText("threshold",W/2-24,H-8);x.fillText("255",W-30,H-8);
  const X=t=>P+(W-P-8)*t/255,Y=v=>H-P-(H-2*P)*v;
  [[sw.iou,"#1c2333"],[sw.dice,C.tp],[sw.macro_iou,C.fn]].forEach(([a,col])=>{
    x.strokeStyle=col;x.lineWidth=2;x.beginPath();a.forEach((v,t)=>t?x.lineTo(X(t),Y(v)):x.moveTo(X(t),Y(v)));x.stroke()});
  x.lineWidth=1;x.strokeStyle=C.fp;x.setLineDash([4,3]);const tx=X(S.res.threshold);
  x.beginPath();x.moveTo(tx,6);x.lineTo(tx,H-P);x.stroke();x.setLineDash([])}
function drawEd(){
  const x=$("ed").getContext("2d"),s=cell();x.clearRect(0,0,288,288);
  for(let i=0;i<S.w*S.h;i++){const px=(i%S.w)*s,py=Math.floor(i/S.w)*s;
    if(D.gt[i]){x.fillStyle="#1c2333";x.fillRect(px,py,s,s)}
    if(D.sk[i]){x.strokeStyle=C.fp;x.lineWidth=2;x.strokeRect(px+2,py+2,s-4,s-4)}}
  x.lineWidth=1;x.strokeStyle="rgba(106,113,131,.25)";
  for(let k=0;k<=S.w;k++){x.beginPath();x.moveTo(k*s+.5,0);x.lineTo(k*s+.5,S.h*s);x.stroke()}
  for(let k=0;k<=S.h;k++){x.beginPath();x.moveTo(0,k*s+.5);x.lineTo(S.w*s,k*s+.5);x.stroke()}}
function paint(e){
  const c=$("ed"),b=c.getBoundingClientRect(),s=cell(),k=288/b.width;
  const cx=Math.floor((e.clientX-b.left)*k/s),cy=Math.floor((e.clientY-b.top)*k/s);
  if(cx<0||cy<0||cx>=S.w||cy>=S.h)return;
  (D.layer==="gt"?D.gt:D.sk)[cy*S.w+cx]=D.erase?0:1;drawEd()}
const ed=$("ed");
ed.onpointerdown=e=>{D.down=true;ed.setPointerCapture(e.pointerId);paint(e)};
ed.onpointermove=e=>{if(D.down)paint(e)};ed.onpointerup=()=>{D.down=false};
function tog(a,b,on){$(a).classList.toggle("on",on);$(b).classList.toggle("on",!on)}
$("lt").onclick=()=>{D.layer="gt";tog("lt","ls",true)};$("ls").onclick=()=>{D.layer="sk";tog("lt","ls",false)};
$("tb").onclick=()=>{D.erase=false;tog("tb","te",true)};$("te").onclick=()=>{D.erase=true;tog("tb","te",false)};
$("clr").onclick=()=>{(D.layer==="gt"?D.gt:D.sk).fill(0);drawEd()};
$("add").onclick=()=>{
  if(S.images.length>=48){$("resultSummary").textContent="Error: at most 48 pairs";return}
  const im={name:($("nm").value.trim()||"drawn-"+(S.images.length+1)).slice(0,40),gt:Array.from(D.gt).join(""),
    seed:Math.max(0,Math.min(2147483647,parseInt($("ps").value)||0))};
  if(D.sk.some(v=>v))im.sketch=Array.from(D.sk).join("");
  S.images.push(im);S.sel=S.images.length-1;run()};
$("thr").oninput=()=>{$("thv").textContent=$("thr").value;if(S.res)run()};
$("demoRun").onclick=async()=>{
  const sd=Math.max(0,Math.min(2147483647,parseInt($("dseed").value)||0));
  try{const j=await api("/api/demo?seed="+sd);await run({w:j.w,h:j.h,images:j.images},"demo")}
  catch(e){$("resultSummary").textContent="Error: "+e.message}};
function dl(n,t,ty){const a=document.createElement("a"),u=URL.createObjectURL(new Blob([t],{type:ty}));
  a.href=u;a.download=n;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),500)}
$("exj").onclick=()=>{if(S.res)dl("mask-ledger-set.json",JSON.stringify({format:"mask-ledger/1",w:S.w,h:S.h,images:S.images}),"application/json")};
$("exc").onclick=()=>{if(!S.res)return;
  const q=v=>{v=String(v);if(/^[=+\-@\t\r]/.test(v))v="'"+v;return '"'+v.replace(/"/g,'""')+'"'};
  const L=["name,tp,fp,fn,tn,iou,dice,note"];
  for(const r of S.res.per_image)L.push([q(r.name),r.tp,r.fp,r.fn,r.tn,r.iou.toFixed(6),r.dice.toFixed(6),q(NOTE[r.flag]||"")].join(","));
  dl("mask-ledger-results.csv",L.join("\n"),"text/csv")};
$("imp").onchange=async e=>{
  const f=e.target.files[0];e.target.value="";if(!f)return;
  try{if(f.size>900000)throw new Error("file too large (max 900 KB)");
    const d=JSON.parse(await f.text());if(!d||!Array.isArray(d.images))throw new Error("expected {w,h,images:[…]}");
    await run({w:d.w,h:d.h,images:d.images},"import")}
  catch(er){$("resultSummary").textContent="Import failed: "+er.message;$("resultSummary").className="err"}};
resetDraft();drawEd();$("demoRun").click();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg):
        self._send(code, json.dumps({"error": msg}).encode())

    def _host_ok(self):
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self._host_ok():
            return self._err(403, "bad host")
        u = urlsplit(self.path)
        if u.path == "/":
            return self._send(200, PAGE.encode(), "text/html")
        if u.path == "/api/demo":
            s = parse_qs(u.query).get("seed", ["7"])[0]
            if not (s.isascii() and s.isdigit() and len(s) <= 10 and int(s) <= MAXSEED):
                return self._err(400, "seed must be an integer 0..2147483647")
            return self._send(200, json.dumps(demo_images(int(s))).encode())
        self._err(404, "not found")

    def do_POST(self):
        if not self._host_ok():
            return self._err(403, "bad host")
        if self.path != "/api/evaluate":
            return self._err(404, "not found")
        origin = self.headers.get("Origin")
        if origin and origin not in (f"http://127.0.0.1:{self.server.server_address[1]}",
                                     f"http://localhost:{self.server.server_address[1]}"):
            return self._err(403, "bad origin")
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._err(415, "JSON required")
        cl = self.headers.get("Content-Length", "")
        if not cl.isdigit() or int(cl) > MAXBODY:
            return self._err(413, "missing or oversized body")
        try:
            res = evaluate(json.loads(self.rfile.read(int(cl))))
        except ValueError as e:
            return self._err(400, str(e))
        except Exception:
            return self._err(500, "internal error")
        self._send(200, json.dumps(res).encode())


def make_server(port=0):
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    port = 8765
    if len(sys.argv) > 1:
        if not sys.argv[1].isdigit() or int(sys.argv[1]) > 65535:
            sys.exit("usage: python3 app.py [port]")
        port = int(sys.argv[1])
    srv = make_server(port)
    print(f"Mask Ledger on http://127.0.0.1:{srv.server_address[1]}/  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
