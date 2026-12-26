"""Generate the offline per-layer comparison from the validated evidence."""

import csv
import json
from pathlib import Path

import numpy as np
from replay import heldout

ROOT = Path(__file__).resolve().parent / "results"
PAIRS = {
    11700: (16700, 16700),
    15805: (16805, 16805),
    1875: (11785, 175),
    7310: (17310, 17310),
}


def collect():
    with (ROOT / "attention.csv").open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    summary = json.loads((ROOT / "summary.json").read_bytes())
    codes = dict(heldout._station_codes())
    with np.load(ROOT / "heads.npz", allow_pickle=False) as archive:
        layers = 100 * archive["head_mass"].mean(axis=2, dtype=np.float64)
        pages = archive["page_counts"]
    out = {}
    for rec in records:
        n = int(rec["target"])
        if n not in PAIRS:
            continue
        profile = rec["profile"]
        k = int(rec["station"])
        rival = PAIRS[n][int(profile == "38c")]
        if k not in (n, rival):
            continue
        pair = out.setdefault(n, {}).setdefault(
            profile, dict(alt=rival, answer=codes[int(rec["returned_station"])], correct=codes[n])
        )
        i = int(rec["row"])
        count = int(rec["queries"])
        pair.setdefault(rec["view"], {})[k] = dict(
            q=count,
            visible=pages[i].tolist(),
            mass=np.round(layers[i][:, :, [0, 2]], 7).tolist(),
        )
    return dict(data=out, layers=summary["global_layers"])


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Muse · Inventory attention</title>
<style>
:root{--bg:#f5f5ef;--fg:#142c32;--muted:#4f6266;--edge:#ccd6d3;--a:#087768;--b:#ac4820;--light:#ecf0eb}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0}
main{width:min(1180px,94%);margin:30px auto}
h1{font:normal clamp(30px,4vw,48px)/1.1 Georgia,serif;letter-spacing:-.03em;margin:10px 0}
p{margin:7px 0;color:var(--muted)}
.eyebrow,.label,label{font-size:12px;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
nav,.options,.legend,.topline{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
nav{margin:21px 0 14px}
button,select{font:inherit;cursor:pointer;color:var(--fg);border:1px solid var(--edge);background:white;border-radius:6px;padding:7px 12px}
button[aria-pressed=true]{color:white;background:var(--fg);border-color:var(--fg)}
button:hover,select:hover{border-color:var(--fg)}
:focus-visible{outline:3px solid #417cad;outline-offset:3px}
.options{gap:16px;padding:14px 0;border-top:1px solid var(--edge)}
label{display:grid;gap:5px}
select{letter-spacing:0;text-transform:none;font:14px system-ui,sans-serif}
.legend{justify-content:space-between;font-size:13px;color:var(--muted);margin:2px 0 10px}
.legend span{display:flex;gap:6px;align-items:center}
i{display:inline-block;width:17px;height:10px;background:var(--a)}
i.b,.bar.b{background:var(--b)}
.absent{background:repeating-linear-gradient(135deg,#ededeb,#ededeb 3px,#a6b1ae 3px,#a6b1ae 4px)}
.compare{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
article{background:white;border-radius:10px;border:1px solid var(--edge);padding:17px 20px}
.topline{justify-content:space-between}
h2{margin:0;font-size:20px}
.answer{font-size:14px;color:var(--muted)}
strong{color:var(--fg)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}
.stat{font-size:13px;color:var(--a);border-top:3px solid;padding-top:7px}
.stat.b{color:var(--b)}
.stat b{display:block;font-size:25px;line-height:1.25;font-variant-numeric:tabular-nums}
.stat small{font-size:12px;color:var(--muted)}
.line{display:grid;align-items:center;grid-template-columns:30px 1fr 65px 1fr 65px;gap:7px;min-height:23px;color:var(--muted);font:12px/1.3 Consolas,monospace}
.line b{color:var(--fg);font-weight:normal}
.line span{text-align:right}
.bar{height:10px;background:var(--a);min-width:1px}
.track{height:10px;background:var(--light)}
.intro{margin-bottom:13px;font-size:14px}
.summary{display:grid;grid-template-columns:1fr 1fr;margin:18px 0;gap:16px}
.summary div{padding:13px 15px;background:#e7eee9;border-left:3px solid var(--a)}
.summary p{color:var(--fg);font-size:14px}
footer{font-size:13px;margin-top:15px}
@media(max-width:850px){.compare,.summary{grid-template-columns:1fr}.options{gap:10px}main{margin-top:18px}}
@media(max-width:520px){article{padding:11px}.line{grid-template-columns:25px 1fr 54px 1fr 54px;gap:4px;font-size:11px}nav{gap:5px}nav button{padding:6px 9px;font-size:14px}.stat b{font-size:21px}label,select{width:100%}.legend{gap:6px}h2{font-size:18px}.answer{font-size:13px}}
</style></head>
<body><main>
<div class="eyebrow">Muse Glimmer 1.5 · IQ2 · 262,144 input tokens</div>
<h1>Which station got the attention?</h1>
<p>Compare the requested record with the record behind the wrong code. Both profiles read the same saved inventory.</p>
<nav aria-label="Requested station"><span class="label">Station</span>
<button>11700</button><button>15805</button><button>1875</button><button>7310</button></nav>
<div class="options">
<label>Moment<select id="view">
<option value="question_number">Reading the station number</option>
<option value="first_start" selected>Predicting the first code token</option>
<option value="first_next">Predicting the second code token</option>
<option value="first_code">First occurrence, whole code</option>
<option value="final_start">Final answer, first code token</option>
<option value="final_code">Final answer, whole code</option>
</select></label>
<label>Tokens counted<select id="span"><option value="0">Whole station record</option><option value="1">Access code only</option></select></label>
<label>Attention calculation<select id="calc"><option value="0">Measured in the kernel</option><option value="1">Same query with all pages</option></select></label>
</div>
<div class="intro" id="explain"></div>
<div class="legend"><span><i></i>Requested station</span><span><i class="b"></i>Competing station</span><span id="absent"><i class="absent"></i>Page absent</span><span id="scale"></span></div>
<div class="compare" aria-live="polite"></div>
<div class="summary"><div><strong>What changed with full decode?</strong><p id="control"></p></div>
<div><strong>What changed with one extra full batch?</strong><p id="once"></p></div></div>
<footer>
<p>Each bar shows the share of attention assigned to the selected tokens in one global layer, averaged over its 32 heads. The headline percentages average all 13 layers equally. Attention mass is not a probability of answering correctly.</p>
<p>The first occurrence can precede the final answer. The 39 sliding-window layers cannot reach these records. The two profiles generated different continuations, so their first occurrences may be at different output positions.</p>
</footer>
</main>
<script>
const {data,layers}=__PAYLOAD__;
const $=q=>document.querySelector(q);
let station=11700;
const labels={
 11700:["Both returned QQE-5344. The regular 38c run returned CKF-8770 from 16700, even though 11700 led when it predicted the first token.","The full batch at 64 generated tokens reversed the error. Refreshing at 56 or 66 missed it."],
 15805:["Both still returned XZX-4348 from 16805. The correct code was LGC-2708.","The full batch at 51 generated tokens left the wrong code intact. The first 64 generated tokens matched the original."],
 1875:["Both returned UEQ-5093 from 11785. Sparse 38c had returned AMK-4859 from 175. The correct code was AER-1148.","The full batch at 416 generated tokens changed the output, but Muse reached the 2,048-token limit without a final answer."],
 7310:["Both returned NQG-2313 from 17310. The correct code was QWX-6784.","The full batch at 43 generated tokens left the wrong code intact. The first 240 generated tokens matched the original."]
};
function fmt(n){return n===0?"0%":n<.001?"<0.001%":n.toFixed(n<.1?3:2)+"%"}
function draw(){
 const view=$("#view").value, mode=Number($("#calc").value), field=Number($("#span").value);
 const profiles=["38b","38c"].map(name=>{
  const p=data[station][name];
  const sides=[station,p.alt].map(id=>{
   const a=p[view][id], values=a.mass.map(l=>l[mode][field]);
   const presence=a.visible.map(c=>field?c[1]:Math.max(...c));
   const count=a.visible.reduce((s,c)=>s+c[1],0);
   return {id,values,presence,mean:values.reduce((x,y)=>x+y,0)/13,available:count+"/"+(a.q*13)};
  });
  return {name,p,sides}
 });
 const peak=Math.max(...profiles.flatMap(p=>p.sides.flatMap(s=>s.values)));
 const scale=Math.max(0.001,Number((Math.ceil(peak/Math.pow(10,Math.floor(Math.log10(peak||1))-1))*Math.pow(10,Math.floor(Math.log10(peak||1))-1)).toPrecision(5)));
 $("#scale").textContent="Shared scale  0 – "+fmt(scale);
 $("#absent").style.display=mode?"none":"flex";
 $("#explain").textContent=mode?"Rescoring holds the query fixed. A real full decode can change later queries and the answer.":"The page counts show how often each code was available across the displayed layers and query positions.";
 if(station===1875)$("#explain").textContent+=" Station 1875 spans two pages. Its number starts on one page and its code is on the next.";
 $(".compare").innerHTML=profiles.map(({name,p,sides})=>{
   const stats=sides.map((s,i)=>'<div class="stat '+(i?"b":"")+'">Station '+s.id+'<b>'+fmt(s.mean)+'</b><small>'+(mode?"All pages included":"Code visible "+s.available)+'</small></div>').join("");
   const rows=layers.map((layer,j)=>'<div class="line"><b>L'+layer+'</b>'+sides.map((s,i)=>{
      const val=s.values[j], absent=!mode&&!s.presence[j];
      const detail=absent?"Page absent":val.toPrecision(5)+"%";
      const bar=absent?'<div class="absent" style="height:10px"></div>':'<div class="track"><div class="bar '+(i?"b":"")+'" style="width:'+(val/scale*100)+'%;min-width:'+(val?1:0)+'px"></div></div>';
      return bar+'<span title="'+detail+'">'+(absent?"—":fmt(val))+'</span>'
   }).join("")+'</div>').join("");
   return '<article><div class="topline"><h2>IQ2 · '+name+'</h2><div class="answer">Returned <strong>'+p.answer+'</strong> · '+(p.answer===p.correct?"Correct":"Wrong")+'</div></div><div class="pair">'+stats+'</div>'+rows+'</article>'
 }).join("");
 $("#control").textContent=labels[station][0]; $("#once").textContent=labels[station][1];
 document.querySelectorAll("nav button").forEach(b=>b.setAttribute("aria-pressed",String(Number(b.textContent)===station)));
}
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{station=Number(b.textContent);draw()});
document.querySelectorAll("select").forEach(s=>s.onchange=draw);
draw();
</script></body></html>
"""

if __name__ == "__main__":
    encoded = json.dumps(collect(), separators=(",", ":"), allow_nan=False)
    (ROOT / "compare.html").write_text(HTML.replace("__PAYLOAD__", encoded), encoding="utf8", newline="\n")
