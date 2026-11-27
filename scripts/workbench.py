"""Build a self-contained, offline HTML research workbench from generated reports."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_attention.outputs import results_dir  # noqa: E402


def render(results=None):
    """Render the workbench from one run's reports (defaults to this run's results directory)."""
    results = results or results_dir()
    video = json.loads((results / "video_memory/report.json").read_text())
    evidence = json.loads((results / "evidence/report.json").read_text())
    simulation = json.loads((results / "simulation/report.json").read_text())
    payload = (
        json.dumps(
            {
                "video": video,
                "queue": evidence["queue"],
                "simulation": simulation,
                "review": json.loads((results / "review_video/report.json").read_text()),
                "shift": json.loads((results / "shift/report.json").read_text()),
                "paired": json.loads((results / "paired/report.json").read_text()),
            },
            allow_nan=False,
        )
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>RoboSentinel AI | Research workbench</title><style>
    *{box-sizing:border-box}body{margin:0;background:#0d1421;color:#e5edf7;font:15px system-ui,sans-serif}main{max-width:1160px;margin:auto;padding:32px 22px}h1{font-size:32px;margin:8px 0}h2{font-size:20px}small,p{color:#aab8cc} .eyebrow{letter-spacing:3px;color:#5eead4;font-weight:700;font-size:12px}.panel{background:#172233;border:1px solid #2b3d53;border-radius:12px;padding:20px;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}.metric{background:#101a29;padding:15px;border-radius:8px}.metric strong{display:block;font-size:28px;margin-top:5px}svg{width:100%;height:auto}select{background:#101a29;color:#fff;padding:8px;border:1px solid #52647c;border-radius:6px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:10px;border-bottom:1px solid #2b3d53}th{color:#aab8cc}.scroll{overflow:auto;max-height:430px}button{background:#23374a;color:#fff;border:1px solid #52647c;padding:7px;border-radius:5px;cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#c0d8e8} .notice{border-left:3px solid #fbbf24;padding:10px 14px;background:#211e22}footer{color:#aab8cc;font-size:12px}</style><main><div class="eyebrow">RESEARCH ENGINEERING / OFFLINE WORKBENCH</div><h1>RoboSentinel AI</h1><p>Neural visual memory · temporal evidence · simulated policy evaluation</p><p class="notice">Generated demonstration data only. Review signals are not hazard probabilities. No physical robot or real-world safety validation.</p><section class="panel"><h2>Video experiment</h2><div class="grid" id="metrics"></div><h3>Novelty timeline</h3><svg id="timeline" viewBox="0 0 960 220" role="img" aria-label="Frame novelty scores and calibrated review threshold"></svg><small>Teal: novelty score. Amber: threshold. Red dots: flagged frames.</small></section><section class="panel"><h2>Dual-channel video review</h2><p>Calibrated novelty and known-class signals. Smaller p-values indicate stronger review evidence, not hazard probabilities.</p><div class="grid" id="dualmetrics"></div><label for="channel">Review channel </label><select id="channel"><option value="all">All frames</option><option value="novelty">Novelty</option><option value="known_class">Known class</option><option value="review">Any review</option></select><div class="scroll"><table><thead><tr><th>Frame</th><th>Seconds</th><th>Novelty p</th><th>Class p</th><th>Channels</th><th>Evidence</th></tr></thead><tbody id="dualrows"></tbody></table></div><pre id="dualdetail" aria-live="polite">Select a frame.</pre></section><section class="panel"><h2>Distribution-shift stress test</h2><p>Generated images only. Mitigation uses separate seeds, augmented training and pooled calibration.</p><table><thead><tr><th>Scenario</th><th>Original combined recall</th><th>Original normal review</th><th>Mitigated classifier recall</th><th>Mitigated normal review</th></tr></thead><tbody id="shiftrows"></tbody></table></section><section class="panel"><h2>Paired robustness and saved-model inference</h2><p>Equal training counts, identical test inputs and pooled calibration. This comparison includes failed unfamiliar-anomaly detection.</p><div class="grid" id="persistmetrics"></div><div class="scroll"><table><thead><tr><th>Scenario</th><th>Clean-trained recall</th><th>Augmented recall</th><th>Clean normal review</th><th>Augmented normal review</th></tr></thead><tbody id="pairedrows"></tbody></table></div></section><label for="filter">Priority </label><select id="filter"><option value="all">All observations</option><option value="2">Both signals</option><option value="1">One signal</option><option value="0">No signal</option></select><div class="scroll"><table><thead><tr><th>Frame</th><th>Time (s)</th><th>Priority</th><th>Interpretation</th><th>Evidence</th></tr></thead><tbody id="rows"></tbody></table></div><pre id="detail" aria-live="polite">Select an evidence row to inspect its provenance.</pre></section><section class="panel"><h2>Reinforcement learning comparison</h2><p>Hypothetical corridor, 200 held-out episodes per policy. Lower collision rate is better.</p><table><thead><tr><th>Policy</th><th>Collision rate</th><th>Mean episode reward</th></tr></thead><tbody id="policies"></tbody></table></section><footer>RoboSentinel AI · source-only research portfolio · generated evidence</footer></main><script type="application/json" id="data">"""
        + payload
        + """</script><script>
const d=JSON.parse(document.getElementById('data').textContent),v=d.video;
const pct=x=>(100*x).toFixed(2)+'%';
function el(tag,txt,parent){const e=document.createElement(tag);e.textContent=txt;parent.append(e);return e;}
for(const [label,value] of [['Frames',v.frames.length],['Review frames',v.frames.filter(f=>f.review).length],['Average precision',pct(v.benchmark.average_precision)],['ROC-AUC',pct(v.benchmark.roc_auc)]]){const m=el('div','',document.getElementById('metrics'));m.className='metric';el('small',label,m);el('strong',value,m);}
const review=d.review;for(const [label,value] of [['Frames',review.frames.length],['Flagged',review.frames.filter(f=>f.review).length],['Combined recall',pct(review.benchmark.metrics.combined.recall)],['Normal review',pct(review.benchmark.metrics.combined.normal_review_rate)]]){const m=el('div','',document.getElementById('dualmetrics'));m.className='metric';el('small',label,m);el('strong',value,m);}
function refreshDual(){const body=document.getElementById('dualrows');body.replaceChildren();const mode=document.getElementById('channel').value;for(const f of review.frames){if(mode==='review'&&!f.review)continue;if(!['all','review'].includes(mode)&&!f.review_channels.includes(mode))continue;const tr=el('tr','',body);for(const val of [f.frame,f.seconds.toFixed(2),f.novelty_pvalue.toFixed(4),f.known_class_pvalue.toFixed(4),f.review_channels.join(', ')||'None'])el('td',val,tr);const b=el('button','Inspect',el('td','',tr));b.onclick=()=>document.getElementById('dualdetail').textContent=JSON.stringify(f,null,2);}}document.getElementById('channel').addEventListener('change',refreshDual);refreshDual();for(const [name,s] of Object.entries(d.shift.scenarios)){const m=d.shift.mitigation.scenarios[name],tr=el('tr','',document.getElementById('shiftrows'));for(const val of [name,pct(s.combined.recall),pct(s.combined.normal_review_rate),pct(m.recall),pct(m.normal_review_rate)])el('td',val,tr);}
for(const [name,r] of Object.entries(d.paired.scenarios)){const tr=el('tr','',document.getElementById('pairedrows'));for(const val of [name,pct(r.baseline.recall),pct(r.robust.recall),pct(r.baseline.normal_review_rate),pct(r.robust.normal_review_rate)])el('td',val,tr);}const persisted=d.paired.persisted_video;for(const [label,value] of [['Reloaded frames',persisted.frames],['Known-anomaly recall',pct(persisted.recall)],['Normal review',pct(persisted.normal_review_rate)]]){const m=el('div','',document.getElementById('persistmetrics'));m.className='metric';el('small',label,m);el('strong',value,m);}
const svg=document.getElementById('timeline'),ns='http://www.w3.org/2000/svg',max=Math.max(v.threshold,...v.frames.map(f=>f.novelty),.00001),x=i=>40+900*i/Math.max(1,v.frames.length-1),y=n=>190-165*n/max;
function shape(name,attrs){const e=document.createElementNS(ns,name);for(const [k,val] of Object.entries(attrs))e.setAttribute(k,val);svg.append(e);return e;}
for(let i=0;i<=4;i++){const val=max*i/4;shape('line',{x1:40,x2:940,y1:y(val),y2:y(val),stroke:'#314259'});const t=shape('text',{x:2,y:y(val)+4,fill:'#aab8cc','font-size':11});t.textContent=val.toFixed(2);}
shape('line',{x1:40,x2:940,y1:y(v.threshold),y2:y(v.threshold),stroke:'#fbbf24','stroke-dasharray':'6 5'});shape('polyline',{points:v.frames.map((f,i)=>x(i)+','+y(f.novelty)).join(' '),fill:'none',stroke:'#5eead4','stroke-width':2});v.frames.forEach((f,i)=>{if(f.review)shape('circle',{cx:x(i),cy:y(f.novelty),r:3,fill:'#fb7185'});});
function refresh(){const body=document.getElementById('rows');body.replaceChildren();const filter=document.getElementById('filter').value;for(const r of d.queue){if(filter!=='all'&&String(r.priority)!==filter)continue;const tr=el('tr','',body);for(const val of [r.frame,r.seconds.toFixed(2),r.priority,r.interpretation])el('td',val,tr);const b=el('button','Inspect',el('td','',tr));b.onclick=()=>document.getElementById('detail').textContent=JSON.stringify(r,null,2);}}document.getElementById('filter').addEventListener('change',refresh);refresh();for(const [name,p] of Object.entries(d.simulation.policies)){const tr=el('tr','',document.getElementById('policies'));for(const val of [name,pct(p.collision_rate),p.mean_episode_reward.toFixed(2)])el('td',val,tr);}
</script></html>"""
    )


if __name__ == "__main__":
    out = results_dir() / "workbench.html"
    out.write_text(render(), encoding="utf-8")
    print(out)
