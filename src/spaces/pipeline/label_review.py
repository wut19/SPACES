"""Review and correct the filter's labels by eye, one item at a time.

    python -m spaces.pipeline.label_review --port 8011
    python -m spaces.pipeline.label_review --final_root data/droid_batch4_cei_final \
        --order boundary            # label where it changes the outcome first

Reads ``<final_root>/_filter_report.json`` (written by ``scripts/filter_final_data.py``)
and writes ``<final_root>/_filter_labels.json``, the ground truth
``scripts/fit_filter_thresholds.py`` then fits thresholds against.

WHY THIS EXISTS
===============
Every threshold in the filter is currently a guess -- set from a handful of local episodes,
and twice already measurably wrong on real data. The only way to fix that is labelled
ground truth, and the only source of it is someone looking at the video. So this shows the
composite next to what the filter measured and decided, and asks for one keystroke.

REVIEWING A SUBSET IS EXPECTED, so the default order is ``boundary``: items whose
measurements sit CLOSEST to a threshold, scored as the smallest normalised distance to any
active cutoff. Those are the items whose label actually moves a fitted threshold -- an
episode at 200 px when the cutoff is 30 confirms only what is already known, while one at
28 px decides where the line belongs. Labelling 100 boundary items is worth more than 1000
random ones, and the fitter reports how much of the decision region the labels cover.

KEYS
====
``a`` accept the filter's verdict as ground truth -- the fast path, and correct most of the
      time, which is the point.
``g`` good        no defect
``e`` extrinsic   the robot is in the WRONG PLACE -- grossly misprojected, wrong pose
``o`` offset      the robot is broadly right but the end-effector is OFFSET from the
                  object it grasps. Kept separate from ``e`` on purpose: silhouette IoU
                  cannot see a few centimetres at the fingertips, so the two need
                  different measurements and therefore different labels.
``m`` arm         endpoint pointing wrong while moving
``l`` light       robot too light
``d`` dark        robot too dark
``b`` broken      truncated / unusable file
``u`` clear the label     ``space``/``j`` next     ``k`` previous
Labels are a SET -- an item can be both misplaced and too dark -- so the mode keys toggle.
Every keystroke is persisted immediately; there is no save button to forget.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from spaces.config import apply_config
from spaces.pipeline import dashboard
from spaces.pipeline.final_review import media_path

# The label vocabulary, and which of the filter's reasons each one corresponds to. The
# mapping is what lets "accept the verdict" turn a prediction into ground truth, and what
# lets the fitter score a rule against the right label.
MODES: dict = {
    "good": {"key": "g", "reasons": [], "colour": "#34a853"},
    # Deliberately two labels, not one. They are different failures measured different
    # ways, and conflating them would corrupt both fits: silhouette IoU is computed over
    # the whole arm and CANNOT see a few centimetres at the fingertips, so labelling a
    # small grasp offset as 'extrinsic' asks the IoU threshold to explain something it is
    # blind to, dragging it to a value that flags healthy episodes instead.
    "extrinsic": {"key": "e", "colour": "#f9ab00",
                  "reasons": ["extrinsic_low_iou", "extrinsic_kept_initial",
                              "extrinsic_gripper_offmask",
                              "extrinsic_gripper_misaligned"]},
    "offset": {"key": "o", "colour": "#ff8a65",
               "reasons": ["extrinsic_grasp_offset", "grasp_no_contact",
                           "grasp_pad_offset"]},
    "arm": {"key": "m", "reasons": ["arm_descend_up"], "colour": "#a142f4"},
    "light": {"key": "l", "reasons": ["relight_too_light"], "colour": "#fdd663"},
    "dark": {"key": "d", "reasons": ["relight_too_dark", "relight_unfit"],
             "colour": "#4dd0e1"},
    "broken": {"key": "b", "colour": "#ea4335",
               "reasons": ["video_truncated", "frame_mismatch", "tiny_file",
                           "stale_final"]},
}

# Measures the filter thresholds on, with the direction and a scale used only to normalise
# "distance to the cutoff" when ordering by informativeness.
MEASURES = [
    ("iou", "below", 0.45, 0.15),
    ("grasp_shift_excess_px", "above", 40.0, 15.0),
    ("seed_off_mask_px", "above", 25.0, 12.0),
    ("grasp_cover", "below", 0.25, 0.15),
    ("pad_tip_max_mm", "above", 50.0, 20.0),
    ("ext_gripper_cover", "below", 0.40, 0.15),
    ("descend_up_excess", "above", 0.15, 0.2),
    ("surround_error_abs", "above", 45.0, 25.0),
    ("area_delta_abs", "above", 45.0, 25.0),
]


def item_key(it: dict) -> str:
    return f"{it.get('dataset')}|{it.get('target')}|{it.get('ep')}|{it.get('camera')}"


def predicted(it: dict) -> list:
    """The filter's verdict, translated into label vocabulary."""
    rs = set(it.get("reasons") or [])
    out = [m for m, spec in MODES.items() if m != "good" and (set(spec["reasons"]) & rs)]
    return out or ["good"]


def boundary_score(it: dict) -> float:
    """Smallest normalised distance from any measurement to its cutoff.

    0 means the item sits exactly on a decision boundary, where its label carries the most
    information about where the threshold belongs. Items with no measurement at all sort
    last: nothing can be learned from them.
    """
    best = 9e9
    for key, _direction, cut, scale in MEASURES:
        v = it.get(key)
        if v is None:
            base = key[:-4] if key.endswith("_abs") else None
            if base and it.get(base) is not None:
                v = abs(it[base])
            else:
                continue
        best = min(best, abs(float(v) - cut) / max(scale, 1e-9))
    return best


def load_report(roots: list) -> list:
    items, seen = [], set()
    for r in roots:
        p = Path(r) / "_filter_report.json"
        try:
            blob = json.loads(p.read_text())
        except Exception as exc:
            print(f"[label] {p}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        n = 0
        for it in blob.get("items") or []:
            k = item_key(it)
            if k in seen:
                continue
            seen.add(k)
            for base in ("surround_error", "area_delta"):
                if it.get(base) is not None:
                    it[f"{base}_abs"] = abs(float(it[base]))
            it["_pred"] = predicted(it)
            it["_bnd"] = boundary_score(it)
            items.append(it)
            n += 1
        print(f"[label] {p.parent.name}: {n} item(s)")
    return items


INDEX_HTML = r"""<!doctype html><meta charset=utf-8>
<title>CEI label review</title>
<style>
 :root{--bg:#14161a;--fg:#e8eaed;--dim:#9aa0a6;--card:#1e2126;--line:#2c3036;--hi:#8ab4f8}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--fg);
      font:13px/1.45 -apple-system,Segoe UI,Roboto,sans-serif}
 header{background:#0f1115;border-bottom:1px solid var(--line);padding:8px 12px;
        display:flex;gap:10px;align-items:center;flex-wrap:wrap}
 select,button{background:var(--card);color:var(--fg);border:1px solid var(--line);
        border-radius:5px;padding:4px 8px;font:inherit;cursor:pointer}
 button:hover{border-color:var(--hi)}
 .wrap{display:grid;grid-template-columns:1fr 340px;gap:12px;padding:12px;
       align-items:start}
 .vids{display:grid;grid-template-columns:1fr 1fr;gap:8px}
 .vids figure{margin:0;background:var(--card);border:1px solid var(--line);
              border-radius:7px;overflow:hidden}
 .vids video{width:100%;aspect-ratio:4/3;background:#000;display:block;object-fit:contain}
 .vids figcaption{padding:4px 7px;font-size:11px;color:var(--dim)}
 .panel{background:var(--card);border:1px solid var(--line);border-radius:7px;padding:10px;
        position:sticky;top:12px}
 table{width:100%;border-collapse:collapse;font-size:12px}
 td{padding:2px 0;vertical-align:top} td:first-child{color:var(--dim);padding-right:8px}
 .chip{display:inline-block;padding:2px 8px;border-radius:11px;font-size:11px;
       margin:2px 3px 2px 0;border:1px solid var(--line)}
 .chip.on{color:#101216;font-weight:600}
 .flag{color:#f9ab00}
 .bar{height:6px;background:#0f1115;border-radius:3px;overflow:hidden;margin:6px 0}
 .bar>i{display:block;height:100%;background:var(--hi)}
 kbd{background:#0f1115;border:1px solid var(--line);border-radius:4px;padding:0 4px;
     font-size:11px}
 .hint{color:var(--dim);font-size:11px;line-height:1.7}
 .big{font-size:15px;font-weight:600}
 .warn{color:#ea4335}
</style>
<header>
  <b>label review</b>
  <select id=order autocomplete=off>
    <option value=boundary>near a threshold first (most informative)</option>
    <option value=unlabelled>unlabelled first</option>
    <option value=flagged>flagged first</option>
    <option value=clean>unflagged first</option>
    <option value=random>random</option>
  </select>
  <select id=only autocomplete=off>
    <option value=all>all items</option>
    <option value=todo>only unlabelled</option>
    <option value=done>only labelled</option>
    <option value=disagree>only where I disagreed</option>
  </select>
  <select id=target autocomplete=off><option value=all>all targets</option></select>
  <span id=prog class=hint></span>
  <span style="flex:1"></span>
  <button onclick="step(-1)">← prev</button>
  <button onclick="step(1)">next →</button>
</header>
<div id=err style="display:none;margin:10px 12px;padding:9px 11px;border-radius:6px;
     background:#3b1a1a;border:1px solid #ea4335;color:#ffd7d5"></div>
<div class=wrap>
  <div>
    <div class=vids id=vids></div>
    <div class=hint style="padding:8px 2px" id=where></div>
  </div>
  <div class=panel>
    <div class=big id=ttl>—</div>
    <div class=bar><i id=pbar style="width:0"></i></div>
    <div style="margin:8px 0"><span class=hint>filter says</span><br><span id=pred></span></div>
    <div style="margin:8px 0"><span class=hint>ground truth (yours)</span><br><span id=truth></span></div>
    <table id=meas></table>
    <div class=hint style="margin-top:10px">
      <kbd>a</kbd> accept filter · <kbd>g</kbd> good<br>
      <kbd>e</kbd> extrinsic — robot in the WRONG PLACE<br>
      <kbd>o</kbd> offset — robot right, but the end-effector MISSES the object<br>
      <kbd>m</kbd> arm — endpoint points wrong while moving<br>
      <kbd>l</kbd> too light · <kbd>d</kbd> too dark · <kbd>b</kbd> broken file<br>
      <kbd>u</kbd> clear · <kbd>space</kbd>/<kbd>j</kbd> next · <kbd>k</kbd> prev<br>
      mode keys TOGGLE — an item can be several things at once.
    </div>
  </div>
</div>
<script>
// Any failure must be visible IN THE PAGE. A thrown error otherwise leaves the panels at
// their placeholder text, which is indistinguishable from "no data" and impossible to
// diagnose over a tunnel.
function fail(where,e){
  const box=document.getElementById('err');
  box.style.display='block';
  box.innerHTML=`<b>${where} failed:</b> ${(e&&e.message)||e}<br>`
    +`<span class=hint>Check the server directly, on the machine running it: `
    +`<code>curl -s localhost:PORT/api/health</code></span>`;
  console.error(where,e);
}
addEventListener('error',e=>fail('script',e.error||e.message));
addEventListener('unhandledrejection',e=>fail('request',e.reason));
const MODES=__MODES__, DEFAULTS=__DEFAULTS__;
// Requests are relative to the directory this page was served from, NOT to the server
// root. On a cluster the viewer is usually reached through a reverse proxy under a path
// prefix (…/proxy/6007/); an absolute "/api/items" escapes that prefix and hits the
// proxy itself, which answers with its own plain-text 404. Deriving the base from
// location.pathname works whether the prefix exists or not.
const BASE=location.pathname.replace(/[^/]*$/,'');
async function getJSON(rel){
  const r=await fetch(BASE+rel,{headers:{'Accept':'application/json'}});
  const txt=await r.text();
  try{ return JSON.parse(txt); }
  catch(e){
    throw new Error(`${BASE+rel} returned ${r.status} `
      +`${(r.headers.get('content-type')||'?')}: ${txt.slice(0,120)}`
      +` — if that looks like a proxy page rather than this server, the path prefix is `
      +`being stripped differently than expected.`);
  }
}
let items=[],i=0,labels={},stats={},booted=false;
// The dropdowns are set from the server's defaults before the first read. autocomplete=off
// is not honoured for session restore in every browser, and a value restored from a
// previous visit silently selects nothing -- which is indistinguishable from missing data.
function applyDefaults(){
  $('order').value=DEFAULTS.order; $('only').value='all'; $('target').value='all';}
const $=x=>document.getElementById(x);
const num=(v,d=3)=>v==null?'—':(typeof v=='number'?v.toFixed(d):v);

async function boot(){
 try{
  if(!booted){applyDefaults();booted=true;}
  let q={order:$('order').value,only:$('only').value,target:$('target').value};
  let j=await getJSON('api/items?'+new URLSearchParams(q));
  // Self-heal: an empty result from a non-default filter is almost always a left-over
  // dropdown, so reset once and retry rather than showing a dead end.
  if(!j.items.length && (q.only!='all'||q.target!='all')){
    applyDefaults();
    const j2=await getJSON('api/items?'+new URLSearchParams({
      order:$('order').value,only:'all',target:'all'}));
    if(j2.items.length){j=j2; j.recovered=q;}
  }
  items=j.items; labels=j.labels; stats=j.stats; window._why=j.why||'';
  if(j.recovered) $('where').innerHTML=`<span class=flag>reset the dropdowns</span> — `
    +`only=${j.recovered.only}/target=${j.recovered.target} matched nothing `
    +`(a value your browser restored from a previous visit).`;
  const t=$('target');
  if(t.options.length<2) for(const x of j.targets){
    const o=document.createElement('option'); o.value=o.textContent=x; t.appendChild(o);}
  i=0; render();
 }catch(e){fail('loading items',e);}
}
function chip(name,on){
  const c=MODES[name]?MODES[name].colour:'#9aa0a6';
  return `<span class="chip${on?' on':''}" style="${on?`background:${c};border-color:${c}`
    :`color:${c}`}">${name}</span>`;
}
function render(){
  if(!items.length){
    $('ttl').textContent='nothing matches these dropdowns';
    $('vids').innerHTML='';
    $('where').innerHTML=(window._why||'')
      +'<br>Browsers restore dropdown values across reloads, so this is usually a '
      +'left-over filter rather than missing data.'
      +'<br><button onclick="resetFilters()">reset the dropdowns</button>';
    $('pred').innerHTML=''; $('truth').innerHTML=''; $('meas').innerHTML='';
    return;}
  i=Math.max(0,Math.min(items.length-1,i));
  const it=items[i], k=it._key, lab=labels[k];
  $('ttl').textContent=`${it.target} · ${it.camera}`;
  $('where').textContent=`${it.dataset} / ${it.ep}   —   item ${i+1} of ${items.length}`;
  $('pbar').style.width=(100*stats.labelled/Math.max(1,stats.total)).toFixed(1)+'%';
  $('prog').innerHTML=`${stats.labelled}/${stats.total} labelled`
    +(stats.disagree?` · <span class=flag>${stats.disagree} corrections</span>`:'');
  $('pred').innerHTML=(it._pred||[]).map(m=>chip(m,false)).join('')
    +(it.reasons&&it.reasons.length?`<br><span class=hint>${it.reasons.join(', ')}</span>`:'');
  $('truth').innerHTML=lab&&lab.truth&&lab.truth.length
    ? lab.truth.map(m=>chip(m,true)).join('')
    : '<span class=hint>not labelled yet</span>';
  const rows=[['boundary score',num(it._bnd,2)+(it._bnd<1?'  ← near a cutoff':'')],
    ['extrinsic IoU',num(it.iou)],
    ['hand shift px (excess)',num(it.grasp_shift_excess_px,1)
      +(it.grasp_shift_saturated?'  ← at the search limit':'')],
    ['hand shift px (raw)',num(it.grasp_shift_px_max,1)],
    ['source pads off mask px',num(it.seed_off_mask_px,1)],
    ['hand covers real gripper',num(it.grasp_cover,3)],
    ['pad-to-fingertip mm',num(it.pad_tip_max_mm,0)],
    ['extrinsic: gripper in mask',num(it.ext_gripper_cover,3)],
    ['descend-up excess',num(it.descend_up_excess)],
    ['frames',num(it.num_frames,0)]];
  $('meas').innerHTML=rows.map(([a,b])=>`<tr><td>${a}</td><td>${b}</td></tr>`).join('');
  const v=(kind,cap)=>`<figure><video src="${BASE}media/${kind}/${i}" autoplay muted loop
      playsinline preload=auto></video><figcaption>${cap}</figcaption></figure>`;
  $('vids').innerHTML=v('composite','composite (what ships)')+v('source','source video')
    +v('robot','robot only')+v('inpainted','inpainted background');
}
async function put(truth,accept){
  const it=items[i];
  const r=await fetch(BASE+'api/label',{method:'POST',body:JSON.stringify(
    {key:it._key,truth:truth,accept:accept,predicted:it._pred})});
  const j=await r.json(); labels[it._key]=j.label; stats=j.stats; render();
}
function toggle(m){
  const cur=(labels[items[i]._key]||{}).truth||[];
  let next;
  if(m=='good') next=cur.includes('good')?[]:['good'];
  else next=cur.includes(m)?cur.filter(x=>x!=m):[...cur.filter(x=>x!='good'),m];
  put(next,false);
}
function step(d){i+=d;render();window.scrollTo(0,0);}
function resetFilters(){
  $('order').value='boundary'; $('only').value='all'; $('target').value='all'; boot();}
addEventListener('keydown',e=>{
  if(e.target.tagName=='SELECT')return;
  const k=e.key.toLowerCase();
  if(k==' '||k=='j'){e.preventDefault();step(1);return;}
  if(k=='k'){e.preventDefault();step(-1);return;}
  if(k=='a'){put(items[i]._pred,true).then(()=>step(1));return;}
  if(k=='u'){put([],false);return;}
  for(const [m,s] of Object.entries(MODES)) if(s.key==k){toggle(m);return;}
});
$('order').onchange=$('only').onchange=$('target').onchange=boot;
boot();
</script>
"""


SHOWN_FIELDS = ("dataset", "target", "ep", "inner", "camera", "reasons", "iou",
                "grasp_shift_excess_px", "grasp_shift_px_max",
                "grasp_shift_saturated", "seed_off_mask_px", "grasp_cover",
                "pad_tip_max_mm", "ext_gripper_cover",
                "descend_up_excess", "num_frames")


def finite(v):
    """None for anything json cannot represent, so the browser can always parse."""
    if isinstance(v, float):
        return v if v == v and v not in (float("inf"), float("-inf")) else None
    return v


def slim(it: dict) -> dict:
    d = {k: finite(it.get(k)) for k in SHOWN_FIELDS}
    d["_key"] = item_key(it)
    d["_pred"] = it["_pred"]
    d["_bnd"] = finite(it["_bnd"])
    return d


def make_handler(items: list, labels: dict, path: Path, lock: threading.Lock,
                 default_order: str = "boundary", page: int = 400):
    order_cache: dict = {}

    def stats() -> dict:
        dis = sum(1 for v in labels.values() if v.get("truth") is not None
                  and sorted(v["truth"]) != sorted(v.get("predicted") or []))
        return {"total": len(items), "labelled": len(labels), "disagree": dis}

    def view(order: str, only: str, target: str) -> list:
        sel = [it for it in items if target in ("all", None, it.get("target"))]
        if only == "todo":
            sel = [it for it in sel if item_key(it) not in labels]
        elif only == "done":
            sel = [it for it in sel if item_key(it) in labels]
        elif only == "disagree":
            sel = [it for it in sel
                   if item_key(it) in labels
                   and sorted(labels[item_key(it)].get("truth") or [])
                   != sorted(labels[item_key(it)].get("predicted") or [])]
        if order == "boundary":
            sel.sort(key=lambda it: (it["_bnd"], item_key(it)))
        elif order == "unlabelled":
            sel.sort(key=lambda it: (item_key(it) in labels, it["_bnd"]))
        elif order == "flagged":
            sel.sort(key=lambda it: (not it.get("reasons"), it["_bnd"]))
        elif order == "clean":
            sel.sort(key=lambda it: (bool(it.get("reasons")), it["_bnd"]))
        else:
            import random
            random.shuffle(sel)
        return sel

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _ep(self, path: str, name: str) -> bool:
            """Match an endpoint even under a proxy prefix it forgot to strip."""
            return path == f"/{name}" or path.endswith(f"/{name}")

        def do_GET(self):
            u = urlparse(self.path)
            if u.path.endswith("/") or self._ep(u.path, "index.html"):
                body = INDEX_HTML.replace("__MODES__", json.dumps(
                    {m: {"key": s["key"], "colour": s["colour"]}
                     for m, s in MODES.items()})).replace(
                    "__DEFAULTS__", json.dumps({"order": default_order})).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                # A cached page keeps its old script AND its old form state, which is how
                # a fixed viewer can still look broken after a redeploy.
                self.send_header("Cache-Control", "no-store, must-revalidate")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self._ep(u.path, "api/health"):
                # One curl answers "is the server fine and is it the client?":
                #   curl -s localhost:PORT/api/health
                ex = None
                try:
                    ex = str(media_path(items[0], "composite")) if items else None
                except Exception as exc:
                    ex = f"unresolvable: {type(exc).__name__}"
                return self._json({
                    "items_loaded": len(items), "labelled": len(labels),
                    "flagged": sum(1 for i in items if i.get("reasons")),
                    "targets": sorted({i.get("target") for i in items
                                       if i.get("target")}),
                    "page": page, "default_order": default_order,
                    "first_composite": ex,
                    "first_composite_exists": bool(ex and not ex.startswith("unresolv")
                                                   and Path(ex).is_file()),
                    "sample_item": slim(items[0]) if items else None})
            if self._ep(u.path, "api/items"):
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                order, only, tgt = (q.get("order", "boundary"),
                                    q.get("only", "all"), q.get("target", "all"))
                sel = view(order, only, tgt)
                order_cache["cur"] = sel
                # Logged and returned: an empty list otherwise looks identical to a
                # broken server, and on a remote cluster there is no way to tell.
                st = stats()
                why = None
                if not sel:
                    parts = [f"{len(items)} item(s) loaded"]
                    if tgt not in ("all", None):
                        parts.append(f"but none has target={tgt!r}")
                    if only == "done":
                        parts.append(f"and only {st['labelled']} are labelled")
                    elif only == "todo":
                        parts.append(f"and all {st['labelled']} are already labelled")
                    elif only == "disagree":
                        parts.append(f"and you have corrected {st['disagree']}")
                    why = "; ".join(parts)
                    print(f"[label] EMPTY selection: order={order} only={only} "
                          f"target={tgt} — {why}", flush=True)
                # Only the fields the page shows, and only one page of them. Sending
                # every field of 4000 items was megabytes of JSON for a 12k-item dataset:
                # slow, and a single non-finite float anywhere in it makes json.dumps emit
                # bare NaN, which is not valid JSON and makes the browser's parse throw --
                # a blank page with nothing in the log.
                out = [slim(it) for it in sel[:page]]
                keys = {d["_key"] for d in out}
                return self._json({
                    "items": out,
                    "labels": {k: v for k, v in labels.items() if k in keys},
                    "stats": st, "why": why,
                    "targets": sorted({i.get("target") for i in items
                                       if i.get("target")}),
                })
            if "/media/" in u.path:
                try:
                    tail = unquote(u.path).rsplit("/media/", 1)[1]
                    kind, idx = tail.split("/", 1)
                    it = order_cache.get("cur", items)[int(idx)]
                except Exception:
                    return self.send_error(404)
                try:
                    p = media_path(it, kind)
                except Exception:
                    return self.send_error(404)
                if not p or not Path(p).is_file():
                    return self.send_error(404)
                return dashboard._serve_file_range(self, Path(p), "video/mp4")
            # Logged: an unmatched path is otherwise a silent 404, and under a proxy it
            # is the single most likely thing to go wrong.
            print(f"[label] 404 GET {self.path!r}", flush=True)
            self.send_error(404)

        def do_POST(self):
            u = urlparse(self.path)
            if not self._ep(u.path, "api/label"):
                print(f"[label] 404 POST {self.path!r}", flush=True)
                return self.send_error(404)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self._json({"error": "bad json"}, 400)
            key = req.get("key")
            if not key:
                return self._json({"error": "no key"}, 400)
            truth = req.get("truth")
            with lock:
                if truth == [] and not req.get("accept"):
                    labels.pop(key, None)
                    label = {}
                else:
                    label = {"truth": sorted(truth or []),
                             "predicted": sorted(req.get("predicted") or []),
                             "accepted": bool(req.get("accept")),
                             "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
                    labels[key] = label
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(
                    {"format": "cei_filter_labels", "vocabulary": sorted(MODES),
                     "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "labels": labels}, indent=0))
                tmp.replace(path)
            return self._json({"label": label, "stats": stats()})

    return H


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final_root", nargs="+", default=None,
                   help="roots holding _filter_report.json (default: every "
                        "data/*_cei_final that has one)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--order", default="boundary",
                   choices=["boundary", "unlabelled", "flagged", "clean", "random"],
                   help="initial ordering; 'boundary' puts the most informative items "
                        "first, which is what makes labelling a subset worthwhile")
    p.add_argument("--labels_out", default=None,
                   help="where to write the labels (default: <first root>/"
                        "_filter_labels.json)")
    p.add_argument("--page", type=int, default=400,
                   help="items sent to the browser per request. Small on purpose: the "
                        "page shows one item at a time, and a large payload is slow to "
                        "build and easy to break")
    p.add_argument("--no-open", dest="open", action="store_false")
    apply_config(p, "pipeline.label_review")
    a = p.parse_args()

    roots = ([Path(r) for r in a.final_root] if a.final_root
             else [q.parent for q in sorted(Path("data").glob(
                 "*_cei_final/_filter_report.json"))])
    roots = [r for r in roots if (Path(r) / "_filter_report.json").is_file()]
    if not roots:
        print("FATAL: no _filter_report.json found. Run "
              "scripts/filter_final_data.py first.", file=sys.stderr)
        return 1
    items = load_report(roots)
    if not items:
        print("FATAL: the report holds no items", file=sys.stderr)
        return 1

    out = Path(a.labels_out) if a.labels_out else roots[0] / "_filter_labels.json"
    labels: dict = {}
    if out.is_file():
        try:
            labels = json.loads(out.read_text()).get("labels") or {}
            print(f"[label] resuming from {out} ({len(labels)} already labelled)")
        except Exception as exc:
            print(f"[label] {out}: {type(exc).__name__}: {exc}", file=sys.stderr)

    # The report records its roots as given when the FILTER ran. Running this from a
    # different working directory -- easy on a cluster, where the filter is a job and the
    # viewer is a shell -- leaves every path unresolvable while the item list still looks
    # healthy. Check once, loudly, instead of serving 404s.
    missing, broken = 0, 0
    for it in items[:200]:
        try:
            p_ = media_path(it, "composite")
        except Exception:
            broken += 1          # a report without root fields: not a path problem
            continue
        if not p_ or not Path(p_).is_file():
            missing += 1
    if broken:
        print(f"[label] {broken} of the first {min(200, len(items))} item(s) carry no "
              f"root fields, so their videos cannot be located. Was the report written "
              f"by scripts/filter_final_data.py?", file=sys.stderr)
    if missing:
        ex = media_path(items[0], "composite")
        print(f"[label] WARNING: {missing} of the first {min(200, len(items))} "
              f"composites do not exist at the path recorded in the report.",
              file=sys.stderr)
        print(f"[label]   e.g. {ex}", file=sys.stderr)
        print(f"[label]   The report stores the roots the FILTER was run with. Run this "
              f"from the same working directory, or re-run the filter with absolute "
              f"--final_root.", file=sys.stderr)

    # Reported because it is the failure that gives no symptom: a report written by an
    # older filter can hold bare NaN, which no strict JSON parser accepts.
    n_nf = sum(1 for it in items for v in it.values()
               if isinstance(v, float) and not (v == v))
    if n_nf:
        print(f"[label] {n_nf} non-finite value(s) in the report; sent as null "
              f"(re-run the filter to fix the file itself)")

    per_t: dict = {}
    for it in items:
        per_t[it.get("target")] = per_t.get(it.get("target"), 0) + 1
    print("[label] per target: "
          + ", ".join(f"{k}={v}" for k, v in sorted(per_t.items(), key=lambda x: str(x[0]))))
    n_flag = sum(1 for it in items if it.get("reasons"))
    print(f"[label] {n_flag} flagged, {len(items) - n_flag} clean")

    near = sum(1 for it in items if it["_bnd"] < 1.0)
    print(f"[label] {len(items)} item(s); {near} sit within one scale-unit of a cutoff "
          f"— those are the ones worth labelling first")
    handler = make_handler(items, labels, out, threading.Lock(), a.order, a.page)
    srv = ThreadingHTTPServer((a.host, a.port), handler)
    url = f"http://localhost:{srv.server_address[1]}/"
    print(f"[label] {url}   (labels -> {out})")
    print("[label] NO AUTHENTICATION — use a trusted network or an SSH tunnel")
    if a.open:
        threading.Thread(target=lambda: (time.sleep(0.6), webbrowser.open(url)),
                         daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print(f"\n[label] {len(labels)} label(s) in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
