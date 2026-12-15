#!/usr/bin/env python3
"""Browse the FINAL deliverables to find failure modes before filtering.

    python -m spaces.pipeline.final_review --port 8010
    python -m spaces.pipeline.final_review --final_root data/droid_cei_final
    ssh -L 8010:localhost:8010 <user>@<server>     # then open http://localhost:8010/

The deliverable per (target, episode, camera) is one composite mp4 -- the retargeted
robot over the inpainted scene -- and there are ~240k of them per dataset. Judging
them means LOOKING at them, so this is built for survey speed rather than
completeness:

* a CONTACT SHEET of composites, autoplaying muted and looping, so a dozen failures
  announce themselves at a glance. Videos are lazy: a tile fetches nothing until it
  scrolls into view, and stops when it leaves.
* RANDOM SAMPLING by default (``--seed``). Walking 240k items in directory order
  surveys one lab on one afternoon; sampling surveys the dataset.
* a COMPARE view per item -- source | inpainted | robot-only | composite -- because
  that is what distinguishes the causes. A robot in the wrong place is an extrinsic
  problem; a robot that is there twice is a masking problem; a robot at the wrong
  brightness is the relight; a plausible robot in a plausible place with a broken
  hand is the retargeting.
* the numbers that predict trouble, next to the video: the fitted extrinsic's
  ``iou_final``, the frame count, and the composite's size on disk. A near-zero-byte
  mp4 or a very low IoU is a failure you can find without watching anything.
* TAGGING. Press a number key to label what you are looking at; tags are appended to
  ``<final_root>/_review_tags.json``. The point is that the filter script this
  informs can then be driven by the labels rather than by recollection.

Nothing here transcodes or re-encodes: the mp4s are served straight off disk with
HTTP range support, so the browser scrubs without downloading. No ffmpeg, no GPU.

Security: binds 0.0.0.0 with NO authentication, like the other web tools here. Use a
trusted network or the SSH tunnel above.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from spaces import layout
from spaces.config import apply_config
from spaces.pipeline.dashboard import _serve_file_range

_REPO_ROOT = Path(__file__).resolve().parents[3]
CAMERAS = ("ext1", "ext2")


# ── catalogue ────────────────────────────────────────────────────────────────
class Catalogue:
    """Every (dataset, target, episode, camera) deliverable, with its side files.

    Built concurrently and cached on disk: on a network mount this is tens of
    thousands of stats, which is minutes serially and seconds threaded -- and the set
    of deliverables only changes when the pipeline writes more.
    """

    def __init__(self, final_roots: list[Path], workers: int = 64,
                 use_cache: bool = True, skip_iou: bool = False):
        self.roots = final_roots
        self.workers = workers
        self.use_cache = use_cache
        self.skip_iou = skip_iou
        self.items: list[dict] = []
        self.built_at = 0.0

    def _cache_path(self, root: Path) -> Path:
        return root / "_review_catalogue.json"

    def build(self) -> None:
        items: list[dict] = []
        for root in self.roots:
            if not root.is_dir():
                print(f"[review] {root} is not a directory — skipped", file=sys.stderr)
                continue
            cached = self._load_cache(root)
            if cached is not None:
                items.extend(cached)
                print(f"[review] {root.name}: {len(cached)} item(s) (cached)", flush=True)
                continue
            got = self._scan(root)
            items.extend(got)
            self._save_cache(root, got)
            print(f"[review] {root.name}: {len(got)} item(s)", flush=True)
        self.items = items
        self.built_at = time.time()

    def _load_cache(self, root: Path):
        if not self.use_cache:
            return None
        p = self._cache_path(root)
        try:
            blob = json.loads(p.read_text())
            if blob.get("format") == "cei_review_catalogue":
                return blob["items"]
        except Exception:
            return None
        return None

    def _save_cache(self, root: Path, items: list) -> None:
        if not self.use_cache:
            return
        try:
            p = self._cache_path(root)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps({"format": "cei_review_catalogue",
                                       "items": items,
                                       "updated": time.strftime("%Y-%m-%d %H:%M:%S")}))
            tmp.replace(p)
        except Exception as exc:
            print(f"[review] could not cache {root}: {exc}", file=sys.stderr)

    def _scan(self, final_root: Path) -> list[dict]:
        """Deliverables under one final root, probed on a pool.

        Every phase reports as it goes. The first version printed nothing until a whole
        root finished, which on a 240k-item dataset is indistinguishable from a hang.
        """
        dataset = final_root.name.replace("_cei_final", "")
        inter = Path(str(final_root).replace("_cei_final", "_cei_intermediate"))
        cei = Path(str(final_root).replace("_cei_final", "_cei"))
        t0 = time.monotonic()

        def note(msg: str) -> None:
            print(f"[review] {dataset}: {msg}   [{time.monotonic() - t0:.1f}s]",
                  flush=True)

        try:
            targets = sorted(q.name for q in final_root.iterdir() if q.is_dir()
                             and not q.name.startswith("_"))
        except OSError:
            return []
        note(f"{len(targets)} target(s): {', '.join(targets)}")

        items: list[dict] = []
        with cf.ThreadPoolExecutor(max_workers=self.workers) as pool:
            def eps_of(tgt: str):
                try:
                    return tgt, sorted(q.name for q in (final_root / tgt).iterdir()
                                       if q.is_dir())
                except OSError:
                    return tgt, []
            per_target = dict(pool.map(eps_of, targets))
            n_eps = sum(len(v) for v in per_target.values())
            note(f"{n_eps} (target, episode) pair(s)")

            def inner_of(arg):
                tgt, ep = arg
                try:
                    for q in sorted((final_root / tgt / ep).iterdir()):
                        if q.is_dir():
                            return tgt, ep, q.name
                except OSError:
                    pass
                return tgt, ep, None
            flat = [(t, e) for t, eps in per_target.items() for e in eps]
            triples = [x for x in pool.map(inner_of, flat) if x[2]]
            note(f"{len(triples)} episode dir(s) resolved")

            def probe(arg):
                tgt, ep, inner = arg
                out = []
                base = final_root / tgt / ep / inner
                for cam in CAMERAS:
                    try:
                        size = (base / f"{cam}.mp4").stat().st_size
                    except OSError:
                        continue
                    out.append({
                        "dataset": dataset, "target": tgt, "ep": ep, "inner": inner,
                        "camera": cam, "bytes": size,
                        "final_root": str(final_root), "inter_root": str(inter),
                        "cei_root": str(cei),
                    })
                return out
            for got in pool.map(probe, triples):
                items.extend(got)
            note(f"{len(items)} deliverable mp4(s) found")

            # ── frame counts: ONE file for the whole dataset ─────────────────
            # NOT by reading each episode JSON. Those are ~430 KB each, so doing it
            # per item was ~96 GB of reads for a 6-target dataset -- the reason a
            # first run looked hung. The orchestrator already caches exactly this.
            frames: dict = {}
            fc = cei / "cei_frame_counts.json"
            try:
                # -1 is build_cei_frame_counts' "could not measure" sentinel; keep it
                # out rather than displaying "-1 frames".
                frames = {k: int(v) for k, v in
                          json.loads(fc.read_text()).get("frames", {}).items()
                          if int(v) > 0}
                note(f"frame counts from {fc.name} ({len(frames)} episode(s))")
            except Exception:
                # No cache (a tree produced before prep wrote one). Fall back to a
                # 4 KB PREFIX of each episode JSON: num_frames sits at byte ~109, so
                # this reads 0.9% of the file, once per EPISODE rather than per item.
                first: dict = {}
                for it in items:
                    first.setdefault(f"{it['ep']}/{it['inner']}", it)

                def head_frames(kv):
                    key, it = kv
                    j = (Path(it["final_root"]) / it["target"] / it["ep"]
                         / it["inner"] / f"{it['inner']}.json")
                    try:
                        with open(j, "rb") as fh:
                            m = re.search(rb'"num_frames"\s*:\s*(\d+)', fh.read(4096))
                        return key, (int(m.group(1)) if m else None)
                    except Exception:
                        return key, None
                note(f"no {fc.name}; reading a 4 KB prefix of "
                     f"{len(first)} episode JSON(s) instead")
                for key, n in pool.map(head_frames, first.items()):
                    if n:
                        frames[key] = n

            # ── extrinsic IoU: once per (episode, camera), not per item ──────
            # The extrinsic is a property of the recording, so all six targets share
            # it; reading it per item re-read the same file six times.
            ep_cams = sorted({(i["ep"], i["inner"], i["camera"]) for i in items})

            def iou_of(k):
                ep, inner, cam = k
                p = layout.extrinsic_json(inter, Path(ep) / inner, cam)
                try:
                    return k, (json.loads(p.read_text()).get("fit_stats")
                               or {}).get("iou_final")
                except Exception:
                    return k, None
            ious = {}
            if not self.skip_iou:
                for k, v in pool.map(iou_of, ep_cams):
                    ious[k] = v
                got = sum(1 for v in ious.values() if v is not None)
                note(f"extrinsic IoU for {got} of {len(ep_cams)} (episode, camera) "
                     f"(a blank one used the dataset-wide pose)")

        for it in items:
            it["num_frames"] = frames.get(f"{it['ep']}/{it['inner']}")
            it["iou"] = ious.get((it["ep"], it["inner"], it["camera"]))
            # task_instruction is NOT loaded here: it lives at the end of a ~430 KB
            # JSON, so fetching it for every item is what made this unusable. The
            # detail view asks for one episode's metadata on demand instead.
        return items

# ── media resolution ─────────────────────────────────────────────────────────
def media_path(it: dict, kind: str) -> "Path | None":
    """Where each comparison video lives for one catalogue item."""
    inter = Path(it["inter_root"])
    rel = Path(it["ep"]) / it["inner"]
    if kind == "composite":
        return (Path(it["final_root"]) / it["target"] / it["ep"] / it["inner"]
                / f"{it['camera']}.mp4")
    if kind == "source":
        return Path(it["cei_root"]) / rel / f"{it['camera']}.mp4"
    if kind == "inpainted":
        return layout.inpaint_mp4(inter, rel, it["camera"])
    if kind == "robot":
        d = layout.render_dir(inter, rel, it["target"], it["camera"])
        hit = sorted(d.glob("videos/*deform_robot.mp4"))
        return hit[0] if hit else None
    return None


INDEX_HTML = r"""<!doctype html><meta charset=utf-8>
<title>CEI final review</title>
<style>
 :root{--bg:#14161a;--fg:#e8eaed;--dim:#9aa0a6;--card:#1e2126;--line:#2c3036;--hi:#8ab4f8}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.45 -apple-system,Segoe UI,Roboto,sans-serif}
 header{position:sticky;top:0;z-index:9;background:#0f1115;border-bottom:1px solid var(--line);
        padding:8px 12px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
 select,input,button{background:var(--card);color:var(--fg);border:1px solid var(--line);
        border-radius:5px;padding:4px 7px;font:inherit}
 button{cursor:pointer} button:hover{border-color:var(--hi)}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(var(--w,300px),1fr));gap:8px;padding:10px}
 .card{background:var(--card);border:1px solid var(--line);border-radius:7px;overflow:hidden;position:relative}
 .card.tagged{outline:2px solid #f9ab00}
 .card video,.card .ph{width:100%;aspect-ratio:4/3;background:#000;display:block;object-fit:contain}
 .meta{padding:5px 7px;font-size:11px;color:var(--dim);display:flex;justify-content:space-between;gap:6px}
 .meta b{color:var(--fg);font-weight:600}
 .warn{color:#f28b82} .ok{color:#81c995}
 .tags{position:absolute;top:4px;left:4px;font-size:10px;background:#f9ab00;color:#000;
       border-radius:3px;padding:1px 5px;font-weight:700}
 #detail{position:fixed;inset:0;background:#000c;display:none;z-index:20;overflow:auto;padding:12px}
 #detail.on{display:block}
 .quad{display:grid;grid-template-columns:1fr 1fr;gap:8px;max-width:1500px;margin:0 auto}
 .quad figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:7px;overflow:hidden}
 .quad figcaption{padding:4px 8px;font-size:11px;color:var(--dim)}
 .quad video{width:100%;aspect-ratio:4/3;background:#000;display:block}
 .bar{max-width:1500px;margin:0 auto 8px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
 code{background:#0f1115;padding:1px 5px;border-radius:3px;font-size:11px}
 .hint{color:var(--dim);font-size:11px}
</style>
<header>
  <b>CEI final review</b>
  <select id=ds></select><select id=tg></select><select id=cam></select>
  <select id=sort>
    <option value=random>random</option>
    <option value=iou>lowest IoU first</option>
    <option value=bytes>smallest file first</option>
    <option value=frames>most frames first</option>
  </select>
  <input id=q placeholder="episode contains…" size=16>
  <label class=hint>size <input id=w type=range min=180 max=560 value=300 style=vertical-align:middle></label>
  <button id=reload>reload</button>
  <span id=stat class=hint></span>
  <span class=hint>· click a tile to compare · 1-9 tags the hovered/open tile · 0 clears</span>
</header>
<div class=grid id=grid></div>
<div id=detail><div class=bar>
  <button id=close>× close</button><span id=dtitle></span><span id=dmeta class=hint></span>
</div><div class=quad id=quad></div></div>
<script>
const TAGS={1:'robot misplaced',2:'robot ghost/double',3:'brightness wrong',4:'bad hand pose',
            5:'background artifact',6:'robot missing',7:'truncated/short',8:'other',9:'GOOD'};
let ITEMS=[],VIEW=[],TAGGED={},HOVER=null,OPEN=null;
const $=id=>document.getElementById(id);
const key=i=>`${i.dataset}|${i.target}|${i.ep}|${i.camera}`;
const num=(v,d=3)=>v==null?'–':(+v).toFixed(d);
const mb=b=>b==null?'–':(b/1048576).toFixed(1)+'MB';

function fillSelects(){
  const uniq=(f)=>[...new Set(ITEMS.map(f))].sort();
  const opt=(el,vals,label)=>{el.innerHTML=`<option value="">${label} (all)</option>`+
     vals.map(v=>`<option>${v}</option>`).join('')};
  opt($('ds'),uniq(i=>i.dataset),'dataset'); opt($('tg'),uniq(i=>i.target),'target');
  opt($('cam'),uniq(i=>i.camera),'camera');
}
function apply(){
  const ds=$('ds').value,tg=$('tg').value,cm=$('cam').value,q=$('q').value.toLowerCase();
  VIEW=ITEMS.filter(i=>(!ds||i.dataset==ds)&&(!tg||i.target==tg)&&(!cm||i.camera==cm)
                     &&(!q||i.ep.toLowerCase().includes(q)));
  const s=$('sort').value;
  if(s=='random'){for(let k=VIEW.length-1;k>0;k--){const j=Math.random()*(k+1)|0;[VIEW[k],VIEW[j]]=[VIEW[j],VIEW[k]]}}
  else if(s=='iou')VIEW.sort((a,b)=>(a.iou==null?9:a.iou)-(b.iou==null?9:b.iou));
  else if(s=='bytes')VIEW.sort((a,b)=>(a.bytes||0)-(b.bytes||0));
  else if(s=='frames')VIEW.sort((a,b)=>(b.num_frames||0)-(a.num_frames||0));
  VIEW=VIEW.slice(0,600);
  $('stat').textContent=`${VIEW.length} shown / ${ITEMS.length} total · ${Object.keys(TAGGED).length} tagged`;
  render();
}
function render(){
  const g=$('grid'); g.innerHTML='';
  for(const i of VIEW){
    const k=key(i), t=TAGGED[k];
    const c=document.createElement('div'); c.className='card'+(t?' tagged':'');
    const lowIou=i.iou!=null&&i.iou<0.4, tiny=(i.bytes||0)<50000;
    c.innerHTML=`${t?`<span class=tags>${t}</span>`:''}
      <div class=ph data-src="/media/composite?${new URLSearchParams(i).toString()}"></div>
      <div class=meta><span><b>${i.target}</b> ${i.camera}</span>
        <span class="${lowIou?'warn':''}">IoU ${num(i.iou,2)}</span>
        <span class="${tiny?'warn':''}">${mb(i.bytes)}</span></div>
      <div class=meta><span title="${i.ep}">${i.ep.slice(0,26)}</span><span>${i.num_frames??'–'}f</span></div>`;
    c.onmouseenter=()=>HOVER=k; c.onmouseleave=()=>{if(HOVER==k)HOVER=null};
    c.onclick=()=>openDetail(i);
    g.appendChild(c); OBS.observe(c);
    c._item=i;
  }
}
// Lazy: a tile fetches nothing until visible, and is torn down when it leaves, so a
// 600-tile page does not open 600 connections.
const OBS=new IntersectionObserver(es=>{for(const e of es){
  const c=e.target, ph=c.querySelector('.ph'), v=c.querySelector('video');
  if(e.isIntersecting&&ph){const el=document.createElement('video');
    el.src=ph.dataset.src; el.muted=true; el.loop=true; el.autoplay=true;
    el.playsInline=true; el.preload='metadata'; ph.replaceWith(el);}
  else if(!e.isIntersecting&&v){const ph2=document.createElement('div');
    ph2.className='ph'; ph2.dataset.src=v.src; v.replaceWith(ph2);}
}},{rootMargin:'250px'});

function openDetail(i){
  OPEN=key(i); $('detail').classList.add('on');
  $('dtitle').innerHTML=`<code>${i.dataset}</code> <b>${i.target}</b> <code>${i.ep}</code> ${i.camera}`;
  $('dmeta').textContent=`IoU ${num(i.iou,3)} · ${i.num_frames??'?'} frames · ${mb(i.bytes)}`;
  // task_instruction is fetched per episode, not held in the catalogue.
  fetch('/api/meta?'+new URLSearchParams(i).toString()).then(r=>r.json()).then(m=>{
    if(m&&m.task_instruction) $('dmeta').textContent+=
      ` · ${m.task_instruction_kind||''}: ${m.task_instruction.slice(0,110)}`;
  }).catch(()=>{});
  const qs=new URLSearchParams(i).toString();
  $('quad').innerHTML=['source','inpainted','robot','composite'].map(kind=>
    `<figure><video src="/media/${kind}?${qs}" controls muted loop autoplay playsinline></video>
     <figcaption>${kind}</figcaption></figure>`).join('');
}
$('close').onclick=()=>{$('detail').classList.remove('on');$('quad').innerHTML='';OPEN=null};
document.onkeydown=e=>{
  if(e.key=='Escape')return $('close').onclick();
  if(!/^[0-9]$/.test(e.key))return;
  const k=OPEN||HOVER; if(!k)return;
  const label=e.key=='0'?null:TAGS[e.key];
  if(label)TAGGED[k]=label; else delete TAGGED[k];
  fetch('/api/tag',{method:'POST',body:JSON.stringify({key:k,tag:label})});
  apply();
};
$('reload').onclick=()=>load(true);
for(const id of ['ds','tg','cam','sort'])$(id).onchange=apply;
$('q').oninput=apply;
$('w').oninput=e=>document.documentElement.style.setProperty('--w',e.target.value+'px');
async function load(rescan){
  $('stat').textContent='loading…';
  const r=await(await fetch('/api/items'+(rescan?'?rescan=1':''))).json();
  ITEMS=r.items; TAGGED=r.tags||{}; fillSelects(); apply();
}
load(false);
</script>
"""


def make_handler(cat: Catalogue, tags_path: Path, tags: dict, lock: threading.Lock):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):        # keep the console for our own output
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                body = INDEX_HTML.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if u.path == "/api/items":
                if parse_qs(u.query).get("rescan"):
                    cat.use_cache = False
                    cat.build()
                    cat.use_cache = True
                with lock:
                    return self._json({"items": cat.items, "tags": dict(tags)})
            if u.path == "/api/meta":
                # One episode's metadata, on demand. Deliberately not in the
                # catalogue: task_instruction sits at the end of a ~430 KB JSON, and
                # reading that per item is what made the first version look hung.
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                j = (Path(q.get("final_root", "")) / q.get("target", "")
                     / q.get("ep", "") / q.get("inner", "")
                     / f"{q.get('inner', '')}.json")
                try:
                    blob = json.loads(j.read_text())
                except Exception as exc:
                    return self._json({"error": f"{type(exc).__name__}: {exc}"}, 404)
                return self._json({k: blob.get(k) for k in
                                   ("task_instruction", "task_instruction_kind",
                                    "num_frames", "fps", "target_embodiment",
                                    "source_embodiment", "alignment")})
            if u.path.startswith("/media/"):
                kind = u.path[len("/media/"):]
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                p = media_path(q, kind)
                if p is None or not Path(p).is_file():
                    return self._json({"error": f"no {kind} for this item"}, 404)
                return _serve_file_range(self, Path(p), "video/mp4")
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            u = urlparse(self.path)
            if u.path != "/api/tag":
                return self._json({"error": "not found"}, 404)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self._json({"error": "bad json"}, 400)
            k, tag = body.get("key"), body.get("tag")
            if not k:
                return self._json({"error": "no key"}, 400)
            with lock:
                if tag:
                    tags[k] = tag
                else:
                    tags.pop(k, None)
                # Persisted on every change: a review session is long and the whole
                # point is that the filter script can be driven by these labels, so
                # losing them to a closed laptop would waste the review.
                try:
                    tmp = tags_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps({"format": "cei_review_tags",
                                               "tags": tags}, indent=1))
                    tmp.replace(tags_path)
                except Exception as exc:
                    print(f"[review] could not save tags: {exc}", file=sys.stderr)
            return self._json({"ok": True, "n": len(tags)})
    return H


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final_root", nargs="+", default=None,
                   help="deliverable roots (default: every data/*_cei_final present)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--skip_iou", action="store_true",
                   help="skip reading the per-episode extrinsic IoU. That is one small "
                        "read per (episode, camera) -- tens of thousands on a big "
                        "dataset -- so this is the fastest possible first look.")
    p.add_argument("--no_cache", action="store_true",
                   help="rescan instead of using <final_root>/_review_catalogue.json")
    p.add_argument("--seed", type=int, default=0, help="sampling seed (0 = time-based)")
    apply_config(p, "pipeline.final_review")
    a = p.parse_args()

    roots = ([Path(r) for r in a.final_root] if a.final_root
             else sorted(Path("data").glob("*_cei_final")))
    if not roots:
        print("FATAL: no *_cei_final roots found; pass --final_root", file=sys.stderr)
        return 1
    random.seed(a.seed or None)

    cat = Catalogue(roots, workers=a.workers, use_cache=not a.no_cache,
                    skip_iou=a.skip_iou)
    cat.build()
    if not cat.items:
        print("FATAL: no deliverables found under " + ", ".join(map(str, roots)),
              file=sys.stderr)
        return 1

    tags_path = roots[0] / "_review_tags.json"
    tags: dict = {}
    try:
        tags = json.loads(tags_path.read_text()).get("tags", {})
    except Exception:
        pass
    lock = threading.Lock()

    n_low = sum(1 for i in cat.items if (i.get("iou") or 1) < 0.4)
    n_tiny = sum(1 for i in cat.items if (i.get("bytes") or 0) < 50_000)
    print(f"[review] {len(cat.items)} deliverable(s); {n_low} with IoU<0.4, "
          f"{n_tiny} under 50 KB, {len(tags)} already tagged")
    srv = ThreadingHTTPServer((a.host, a.port),
                              make_handler(cat, tags_path, tags, lock))
    print(f"[review] serving http://{a.host}:{a.port}/   (tags -> {tags_path})")
    print(f"[review] NOTE: no auth; prefer an SSH tunnel: "
          f"ssh -L {a.port}:localhost:{a.port} <user>@<server>")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[review] bye")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
