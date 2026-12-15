"""
**Trajectory visualizer**: animate a *source* and *target* embodiment side by
side through an episode, to inspect a cross-embodiment alignment
(``spaces.cei.align_dataset`` output).

Serves a Three.js page over HTTP (no local display needed). The **source**
(default ``franka_robotiq``) is posed per frame from the original CEI-DROID
episode ``qpos`` (``[7 arm, gripper]``; the Robotiq linkage is solved in mujoco),
and the **target** (default ``franka_leap``) from the aligned episode's 23-DoF
``qpos``. A timeline lets you play / scrub the trajectory.

Run:
    python -m spaces.cei.trajectory_visualizer \
        --source_json data/droid_cei/<EP>/<EP>/<EP>.json \
        --host 0.0.0.0 --port 8003
(``--target_json`` defaults to the same path with ``--in_root`` swapped for
``--out_root``.) SECURITY: 0.0.0.0 has no auth — prefer an SSH tunnel. Needs the
spaces.cei runtime deps + a CUDA GPU.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch

from spaces import layout
from spaces.config import apply_config

from .align_dataset import gripper_joint_qpos
from .embodiments import EMBODIMENTS, embodiment_params
from .mujoco_robot_model import MujocoRobotModel


def _robotiq_ctrl(qpos8: np.ndarray, device: str) -> torch.Tensor:
    """franka_robotiq 13-DoF ctrl per frame: [7 arm, 6 Robotiq linkage joints]."""
    arm = qpos8[:, :7]
    openings = np.linspace(0.0, 1.0, 21)
    g6 = gripper_joint_qpos(openings)  # (21, 6), ~linear in opening
    grip = np.clip(qpos8[:, 7], 0.0, 1.0)
    grip6 = np.stack([np.interp(grip, openings, g6[:, k]) for k in range(6)], axis=1)
    return torch.tensor(np.concatenate([arm, grip6], axis=1), dtype=torch.float32, device=device)


class _RobotTraj:
    """A robot's geometry + per-frame per-link world transforms."""

    def __init__(self, embodiment: str, ctrl: torch.Tensor, device: str,
                 is_visual: bool = True):
        self.embodiment = embodiment
        # VISUAL meshes, not collision. A hand whose collision geometry is primitives
        # rather than meshes loses those links entirely in collision mode: the inspirehand
        # palm's only mesh is inspirehand_hand_base_link_visual_0 in group 2, its eight
        # collision geoms are boxes, and the collision filter drops meshes whose name
        # contains "vis" -- so the palm simply did not render. Measured across the
        # registry, collision mode loses exactly that link on both inspirehand variants and
        # nothing on the other ten, which is why it went unnoticed.
        self.model = MujocoRobotModel(
            **embodiment_params(embodiment, n_surface_points=0, is_visual=is_visual),
            device=device)
        self.links = list(self.model.mesh.keys())
        self._verts, self._faces = {}, {}
        for ln in self.links:
            self._verts[ln] = self.model.mesh[ln]["vertices"].detach().cpu().numpy().astype("<f4").tobytes()
            self._faces[ln] = self.model.mesh[ln]["faces"].detach().cpu().numpy().astype("<u4").tobytes()
        # Batched FK over the whole trajectory -> (T, L, 4, 4) row-major.
        status = self.model.chain.forward_kinematics(ctrl)
        mats = torch.stack([status[ln].get_matrix() for ln in self.links], dim=1)  # (T, L, 4, 4)
        self.T = int(mats.shape[0])
        self.transforms = mats.detach().cpu().numpy().astype("<f4")  # (T, L, 4, 4)
        # End-effector reference link's per-frame transform (root-frame, same
        # as the mesh transforms above so the browser can just apply it to a
        # matrix inside the same group). Empty bytes if the embodiment
        # doesn't declare an ee_link.
        self.ee_link = self.model.ee_link
        if self.ee_link is not None and self.ee_link in status:
            self.ee_transforms = status[self.ee_link].get_matrix().detach() \
                                    .cpu().numpy().astype("<f4")   # (T, 4, 4)
        else:
            self.ee_transforms = None
        # AABB over all frames (world frame) for layout.
        pts = []
        for li, ln in enumerate(self.links):
            v = self.model.mesh[ln]["vertices"].detach().cpu().numpy()
            if not len(v):
                continue
            R = self.transforms[:, li, :3, :3]            # (T,3,3)
            t = self.transforms[:, li, :3, 3]             # (T,3)
            vw = np.einsum("tij,nj->tni", R, v) + t[:, None, :]
            pts.append(vw.reshape(-1, 3))
        self.pts = np.concatenate(pts, 0) if pts else np.zeros((1, 3))


class TrajState:
    def __init__(self, source: str, target: str, src_json: Path, tgt_json: Path,
                 device: str, is_visual: bool = True):
        sdata = json.loads(src_json.read_text())
        tdata = json.loads(tgt_json.read_text())
        q8 = np.asarray([f["qpos"] for f in sdata["frames"]], dtype=np.float64)        # (T,8)
        q23 = np.asarray([f["qpos"] for f in tdata["frames"]], dtype=np.float64)       # (T,23)
        n = min(len(q8), len(q23))
        q8, q23 = q8[:n], q23[:n]
        print(f"[traj] {source}->{target}: {n} frames")

        self.src = _RobotTraj(source, _robotiq_ctrl(q8, device), device,
                              is_visual=is_visual)
        self.tgt = _RobotTraj(target,
                              torch.tensor(q23, dtype=torch.float32, device=device),
                              device, is_visual=is_visual)
        self.T = min(self.src.T, self.tgt.T)
        self.gripper = np.clip(q8[:, 7], 0.0, 1.0).astype(float).tolist()

        # Lay the target to the +x side of the source so both are visible.
        s, t = self.src.pts, self.tgt.pts
        self.offset = float(s[:, 0].max() - t[:, 0].min()) + 0.4
        lo = np.minimum(s.min(0), t.min(0) + [self.offset, 0, 0])
        hi = np.maximum(s.max(0), t.max(0) + [self.offset, 0, 0])
        self.center = ((lo + hi) / 2).tolist()
        self.radius = float(np.linalg.norm(hi - lo) * 0.5)

    def robot(self, which: str) -> _RobotTraj:
        return self.src if which == "src" else self.tgt


INDEX_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>CEI trajectory</title>
<style>
 html,body{margin:0;height:100%;overflow:hidden;font-family:sans-serif;background:#111;color:#eee}
 #wrap{display:flex;flex-direction:column;height:100vh;width:100vw}
 #top{flex:1 1 0;min-height:0;display:flex}
 #gl{flex:1 1 0;min-width:0;height:100%;display:block}
 #panel{flex:0 0 240px;width:240px;padding:10px;box-sizing:border-box;background:#1c1c1c;overflow-y:auto;font-size:13px}
 #bar{flex:0 0 auto;padding:8px 12px;background:#181818;display:flex;align-items:center;gap:10px}
 #bar input[type=range]{flex:1} button{padding:6px 12px;cursor:pointer}
 .sw{display:inline-block;width:11px;height:11px;vertical-align:middle;margin-right:4px}
 label{display:block;margin:5px 0}
</style></head>
<body>
<div id="wrap">
 <div id="top">
  <canvas id="gl"></canvas>
  <div id="panel">
   <h3>Trajectory</h3>
   <div><span class="sw" style="background:#5b8ff9"></span><span id="srcName">source</span></div>
   <div><span class="sw" style="background:#f6975a"></span><span id="tgtName">target</span></div>
   <label><input type="checkbox" id="showSrc" checked> show source</label>
   <label><input type="checkbox" id="showTgt" checked> show target</label>
   <label><input type="checkbox" id="showEE" checked> show EE pose (coord axes)</label>
   <label>EE axis size <input id="eeSize" type="range" min="0.02" max="0.5" step="0.01" value="0.15" style="width:120px"></label>
   <label>opacity <input id="op" type="range" min="0.1" max="1" step="0.05" value="1"></label>
   <div id="status" style="white-space:pre-wrap;color:#9f9;margin-top:8px"></div>
  </div>
 </div>
 <div id="bar">
  <button id="play">▶ Play</button>
  <input id="seek" type="range" min="0" max="0" value="0" step="1">
  <span id="frameLbl">0</span>
  <label style="margin:0">fps <input id="fps" type="range" min="1" max="60" step="1" value="20" style="width:80px"></label>
 </div>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
let meta, renderer, scene, camera, controls;
let groups={src:null,tgt:null}, robots={src:null,tgt:null};
let eeAxes={src:null,tgt:null}, eeTF={src:null,tgt:null};
let eeSize=0.15;
let frame=0, playing=false, lastT=0, fps=20;
const $=id=>document.getElementById(id);
const MAT={src:0x5b8ff9, tgt:0xf6975a};

async function init(){
  meta=await (await fetch('./meta')).json();
  $('srcName').textContent='source: '+meta.src.embodiment;
  $('tgtName').textContent='target: '+meta.tgt.embodiment;
  const canvas=$('gl');
  renderer=new THREE.WebGLRenderer({canvas,antialias:true}); renderer.setClearColor(0x111111,1);
  scene=new THREE.Scene();
  camera=new THREE.PerspectiveCamera(50, 1, 0.001, 100); camera.up.set(0,0,1);
  const c=meta.center, r=Math.max(meta.radius,0.2);
  camera.position.set(c[0]+r*1.5, c[1]+r*1.8, c[2]+r*1.2);
  controls=new THREE.OrbitControls(camera, renderer.domElement);
  controls.target.set(c[0],c[1],c[2]); controls.update();
  scene.add(new THREE.AmbientLight(0xffffff,0.85));
  const d=new THREE.DirectionalLight(0xffffff,0.5); d.position.set(1,1,2); scene.add(d);
  camera.add(new THREE.DirectionalLight(0xffffff,0.4)); scene.add(camera);
  // ground grid
  const grid=new THREE.GridHelper(2,20,0x444444,0x222222); grid.rotation.x=Math.PI/2;
  grid.position.set(c[0],c[1],0); scene.add(grid);

  for(const w of ['src','tgt']) await buildRobot(w);
  for(const w of ['src','tgt']) await buildEE(w);
  groups.tgt.position.x = meta.offset;       // separate target to the +x side

  $('seek').max=meta.T-1; $('seek').oninput=e=>{frame=+e.target.value;applyFrame();};
  $('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'❚❚ Pause':'▶ Play';lastT=performance.now();};
  $('fps').oninput=e=>fps=+e.target.value;
  $('showSrc').onchange=e=>groups.src.visible=e.target.checked;
  $('showTgt').onchange=e=>groups.tgt.visible=e.target.checked;
  $('showEE').onchange=e=>{for(const w of ['src','tgt'])if(eeAxes[w])eeAxes[w].visible=e.target.checked;};
  $('eeSize').oninput=e=>{eeSize=+e.target.value;applyFrame();};
  $('op').oninput=e=>{for(const w of ['src','tgt'])groups[w].traverse(o=>{if(o.material)o.material.opacity=+e.target.value;});};
  resize(); window.addEventListener('resize',resize);
  applyFrame(); animate();
}
function m4(a,o){const m=new THREE.Matrix4();
  m.set(a[o],a[o+1],a[o+2],a[o+3],a[o+4],a[o+5],a[o+6],a[o+7],
        a[o+8],a[o+9],a[o+10],a[o+11],a[o+12],a[o+13],a[o+14],a[o+15]);return m;}
async function buildRobot(w){
  const idx=await (await fetch('./mesh_index/'+w)).json();
  const tf=new Float32Array(await (await fetch('./transforms/'+w)).arrayBuffer());
  const L=idx.links.length;
  const mat=new THREE.MeshPhongMaterial({color:MAT[w],transparent:true,opacity:1,side:THREE.DoubleSide});
  const g=new THREE.Group(); scene.add(g);
  const meshes=[];
  for(let i=0;i<L;i++){
    const name=idx.links[i].name;
    const vb=await (await fetch('./mesh_verts/'+w+'/'+name)).arrayBuffer();
    const fb=await (await fetch('./mesh_faces/'+w+'/'+name)).arrayBuffer();
    const geo=new THREE.BufferGeometry();
    geo.setAttribute('position',new THREE.BufferAttribute(new Float32Array(vb),3));
    geo.setIndex(new THREE.BufferAttribute(new Uint32Array(fb),1)); geo.computeVertexNormals();
    const mesh=new THREE.Mesh(geo,mat); mesh.matrixAutoUpdate=false; g.add(mesh); meshes.push(mesh);
  }
  groups[w]=g; robots[w]={L, tf, meshes, T:idx.T};
}
async function buildEE(w){
  const info = w==='src' ? meta.src : meta.tgt;
  if(!info.ee_link) return;
  const buf = await (await fetch('./ee_transforms/'+w)).arrayBuffer();
  if(!buf.byteLength) return;
  const tf = new Float32Array(buf);
  const ax = new THREE.AxesHelper(1);
  ax.material.linewidth = 3;    // most GPUs cap this at 1 but harmless
  ax.matrixAutoUpdate = false;
  groups[w].add(ax);
  eeAxes[w] = ax;
  eeTF[w] = tf;                 // (T*16,) row-major
}
function applyFrame(){
  for(const w of ['src','tgt']){
    const R=robots[w]; if(!R) continue; const f=Math.min(frame,R.T-1);
    const base=f*R.L*16;
    for(let i=0;i<R.L;i++) R.meshes[i].matrix.copy(m4(R.tf, base+i*16));
    // Update EE axes for this side (same root frame as meshes).
    if(eeAxes[w] && eeTF[w]){
      const T = meta.T;
      const off = Math.min(frame, T-1) * 16;
      // AxesHelper is drawn from the origin along +x,+y,+z with unit length.
      // Apply the ee_link transform, then scale to eeSize via the object's scale.
      const local = m4(eeTF[w], off);
      eeAxes[w].matrix.copy(local).scale(new THREE.Vector3(eeSize,eeSize,eeSize));
    }
  }
  $('seek').value=frame; $('frameLbl').textContent=frame+' / '+(meta.T-1);
  $('status').textContent='frame '+frame+'\ngripper opening: '+(meta.gripper[frame]??0).toFixed(3);
}
function animate(t){requestAnimationFrame(animate);
  if(playing && t-lastT>=1000/fps){frame=(frame+1)%meta.T;lastT=t;applyFrame();}
  controls.update(); renderer.render(scene,camera);}
function resize(){const c=renderer.domElement;renderer.setSize(c.clientWidth,c.clientHeight,false);
  camera.aspect=c.clientWidth/c.clientHeight;camera.updateProjectionMatrix();}
init();
</script></body></html>
"""


def make_handler(state: TrajState):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                return self._send(200, "text/html; charset=utf-8", INDEX_HTML.encode())
            if path == "/meta":
                meta = {
                    "T": state.T, "center": state.center, "radius": state.radius,
                    "offset": state.offset, "gripper": state.gripper,
                    "src": {"embodiment": state.src.embodiment, "links": state.src.links,
                            "ee_link": state.src.ee_link},
                    "tgt": {"embodiment": state.tgt.embodiment, "links": state.tgt.links,
                            "ee_link": state.tgt.ee_link},
                }
                return self._send(200, "application/json", json.dumps(meta).encode())
            parts = path.strip("/").split("/")
            if parts[0] == "mesh_index" and len(parts) == 2:
                r = state.robot(parts[1])
                idx = {"T": state.T, "links": [{"name": ln} for ln in r.links]}
                return self._send(200, "application/json", json.dumps(idx).encode())
            if parts[0] == "transforms" and len(parts) == 2:
                r = state.robot(parts[1])
                return self._send(200, "application/octet-stream",
                                  r.transforms[: state.T].tobytes())
            if parts[0] == "ee_transforms" and len(parts) == 2:
                r = state.robot(parts[1])
                body = r.ee_transforms[: state.T].tobytes() if r.ee_transforms is not None else b""
                return self._send(200, "application/octet-stream", body)
            if parts[0] == "mesh_verts" and len(parts) == 3:
                return self._send(200, "application/octet-stream", state.robot(parts[1])._verts.get(parts[2], b""))
            if parts[0] == "mesh_faces" and len(parts) == 3:
                return self._send(200, "application/octet-stream", state.robot(parts[1])._faces.get(parts[2], b""))
            return self._send(404, "text/plain", b"not found")

    return H


def main() -> int:
    p = argparse.ArgumentParser(description="Animate source + target embodiments through an episode.")
    p.add_argument("--source_json", required=True, help="Original CEI-DROID episode JSON (source).")
    p.add_argument("--target_json", help="Aligned episode JSON (target); default: source_json with --in_root->--out_root.")
    p.add_argument("--source", default="franka_robotiq", choices=sorted(EMBODIMENTS))
    p.add_argument("--target", default="franka_leap", choices=sorted(EMBODIMENTS))
    p.add_argument("--in_root", default="data/droid_cei")
    p.add_argument("--out_root", default=None,
                   help="Aligned dataset root. Default: data/droid_cei_intermediate "
                        "(matches spaces.cei.align_dataset / the streaming orchestrator).")
    p.add_argument("--is_visual", action=argparse.BooleanOptionalAction, default=True,

                   help="Load VISUAL meshes (MuJoCo geom group != 3) — the default, "

                        "because a hand whose collision geometry is primitives rather "

                        "than meshes loses those links entirely otherwise (the "

                        "inspirehand palm is one). --no-is_visual shows collision "

                        "geometry instead.")

    p.add_argument("--device", default="cuda")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8003)
    apply_config(p, "cei.trajectory_visualizer")
    args = p.parse_args()

    src_json = Path(args.source_json)
    out_root = args.out_root or layout.DEFAULT_INTERMEDIATE_ROOT
    if args.target_json:
        tgt_json = Path(args.target_json)
    else:
        # Aligned artifacts are keyed by TARGET embodiment (a trajectory belongs to
        # the target robot, unlike the masks/inpaint beside it). Resolve through
        # layout so a legacy target-less pair is migrated rather than missed.
        rel = src_json.resolve().relative_to(Path(args.in_root).resolve())
        tgt_json = layout.resolve_aligned_json(out_root, rel.parent, rel.stem,
                                               args.target)
    if not tgt_json.is_file():
        raise SystemExit(f"aligned episode JSON not found for target "
                         f"{args.target!r}: {tgt_json}\n"
                         f"(run: python -m spaces.cei.align_dataset --in_root "
                         f"{args.in_root} --target {args.target}; or pass --target_json)")

    state = TrajState(args.source, args.target, src_json, tgt_json, args.device, is_visual=args.is_visual)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"\n[traj] serving trajectory viewer at http://{args.host}:{args.port}/  "
          f"({state.T} frames, {args.source} -> {args.target})")
    if args.host == "0.0.0.0":
        print(f"[traj] NOTE: no auth; prefer an SSH tunnel: ssh -L {args.port}:localhost:{args.port} <user>@<server>")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[traj] shutting down.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
