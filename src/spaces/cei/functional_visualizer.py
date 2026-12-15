"""
**Functional-representation visualizer**: a read-only web viewer that renders an
embodiment's link meshes together with its *functional representation* — the
per-link **contact points** and their **normal directions** (drawn as arrows).

It serves a Three.js page over HTTP (no local display needed). The robot is
built from ``spaces.cei.embodiments`` (URDF or MJCF) and posed by forward
kinematics; the functional representation is read straight from
``MujocoRobotModel.get_contact_candidates()`` (world-frame points + unit
normals), which requires a contact-point JSON at
``configs/cei/<embodiment>/contact_points.json`` (author one with
``spaces.cei.functional_calibration``). With no contacts defined it still shows
the mesh and reports an empty functional representation.

Run:
    python -m spaces.cei.functional_visualizer --embodiment robotiq_2f85 \
        --host 0.0.0.0 --port 8002
then open http://<server-ip>:8002/  (SECURITY: 0.0.0.0 has no auth — prefer an
SSH tunnel). Needs the spaces.cei runtime deps + a CUDA GPU.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
import torch

from spaces.config import apply_config

from .embodiments import EMBODIMENTS, embodiment_params
from .mujoco_robot_model import MujocoRobotModel


class VizState:
    def __init__(self, embodiment: str, device: str = "cuda", is_visual: bool = False):
        self.embodiment = embodiment
        print(f"[viz] building {embodiment} ...")
        self.model = MujocoRobotModel(
            **embodiment_params(embodiment, n_surface_points=0, is_visual=is_visual),
            device=device,
        )
        pose = 0.5 * (self.model.joints_lower + self.model.joints_upper)
        self.model.set_parameters(pose.reshape(1, -1))
        self.links = list(self.model.mesh.keys())

        # Optional per-embodiment DISPLAY rotation (root frame; cosmetic only).
        from .embodiments import view_rotation
        Rv = view_rotation(embodiment)          # (4,4)
        Rv3 = Rv[:3, :3]

        # Per-link geometry (link-local) + FK transforms (link-in-root) at the pose.
        self._verts, self._faces, self._tf = {}, {}, {}
        allv = []
        for ln in self.links:
            v = self.model.mesh[ln]["vertices"]
            f = self.model.mesh[ln]["faces"]
            T = self.model.current_status[ln].get_matrix()[0].detach().cpu().numpy().astype(float)
            T = Rv @ T                          # rotate the whole robot in-view
            self._verts[ln] = v.detach().cpu().numpy().astype("<f4").tobytes()
            self._faces[ln] = f.detach().cpu().numpy().astype("<u4").tobytes()
            self._tf[ln] = T.tolist()
            if v.numel():
                vw = v.detach().cpu().numpy() @ T[:3, :3].T + T[:3, 3]
                allv.append(vw)

        # Functional representation: world-frame points (xyz) + unit normals (dir).
        fr = self.model.get_contact_candidates()  # [1, n_cc, 6]
        fr = fr[0].detach().cpu().numpy() if fr.numel() else np.zeros((0, 6))
        pts = fr[:, :3] @ Rv3.T
        nrm = fr[:, 3:6] @ Rv3.T
        self.points = pts.astype(float).tolist()
        self.normals = nrm.astype(float).tolist()
        if len(self.points):
            allv.append(pts)

        # Penetration spheres: transform link-local points by their (rotated) FK
        # matrix, carry the per-point radius through unchanged.
        pen_pts, pen_radii = [], []
        for ln in self.links:
            pts_l = self.model.mesh[ln]["penetration_keypoints"]
            rad = self.model.mesh[ln]["penetration_radii"]
            if pts_l.numel() == 0:
                continue
            T = Rv @ self.model.current_status[ln].get_matrix()[0].detach().cpu().numpy().astype(float)
            pw = pts_l.detach().cpu().numpy() @ T[:3, :3].T + T[:3, 3]
            pen_pts.append(pw)
            pen_radii.append(rad.detach().cpu().numpy())
        if pen_pts:
            pen_pts_np = np.concatenate(pen_pts, 0)
            pen_radii_np = np.concatenate(pen_radii, 0)
            self.pen_points = pen_pts_np.astype(float).tolist()
            self.pen_radii = pen_radii_np.astype(float).tolist()
            allv.append(pen_pts_np)
        else:
            self.pen_points, self.pen_radii = [], []

        allv = np.concatenate(allv, 0) if allv else np.zeros((1, 3))
        lo, hi = allv.min(0), allv.max(0)
        self.center = ((lo + hi) / 2).tolist()
        self.radius = float(np.linalg.norm(hi - lo) * 0.5)
        print(f"[viz] {embodiment}: {len(self.links)} links, "
              f"{len(self.points)} functional contact points, "
              f"{len(self.pen_points)} penetration points")


INDEX_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>CEI functional representation</title>
<style>
 html,body{margin:0;height:100%;overflow:hidden;font-family:sans-serif;background:#111;color:#eee}
 #wrap{display:flex;height:100vh;width:100vw}
 #gl{flex:1 1 0;min-width:0;height:100vh;display:block}
 #panel{flex:0 0 280px;width:280px;height:100vh;padding:12px;box-sizing:border-box;background:#1c1c1c;overflow-y:auto}
 .row{margin:6px 0;font-size:13px} #status{white-space:pre-wrap;font-size:12px;color:#9f9}
 .hint{font-size:12px;color:#aaa} label{display:block;margin-top:4px}
 .sw{display:inline-block;width:12px;height:12px;vertical-align:middle;margin-right:4px}
</style></head>
<body>
<div id="wrap">
 <canvas id="gl"></canvas>
 <div id="panel">
  <h3>Functional representation</h3>
  <div class="hint">Left-drag=orbit, wheel=zoom, right-drag=pan.<br/>
   <span class="sw" style="background:#99a3ad"></span>mesh
   <span class="sw" style="background:#22ff44"></span>contact point
   <span class="sw" style="background:#ff5533"></span>normal direction
   <span class="sw" style="background:#ff44d4"></span>penetration sphere</div>
  <div class="row"><label><input type="checkbox" id="showMesh" checked> show mesh</label>
   <label>mesh opacity <input id="mop" type="range" min="0.05" max="1" step="0.05" value="0.45"></label></div>
  <div class="row"><label><input type="checkbox" id="showPts" checked> show contact points</label>
   <label>point size <input id="psz" type="range" min="0.002" max="0.03" step="0.001" value="0.008"></label></div>
  <div class="row"><label><input type="checkbox" id="showArr" checked> show normal arrows</label>
   <label>arrow length <input id="alen" type="range" min="0.005" max="0.08" step="0.005" value="0.03"></label></div>
  <div class="row"><label><input type="checkbox" id="showPen" checked> show penetration spheres</label>
   <label>penetration opacity <input id="pop" type="range" min="0.05" max="1" step="0.05" value="0.35"></label></div>
  <div id="status">loading…</div>
 </div>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
let meta, renderer, scene, camera, controls;
let armGroup, ptGroup, arrGroup, penGroup, armMat, penMat;
let fr={points:[],normals:[]};
let pen={points:[],radii:[]};
const $=id=>document.getElementById(id);

function m4(rows){const m=new THREE.Matrix4();
  m.set(rows[0][0],rows[0][1],rows[0][2],rows[0][3],rows[1][0],rows[1][1],rows[1][2],rows[1][3],
        rows[2][0],rows[2][1],rows[2][2],rows[2][3],rows[3][0],rows[3][1],rows[3][2],rows[3][3]);return m;}

async function init(){
  meta=await (await fetch('./meta')).json();
  const canvas=$('gl');
  renderer=new THREE.WebGLRenderer({canvas,antialias:true}); renderer.setClearColor(0x111111,1);
  scene=new THREE.Scene();
  camera=new THREE.PerspectiveCamera(50, canvas.clientWidth/canvas.clientHeight, 0.001, 100);
  camera.up.set(0,0,1);
  const c=meta.center, r=Math.max(meta.radius,0.1);
  camera.position.set(c[0]+r*1.6, c[1]+r*1.6, c[2]+r*1.2);
  controls=new THREE.OrbitControls(camera, renderer.domElement);
  controls.target.set(c[0],c[1],c[2]); controls.update();
  scene.add(new THREE.AmbientLight(0xffffff,0.85));
  const d=new THREE.DirectionalLight(0xffffff,0.55); d.position.set(1,1,2); scene.add(d);
  camera.add(new THREE.DirectionalLight(0xffffff,0.4)); scene.add(camera);
  armMat=new THREE.MeshPhongMaterial({color:0x99a3ad,transparent:true,opacity:0.45,side:THREE.DoubleSide});
  penMat=new THREE.MeshPhongMaterial({color:0xff44d4,transparent:true,opacity:0.35});
  armGroup=new THREE.Group(); ptGroup=new THREE.Group(); arrGroup=new THREE.Group(); penGroup=new THREE.Group();
  scene.add(armGroup); scene.add(ptGroup); scene.add(arrGroup); scene.add(penGroup);
  await buildMeshes();
  fr=await (await fetch('./functional')).json();
  pen=await (await fetch('./penetrations')).json();
  rebuildFR();
  resize(); window.addEventListener('resize',resize);
  $('showMesh').onchange=e=>armGroup.visible=e.target.checked;
  $('showPts').onchange=()=>rebuildFR(); $('showArr').onchange=()=>rebuildFR();
  $('showPen').onchange=()=>rebuildFR();
  $('mop').oninput=e=>armMat.opacity=parseFloat(e.target.value);
  $('pop').oninput=e=>penMat.opacity=parseFloat(e.target.value);
  $('psz').oninput=()=>rebuildFR(); $('alen').oninput=()=>rebuildFR();
  refresh(); animate();
}
async function buildMeshes(){
  const idx=await (await fetch('./mesh_index')).json();
  const tfs=await (await fetch('./transforms')).json();
  for(const L of idx.links){
    const vb=await (await fetch('./mesh_verts/'+L.name)).arrayBuffer();
    const fb=await (await fetch('./mesh_faces/'+L.name)).arrayBuffer();
    const g=new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(vb),3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(fb),1));
    g.computeVertexNormals();
    const mesh=new THREE.Mesh(g, armMat);
    mesh.matrixAutoUpdate=false; mesh.matrix.copy(m4(tfs[L.name]));
    armGroup.add(mesh);
  }
}
function rebuildFR(){
  ptGroup.clear(); arrGroup.clear(); penGroup.clear();
  const psz=parseFloat($('psz').value), alen=parseFloat($('alen').value);
  const showP=$('showPts').checked, showA=$('showArr').checked, showS=$('showPen').checked;
  for(let i=0;i<fr.points.length;i++){
    const p=fr.points[i], n=fr.normals[i];
    const P=new THREE.Vector3(p[0],p[1],p[2]);
    if(showP){
      const s=new THREE.Mesh(new THREE.SphereGeometry(psz,12,12),
        new THREE.MeshBasicMaterial({color:0x22ff44}));
      s.position.copy(P); ptGroup.add(s);
    }
    if(showA){
      const dir=new THREE.Vector3(n[0],n[1],n[2]);
      if(dir.lengthSq()>1e-9){ dir.normalize();
        arrGroup.add(new THREE.ArrowHelper(dir,P,alen,0xff5533,alen*0.4,alen*0.25)); }
    }
  }
  for(let i=0;i<pen.points.length;i++){
    const p=pen.points[i], r=Math.max(pen.radii[i]||0.001, 0.0005);
    const s=new THREE.Mesh(new THREE.SphereGeometry(r,18,14), penMat);
    s.position.set(p[0],p[1],p[2]); penGroup.add(s);
  }
  ptGroup.visible=showP; arrGroup.visible=showA; penGroup.visible=showS;
}
function refresh(){
  $('status').textContent=`embodiment=${meta.embodiment}\nlinks=${meta.links.length}  n_dofs=${meta.n_dofs}`
    +`\nfunctional contact points: ${fr.points.length}`
    +`\npenetration spheres: ${pen.points.length}`
    +(fr.points.length||pen.points.length?'':'\n(no contact/penetration JSON — author with functional_calibration)');
}
function resize(){const c=renderer.domElement;renderer.setSize(c.clientWidth,c.clientHeight,false);
  camera.aspect=c.clientWidth/c.clientHeight;camera.updateProjectionMatrix();}
function animate(){requestAnimationFrame(animate);controls.update();renderer.render(scene,camera);}
init();
</script></body></html>
"""


def make_handler(state: VizState):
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
                meta = {"embodiment": state.embodiment, "links": state.links,
                        "n_dofs": state.model.n_dofs, "center": state.center, "radius": state.radius}
                return self._send(200, "application/json", json.dumps(meta).encode())
            if path == "/mesh_index":
                idx = [{"name": ln,
                        "n_verts": len(state._verts[ln]) // 12,
                        "n_faces": len(state._faces[ln]) // 12} for ln in state.links]
                return self._send(200, "application/json", json.dumps({"links": idx}).encode())
            if path.startswith("/mesh_verts/"):
                return self._send(200, "application/octet-stream", state._verts.get(path[len("/mesh_verts/"):], b""))
            if path.startswith("/mesh_faces/"):
                return self._send(200, "application/octet-stream", state._faces.get(path[len("/mesh_faces/"):], b""))
            if path == "/transforms":
                return self._send(200, "application/json", json.dumps(state._tf).encode())
            if path == "/functional":
                return self._send(200, "application/json",
                                  json.dumps({"points": state.points, "normals": state.normals}).encode())
            if path == "/penetrations":
                return self._send(200, "application/json",
                                  json.dumps({"points": state.pen_points, "radii": state.pen_radii}).encode())
            return self._send(404, "text/plain", b"not found")

    return H


def main() -> int:
    p = argparse.ArgumentParser(description="Web visualizer for an embodiment's mesh + functional representation.")
    p.add_argument("--embodiment", default="robotiq_2f85", choices=sorted(EMBODIMENTS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--is_visual", action=argparse.BooleanOptionalAction, default=True,
                   help="Load VISUAL meshes (MuJoCo geom group != 3) — the default, so the "
                        "full robot (incl. multi-part hands like Allegro) is shown. Pass "
                        "--no-is_visual to load collision meshes instead.")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8002)
    apply_config(p, "cei.functional_visualizer")
    args = p.parse_args()

    state = VizState(args.embodiment, device=args.device, is_visual=args.is_visual)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"\n[viz] serving functional-representation viewer at http://{args.host}:{args.port}/")
    print(f"[viz] embodiment={args.embodiment} links={len(state.links)} "
          f"contact_points={len(state.points)}")
    if args.host == "0.0.0.0":
        print(f"[viz] NOTE: no auth; prefer an SSH tunnel: "
              f"ssh -L {args.port}:localhost:{args.port} <user>@<server>")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[viz] shutting down.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
