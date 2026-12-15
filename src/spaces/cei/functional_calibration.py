"""
Interactive **functional-calibration web GUI**: author/inspect an embodiment's
per-link **contact points** *and* **penetration spheres** (with per-point
radius) by clicking on the robot mesh in a browser. Both feed
``spaces.cei.mujoco_robot_model.MujocoRobotModel``:

* contact points → the functional representation used by cross-embodiment
  alignment (``configs/cei/<embodiment>/contact_points.json``;
  ``{link: [[x,y,z], ...]}``).
* penetration spheres → the self-penetration energy
  (``configs/cei/<embodiment>/penetration_points.json``;
  ``{link: [[x,y,z,r], ...]}`` — radius in metres).

Serves a Three.js page over HTTP (no local display needed). Pick a **mode**
in the side panel ("Contact" or "Penetration+r"), click a link surface to drop
a point. Penetration points carry the slider's current radius and are drawn at
their actual size. A third mode "Hand tag" lets you flag which movable joints
are hand vs. arm (with sliders to pose the robot and a subtree-select button)
— save writes ``configs/cei/<embodiment>/joint_config.json`` with both
``hand_joints`` and ``arm_joints`` lists filled in.

Run:
    python -m spaces.cei.functional_calibration --embodiment robotiq_2f85 \
        --host 0.0.0.0 --port 8001
then open http://<server-ip>:8001/  (SECURITY: 0.0.0.0 has no auth — prefer an
SSH tunnel). Needs the spaces.cei runtime deps (pytorch_kinematics, mujoco,
torchsdf) + a CUDA GPU to build the model.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch

from spaces.config import apply_config

from .embodiments import (
    CONTACT_ROOT,
    EMBODIMENTS,
    contact_points_path,
    embodiment_dir,
    embodiment_params,
    penetration_points_path,
)
from .mujoco_robot_model import _DEFAULT_PEN_RADIUS, MujocoRobotModel


class CalibState:
    def __init__(self, embodiment: str, device: str = "cuda", is_visual: bool = False):
        self.embodiment = embodiment
        # New layout: configs/cei/<name>/{contact,penetration}_points.json.
        # Read can fall back to the legacy flat-name files via the resolver.
        self.emb_dir = embodiment_dir(embodiment)
        self.contact_path = self.emb_dir / "contact_points.json"
        self.pen_path = self.emb_dir / "penetration_points.json"
        self.joint_config_path = self.emb_dir / "joint_config.json"
        self._existing_contact_path = contact_points_path(embodiment)
        self._existing_pen_path = penetration_points_path(embodiment)
        print(f"[calib] building {embodiment} ...")
        self.model = MujocoRobotModel(
            **embodiment_params(embodiment, n_surface_points=0, is_visual=is_visual),
            device=device,
        )
        # Pose the robot at mid-range so links are spread out for picking.
        pose = 0.5 * (self.model.joints_lower + self.model.joints_upper)
        self.model.set_parameters(pose.reshape(1, -1))
        self.links = list(self.model.mesh.keys())
        # Optional per-embodiment DISPLAY rotation (root frame). Applied to the
        # per-link transforms sent to the browser; because the client converts
        # picked world points to link-local with the SAME (inverse) transforms,
        # a global rotation cancels out and saved contact points are unchanged.
        from .embodiments import view_rotation
        self._view_rot = view_rotation(embodiment)
        self._verts, self._faces, self._tf = {}, {}, {}
        for ln in self.links:
            v = self.model.mesh[ln]["vertices"].detach().cpu().numpy().astype("<f4")
            f = self.model.mesh[ln]["faces"].detach().cpu().numpy().astype("<u4")
            self._verts[ln] = v.tobytes()
            self._faces[ln] = f.tobytes()
            T = self._view_rot @ self.model.current_status[ln].get_matrix()[0] \
                .detach().cpu().numpy().astype(float)
            self._tf[ln] = T.tolist()

        # Build joint tree info: for every MOVABLE joint (revolute/prismatic),
        # collect its descendant movable-joint names by DFS over the frame tree.
        # Fixed joints are ignored — they're not user-tuneable and shouldn't
        # appear as sliders or as hand-tag checkboxes.
        self._joint_descendants: dict[str, list[str]] = {}
        self._collect_descendants(self.model.chain._root)
        joints_names = self.model.joints_names
        lower = self.model.joints_lower.detach().cpu().tolist()
        upper = self.model.joints_upper.detach().cpu().tolist()
        self._joint_tree = {
            "joints": [
                {"name": n, "index": i, "lower": lower[i], "upper": upper[i],
                 "descendants": self._joint_descendants.get(n, [])}
                for i, n in enumerate(joints_names)
            ],
        }

    def _collect_descendants(self, frame) -> list[str]:
        """DFS: return the list of MOVABLE joint names in this frame's subtree
        (excluding the joint attached to ``frame`` itself). Populates
        ``self._joint_descendants`` for each movable joint encountered."""
        below: list[str] = []
        for child in frame.children:
            child_movable_below = self._collect_descendants(child)
            below.extend(child_movable_below)
            j = child.joint
            if j is not None and j.joint_type != "fixed":
                # This child's joint is movable — record its descendants set
                # (that's ``child_movable_below``, the recursion result), and
                # include the child's joint in what we return to our caller.
                self._joint_descendants[j.name] = list(child_movable_below)
                below.append(j.name)
        return below

    def fk_transforms(self, pose_values) -> dict:
        """Compute FK for the given ordered joint values, return per-link 4x4."""
        import torch
        q = torch.as_tensor(pose_values, dtype=torch.float32,
                             device=self.model.joints_lower.device).reshape(1, -1)
        self.model.set_parameters(q)
        return {ln: (self._view_rot @ self.model.current_status[ln].get_matrix()[0]
                     .detach().cpu().numpy().astype(float)).tolist()
                for ln in self.links}

    @staticmethod
    def _load_json(path: Path) -> dict:
        if path.is_file():
            try:
                d = json.loads(path.read_text())
                return d if isinstance(d, dict) else {}
            except Exception:
                return {}
        return {}

    def existing_contacts(self) -> dict:
        return self._load_json(self._existing_contact_path) if self._existing_contact_path else {}

    def existing_penetrations(self) -> dict:
        """Normalise penetration rows to ``[x,y,z,r]`` (legacy 3-elem -> default r)."""
        raw = self._load_json(self._existing_pen_path) if self._existing_pen_path else {}
        out = {}
        for ln, pts in raw.items():
            rows = []
            for p in pts:
                if len(p) >= 4:
                    rows.append([float(p[0]), float(p[1]), float(p[2]), float(p[3])])
                elif len(p) == 3:
                    rows.append([float(p[0]), float(p[1]), float(p[2]), float(_DEFAULT_PEN_RADIUS)])
            if rows:
                out[ln] = rows
        return out

    def _clean(self, points: dict, *, with_radius: bool) -> dict:
        cols = 4 if with_radius else 3
        clean = {}
        for ln, pts in points.items():
            if ln not in self.model.mesh or not pts:
                continue
            rows = []
            for p in pts:
                if len(p) < cols:
                    continue
                rows.append([float(c) for c in p[:cols]])
            if rows:
                clean[ln] = rows
        return clean

    def save_all(self, contacts: dict, penetrations: dict) -> dict:
        contacts = self._clean(contacts, with_radius=False)
        penetrations = self._clean(penetrations, with_radius=True)
        self.contact_path.parent.mkdir(parents=True, exist_ok=True)
        self.contact_path.write_text(json.dumps(contacts, indent=2))
        self.pen_path.write_text(json.dumps(penetrations, indent=2))
        nc = sum(len(v) for v in contacts.values())
        np_ = sum(len(v) for v in penetrations.values())
        print(f"[calib] saved {nc} contact pts ({len(contacts)} links) -> {self.contact_path}")
        print(f"[calib] saved {np_} penetration pts ({len(penetrations)} links) -> {self.pen_path}")
        return {
            "contact_path": str(self.contact_path), "n_contacts": nc, "n_contact_links": len(contacts),
            "penetration_path": str(self.pen_path), "n_penetrations": np_, "n_penetration_links": len(penetrations),
        }

    def existing_hand_joints(self) -> list:
        """Read the persisted list of joint names tagged as 'hand' from
        ``joint_config.json``. Empty if the file or the ``hand_joints`` key
        is missing."""
        if not self.joint_config_path.is_file():
            return []
        try:
            d = json.loads(self.joint_config_path.read_text())
            return list(d.get("hand_joints", []))
        except Exception:
            return []

    def save_joint_config(self, hand_joints: list) -> dict:
        """Write ``joint_config.json`` with the arm/hand split explicit:

            {"hand_joints": [ ... tagged ... ], "arm_joints": [ ... untagged ... ]}

        Both lists are filtered to the movable joints of this embodiment,
        preserving their canonical order (``joints_names``). align_dataset
        consumes this to split arm-vs-hand DoFs instead of falling back on
        the shared-name heuristic."""
        joints_names = self.model.joints_names
        hand_set = set(j for j in hand_joints if j in set(joints_names))
        hand_ordered = [n for n in joints_names if n in hand_set]
        arm_ordered = [n for n in joints_names if n not in hand_set]
        self.joint_config_path.parent.mkdir(parents=True, exist_ok=True)
        self.joint_config_path.write_text(json.dumps(
            {"hand_joints": hand_ordered, "arm_joints": arm_ordered}, indent=2))
        print(f"[calib] saved joint config: {len(hand_ordered)} hand / "
              f"{len(arm_ordered)} arm -> {self.joint_config_path}")
        return {"joint_config_path": str(self.joint_config_path),
                "hand_joints": hand_ordered, "arm_joints": arm_ordered,
                "n_hand_joints": len(hand_ordered), "n_arm_joints": len(arm_ordered)}


INDEX_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>CEI functional calibration</title>
<style>
 html,body{margin:0;height:100%;overflow:hidden;font-family:sans-serif;background:#111;color:#eee}
 #wrap{display:flex;height:100vh;width:100vw}
 #gl{flex:1 1 0;min-width:0;height:100vh;display:block}
 #panel{flex:0 0 320px;width:320px;height:100vh;padding:12px;box-sizing:border-box;background:#1c1c1c;overflow-y:auto}
 #actions{position:sticky;top:0;background:#1c1c1c;padding:4px 0;z-index:2}
 button{padding:7px 10px;margin:3px 2px;cursor:pointer}
 .hint{font-size:12px;color:#aaa} #status{white-space:pre-wrap;font-size:12px;color:#9f9}
 #linkList{font-size:12px;max-height:28vh;overflow:auto;border:1px solid #333;padding:4px}
 .sw{display:inline-block;width:11px;height:11px;vertical-align:middle;margin-right:4px}
 label{display:block;margin:4px 0}
 .mode{padding:5px 9px;margin-right:6px;border-radius:4px;cursor:pointer;border:1px solid #555;background:#222}
 .mode.on{background:#3a6;border-color:#3a6;color:#fff}
</style></head>
<body>
<div id="wrap">
 <canvas id="gl"></canvas>
 <div id="panel">
  <h3>Functional calibration</h3>
  <div class="hint">Left-drag=orbit, wheel=zoom, right-drag=pan.<br/>
   <b>Click</b> a link surface to add a point in the current mode.<br/>
   In <b>Penetration+r</b>: click an existing sphere to <b>select</b> it; drag the radius slider to edit it live.<br/>
   <b>Shift+Click</b> a point to delete it.</div>
  <div style="margin:8px 0">
   <button class="mode on" id="modeContact"><span class="sw" style="background:#22ff44"></span>Contact</button>
   <button class="mode" id="modePen"><span class="sw" style="background:#ff44d4"></span>Penetration+r</button>
   <button class="mode" id="modeHand"><span class="sw" style="background:#44aaff"></span>Hand tag</button>
  </div>
  <div id="contactCtrls">
   <label>contact marker size <input id="psz" type="range" min="0.002" max="0.03" step="0.001" value="0.008"></label>
  </div>
  <div id="penCtrls" style="display:none">
   <label>penetration radius (m) <input id="prad" type="range" min="0.002" max="0.05" step="0.001" value="0.01"></label>
   <div class="hint">Current radius: <span id="pradLbl">0.010</span> m
    — each click drops a sphere of this radius; resize via the slider before
    placing further points. Existing spheres render at their stored radius.</div>
  </div>
  <div id="handCtrls" style="display:none">
   <div class="hint">Check the boxes below to tag joints as <b>hand</b>. Click
    the ↓ button on a joint to tag/untag it <b>with all its downstream
    joints</b> (e.g. one click on <code>if_mcp</code> tags the whole index
    finger). Drag any slider to pose the robot and see what each joint moves.
    Save writes <code>joint_config.json</code> (both <code>hand_joints</code>
    and <code>arm_joints</code> lists) alongside contacts/penetration.</div>
   <div><button id="tagAll">Tag all</button>
        <button id="untagAll">Untag all</button>
        <button id="resetPose">Reset pose</button>
        <button id="saveHand">Save joint config</button></div>
  </div>
  <label>mesh opacity <input id="mop" type="range" min="0.1" max="1" step="0.05" value="0.6"></label>
  <div id="actions">
   <button id="undo">Undo</button>
   <button id="clear">Clear mode</button>
   <button id="save">Save JSON</button>
  </div>
  <div id="status">loading…</div>
  <div class="hint">points per link (current mode):</div>
  <div id="linkList"></div>
  <div class="hint" style="margin-top:10px">Joints (slider = pose, ☐ = hand):</div>
  <div id="jointList" style="font-size:11px;max-height:38vh;overflow:auto;border:1px solid #333;padding:4px"></div>
 </div>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
let meta, renderer, scene, camera, controls, raycaster, mouse;
let armGroup, ptGroup, penGroup, armMat;
let linkMatrix={}, linkInv={};
let contacts={};         // link -> [[x,y,z]]
let penetrations={};     // link -> [[x,y,z,r]]
let mode='contact';      // 'contact' | 'pen' | 'hand'
let lastAdded=[];        // [{mode, link}] for Undo
let selectedPen=null;    // {link, idx}  — penetration sphere currently selected for radius edit
let jointTree={joints:[]};   // {joints:[{name, index, lower, upper, descendants}]}
let handJoints=new Set();    // joint names tagged as hand
let currentPose={};          // {joint_name: value}
let fkTimer=null;            // debounce handle for /fk POST
const $=id=>document.getElementById(id);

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
  armMat=new THREE.MeshPhongMaterial({color:0x99a3ad,transparent:true,opacity:0.6,side:THREE.DoubleSide});
  armGroup=new THREE.Group(); ptGroup=new THREE.Group(); penGroup=new THREE.Group();
  scene.add(armGroup); scene.add(ptGroup); scene.add(penGroup);
  raycaster=new THREE.Raycaster(); mouse=new THREE.Vector2();
  await buildMeshes();
  contacts = await (await fetch('./contacts')).json();
  penetrations = await (await fetch('./penetrations')).json();
  jointTree = await (await fetch('./joint_tree')).json();
  handJoints = new Set(((await (await fetch('./hand_joints')).json()).hand_joints)||[]);
  for(const j of jointTree.joints) currentPose[j.name] = 0.5*(j.lower + j.upper);
  buildJointPanel();
  rebuild();
  resize(); window.addEventListener('resize',resize);
  renderer.domElement.addEventListener('pointerdown', onPick);
  $('modeContact').onclick=()=>setMode('contact');
  $('modePen').onclick=()=>setMode('pen');
  $('modeHand').onclick=()=>setMode('hand');
  $('undo').onclick=undo;
  $('clear').onclick=()=>{ if(mode==='contact') contacts={}; else if(mode==='pen') { penetrations={}; selectedPen=null; } rebuild(); refresh(); };
  $('save').onclick=save;
  $('tagAll').onclick=()=>{ for(const j of jointTree.joints) handJoints.add(j.name); syncHandCheckboxes(); refresh(); };
  $('untagAll').onclick=()=>{ handJoints.clear(); syncHandCheckboxes(); refresh(); };
  $('resetPose').onclick=async ()=>{
    for(const j of jointTree.joints){
      currentPose[j.name]=0.5*(j.lower+j.upper);
      const s=$('s_'+j.name); if(s) s.value=currentPose[j.name];
      const l=$('l_'+j.name); if(l) l.textContent=currentPose[j.name].toFixed(2);
    }
    await postFK();
  };
  $('saveHand').onclick=saveHand;
  $('psz').oninput=rebuild;
  $('mop').oninput=e=>{armMat.opacity=parseFloat(e.target.value);};
  $('prad').oninput=e=>{
    const r=+e.target.value;
    $('pradLbl').textContent=r.toFixed(3);
    if(selectedPen){
      const {link,idx}=selectedPen;
      if(penetrations[link] && penetrations[link][idx]){
        penetrations[link][idx][3]=r;
        rebuild(); refresh();
      }
    }
  };
  refresh(); animate();
}
function setMode(m){
  mode=m;
  $('modeContact').classList.toggle('on', m==='contact');
  $('modePen').classList.toggle('on', m==='pen');
  $('modeHand').classList.toggle('on', m==='hand');
  $('contactCtrls').style.display=(m==='contact')?'':'none';
  $('penCtrls').style.display=(m==='pen')?'':'none';
  $('handCtrls').style.display=(m==='hand')?'':'none';
  if(m!=='pen'){ selectedPen=null; rebuild(); }
  refresh();
}
function buildJointPanel(){
  const panel=$('jointList'); panel.innerHTML='';
  for(const j of jointTree.joints){
    const row=document.createElement('div');
    row.style.cssText='display:flex;align-items:center;gap:4px;margin:2px 0';
    const checked=handJoints.has(j.name)?'checked':'';
    row.innerHTML=`
      <input type="checkbox" id="h_${j.name}" title="tag as hand" ${checked}>
      <span style="width:66px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${j.name}">${j.name}</span>
      <input type="range" style="flex:1;min-width:60px" id="s_${j.name}"
             min="${j.lower}" max="${j.upper}" step="0.01" value="${currentPose[j.name]}">
      <span id="l_${j.name}" style="width:44px;text-align:right;font-family:monospace">${currentPose[j.name].toFixed(2)}</span>
      <button id="sub_${j.name}" title="tag/untag this joint AND all its descendants" style="padding:1px 6px">↓</button>`;
    panel.appendChild(row);
    $('s_'+j.name).oninput=(e)=>{
      currentPose[j.name]=+e.target.value;
      $('l_'+j.name).textContent=currentPose[j.name].toFixed(2);
      schedFK();
    };
    $('h_'+j.name).onchange=(e)=>{
      if(e.target.checked) handJoints.add(j.name); else handJoints.delete(j.name);
      refresh();
    };
    $('sub_'+j.name).onclick=()=>{
      const all=[j.name].concat(j.descendants);
      const shouldTag=!all.every(n=>handJoints.has(n));
      for(const n of all){ if(shouldTag) handJoints.add(n); else handJoints.delete(n); }
      syncHandCheckboxes(); refresh();
    };
  }
}
function syncHandCheckboxes(){
  for(const j of jointTree.joints){
    const cb=$('h_'+j.name); if(cb) cb.checked=handJoints.has(j.name);
  }
}
function schedFK(){
  if(fkTimer) clearTimeout(fkTimer);
  fkTimer=setTimeout(postFK, 30);   // debounce ~30 ms
}
async function postFK(){
  const q=jointTree.joints.map(j=>currentPose[j.name]);
  const res=await fetch('./fk',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q})});
  const tfs=await res.json();
  // Update link transforms for the mesh AND cached link matrices so newly
  // placed contact/pen points still land at the right spot after posing.
  for(const link in tfs){
    const mat=m4(tfs[link]);
    linkMatrix[link]=mat.clone();
    linkInv[link]=new THREE.Matrix4().copy(mat).invert();
  }
  for(const mesh of armGroup.children){
    const link=mesh.userData.link;
    if(linkMatrix[link]) mesh.matrix.copy(linkMatrix[link]);
  }
  rebuild();
}
async function saveHand(){
  const list=Array.from(handJoints).sort();
  const res=await fetch('./save_joint_config',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({hand_joints:list})});
  const j=await res.json();
  $('status').textContent=`SAVED joint config: ${j.n_hand_joints} hand / ${j.n_arm_joints} arm -> ${j.joint_config_path}`;
}
function m4(rows){const m=new THREE.Matrix4();
  m.set(rows[0][0],rows[0][1],rows[0][2],rows[0][3],rows[1][0],rows[1][1],rows[1][2],rows[1][3],
        rows[2][0],rows[2][1],rows[2][2],rows[2][3],rows[3][0],rows[3][1],rows[3][2],rows[3][3]);return m;}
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
    const mesh=new THREE.Mesh(g, armMat); mesh.matrixAutoUpdate=false;
    const M=m4(tfs[L.name]); mesh.matrix.copy(M); mesh.userData.link=L.name;
    armGroup.add(mesh);
    linkMatrix[L.name]=M; linkInv[L.name]=new THREE.Matrix4().copy(M).invert();
  }
}
function onPick(ev){
  const rect=renderer.domElement.getBoundingClientRect();
  mouse.x=((ev.clientX-rect.left)/rect.width)*2-1;
  mouse.y=-((ev.clientY-rect.top)/rect.height)*2+1;
  raycaster.setFromCamera(mouse,camera);
  if(ev.shiftKey){
    let hits=raycaster.intersectObjects(ptGroup.children,false);
    if(!hits.length) hits=raycaster.intersectObjects(penGroup.children,false);
    if(hits.length){
      const mk=hits[0].object.userData; const tab=(mk.kind==='c')?contacts:penetrations;
      tab[mk.link].splice(mk.idx,1); if(!tab[mk.link].length) delete tab[mk.link];
      if(mk.kind==='p' && selectedPen && selectedPen.link===mk.link){
        if(selectedPen.idx===mk.idx) selectedPen=null;
        else if(selectedPen.idx>mk.idx) selectedPen.idx -= 1;
      }
      rebuild(); refresh();
    }
    return;
  }
  // Pen mode: click on an existing penetration sphere to SELECT it, so the
  // radius slider edits that sphere live (no new point added).
  if(mode==='pen'){
    const phits=raycaster.intersectObjects(penGroup.children,false);
    if(phits.length){
      const mk=phits[0].object.userData;
      selectedPen={link:mk.link, idx:mk.idx};
      const r=penetrations[mk.link][mk.idx][3];
      $('prad').value=r; $('pradLbl').textContent=(+r).toFixed(3);
      rebuild(); refresh();
      return;
    }
  }
  const hits=raycaster.intersectObjects(armGroup.children,false);
  if(!hits.length){
    if(mode==='pen'){ selectedPen=null; rebuild(); refresh(); }
    return;
  }
  const h=hits[0]; const link=h.object.userData.link;
  if(mode==='contact'){
    const local=h.point.clone().applyMatrix4(linkInv[link]);
    (contacts[link]=contacts[link]||[]).push([local.x,local.y,local.z]);
  } else {
    const r=parseFloat($('prad').value);
    // Place the sphere's CENTER inside the link, not on the surface: cast a
    // second ray from just below the entry surface, along the inward normal,
    // and hit the link's far wall. Center = midpoint(entry, exit). If we
    // can't find an exit (open mesh / glancing angle), fall back to nudging
    // the entry inward by r so the sphere sits flush against the surface.
    let centerWorld;
    if(h.face){
      const nObj=h.face.normal.clone();
      const nmat=new THREE.Matrix3().getNormalMatrix(linkMatrix[link]);
      const nWorld=nObj.applyMatrix3(nmat).normalize();
      const nIn=nWorld.clone().multiplyScalar(-1);
      const eps=1e-4;
      const ray=new THREE.Raycaster(h.point.clone().add(nIn.clone().multiplyScalar(eps)), nIn);
      const targets=armGroup.children.filter(m=>m.userData.link===link);
      const hits2=ray.intersectObjects(targets,false);
      centerWorld = hits2.length
        ? h.point.clone().add(hits2[0].point).multiplyScalar(0.5)   // mid-of-link
        : h.point.clone().add(nIn.multiplyScalar(r));               // flush fallback
    } else {
      centerWorld = h.point.clone();
    }
    const local=centerWorld.applyMatrix4(linkInv[link]);
    (penetrations[link]=penetrations[link]||[]).push([local.x,local.y,local.z,r]);
    selectedPen={link, idx: penetrations[link].length-1};   // auto-select the new sphere
  }
  lastAdded.push({mode, link});
  rebuild(); refresh();
}
function rebuild(){
  ptGroup.clear(); penGroup.clear();
  const psz=parseFloat($('psz').value);
  for(const link in contacts){
    const M=linkMatrix[link]; if(!M) continue;
    contacts[link].forEach((p,idx)=>{
      const s=new THREE.Mesh(new THREE.SphereGeometry(psz,14,14),
        new THREE.MeshBasicMaterial({color:0x22ff44}));
      const wp=new THREE.Vector3(p[0],p[1],p[2]).applyMatrix4(M);
      s.position.copy(wp); s.userData={kind:'c',link,idx}; ptGroup.add(s);
    });
  }
  for(const link in penetrations){
    const M=linkMatrix[link]; if(!M) continue;
    penetrations[link].forEach((p,idx)=>{
      const r=Math.max(p[3]||0.001, 0.0005);
      const isSel = selectedPen && selectedPen.link===link && selectedPen.idx===idx;
      const s=new THREE.Mesh(new THREE.SphereGeometry(r,18,14),
        new THREE.MeshPhongMaterial({color: isSel?0xffff44:0xff44d4, transparent:true, opacity:isSel?0.55:0.35}));
      const wp=new THREE.Vector3(p[0],p[1],p[2]).applyMatrix4(M);
      s.position.copy(wp); s.userData={kind:'p',link,idx}; penGroup.add(s);
      if(isSel){
        const halo=new THREE.Mesh(new THREE.SphereGeometry(r*1.04,18,14),
          new THREE.MeshBasicMaterial({color:0xffff00, wireframe:true}));
        halo.position.copy(wp); halo.userData={kind:'p-halo',link,idx}; penGroup.add(halo);
      }
    });
  }
}
function undo(){
  const ev=lastAdded.pop(); if(!ev) return;
  const tab=(ev.mode==='contact')?contacts:penetrations;
  if(tab[ev.link]){ tab[ev.link].pop(); if(!tab[ev.link].length) delete tab[ev.link]; }
  if(ev.mode==='pen' && selectedPen && selectedPen.link===ev.link &&
     (!penetrations[ev.link] || selectedPen.idx>=penetrations[ev.link].length)){
    selectedPen=null;
  }
  rebuild(); refresh();
}
function refresh(){
  const tab=(mode==='contact')?contacts:(mode==='pen'?penetrations:{});
  let total=0, lines=[];
  for(const link in tab){ total+=tab[link].length; lines.push(`${link}: ${tab[link].length}`); }
  $('linkList').textContent=lines.join('\n')||'(none)';
  const nc=Object.values(contacts).reduce((a,v)=>a+v.length,0);
  const np=Object.values(penetrations).reduce((a,v)=>a+v.length,0);
  const nh=handJoints.size;
  let selLine='';
  if(mode==='pen' && selectedPen && penetrations[selectedPen.link] && penetrations[selectedPen.link][selectedPen.idx]){
    const r=penetrations[selectedPen.link][selectedPen.idx][3];
    selLine=`\nselected: ${selectedPen.link}[#${selectedPen.idx}]  r=${(+r).toFixed(3)} m  (drag radius slider to edit)`;
  } else if(mode==='pen'){
    selLine=`\n(click a penetration sphere to edit its radius)`;
  }
  $('status').textContent=`embodiment=${meta.embodiment}  links=${meta.links.length}\ncontact: ${nc}   penetration: ${np}   hand joints: ${nh}/${jointTree.joints.length}\nmode=${mode}  (current-mode total: ${total})`+selLine;
}
async function save(){
  const res=await fetch('./save',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({contacts, penetrations})});
  const j=await res.json();
  $('status').textContent=`SAVED\n  contacts:     ${j.n_contacts} pts / ${j.n_contact_links} links -> ${j.contact_path}\n  penetration:  ${j.n_penetrations} pts / ${j.n_penetration_links} links -> ${j.penetration_path}`;
}
function resize(){const c=renderer.domElement;renderer.setSize(c.clientWidth,c.clientHeight,false);
  camera.aspect=c.clientWidth/c.clientHeight;camera.updateProjectionMatrix();}
function animate(){requestAnimationFrame(animate);controls.update();renderer.render(scene,camera);}
init();
</script></body></html>
"""


def make_handler(state: CalibState):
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
                allv = []
                for ln in state.links:
                    v = state.model.mesh[ln]["vertices"]
                    T = state.model.current_status[ln].get_matrix()[0]
                    vw = (v @ T[:3, :3].T + T[:3, 3]).detach().cpu().numpy()
                    if len(vw):
                        allv.append(vw)
                allv = np.concatenate(allv, 0) if allv else np.zeros((1, 3))
                lo, hi = allv.min(0), allv.max(0)
                center = ((lo + hi) / 2).tolist()
                radius = float(np.linalg.norm(hi - lo) * 0.5)
                meta = {"embodiment": state.embodiment, "links": state.links,
                        "n_dofs": state.model.n_dofs, "center": center, "radius": radius}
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
            if path == "/contacts":
                return self._send(200, "application/json", json.dumps(state.existing_contacts()).encode())
            if path == "/penetrations":
                return self._send(200, "application/json", json.dumps(state.existing_penetrations()).encode())
            if path == "/joint_tree":
                return self._send(200, "application/json", json.dumps(state._joint_tree).encode())
            if path == "/hand_joints":
                return self._send(200, "application/json",
                                  json.dumps({"hand_joints": state.existing_hand_joints()}).encode())
            return self._send(404, "text/plain", b"not found")

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if path == "/save":
                try:
                    res = state.save_all(data.get("contacts", {}), data.get("penetrations", {}))
                    return self._send(200, "application/json", json.dumps(res).encode())
                except Exception as e:
                    return self._send(500, "application/json", json.dumps({"error": str(e)}).encode())
            if path == "/save_joint_config":
                try:
                    res = state.save_joint_config(list(data.get("hand_joints", [])))
                    return self._send(200, "application/json", json.dumps(res).encode())
                except Exception as e:
                    return self._send(500, "application/json", json.dumps({"error": str(e)}).encode())
            if path == "/fk":
                try:
                    tfs = state.fk_transforms(data.get("q", []))
                    return self._send(200, "application/json", json.dumps(tfs).encode())
                except Exception as e:
                    return self._send(500, "application/json", json.dumps({"error": str(e)}).encode())
            return self._send(404, "text/plain", b"not found")

    return H


def main() -> int:
    p = argparse.ArgumentParser(description="Interactive web GUI to author an embodiment's contact and penetration points.")
    p.add_argument("--embodiment", default="robotiq_2f85", choices=sorted(EMBODIMENTS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--is_visual", action=argparse.BooleanOptionalAction, default=True,
                   help="Load VISUAL meshes (MuJoCo geom group != 3) — the default, so "
                        "detailed multi-part hands (e.g. Allegro, whose collision geoms are "
                        "boxes and thus not pickable) can be authored. --no-is_visual loads "
                        "collision meshes.")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    apply_config(p, "cei.functional_calibration")
    args = p.parse_args()

    state = CalibState(args.embodiment, device=args.device, is_visual=args.is_visual)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"\n[calib] serving contact + penetration calibration GUI at http://{args.host}:{args.port}/")
    print(f"[calib] embodiment={args.embodiment} links={len(state.links)}")
    print(f"[calib]   contacts     -> {state.contact_path}")
    print(f"[calib]   penetrations -> {state.pen_path}  (default radius {_DEFAULT_PEN_RADIUS} m)")
    if args.host == "0.0.0.0":
        print(f"[calib] NOTE: no auth; prefer an SSH tunnel: "
              f"ssh -L {args.port}:localhost:{args.port} <user>@<server>")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[calib] shutting down.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
