#!/usr/bin/env python3
"""
Web-served extrinsic warm-start picker using **point correspondences (PnP)**.

Serves a Three.js page over HTTP with two views side by side: a 3D view of the
robot (orbit with the mouse) and the real photo. You **click a feature on the
robot mesh, then click the same feature in the photo**; repeat for >=4 pairs and
hit **Solve PnP**. The server runs ``cv2.solvePnP`` (EPnP + LM refine) on the
clicked 3D(root)<->2D(pixel) correspondences with the known pinhole intrinsics
and recovers ``T_cam_in_root`` directly — no fiddly camera orbiting to eyeball
the alignment. A projected-silhouette overlay + IoU + reprojection error are
reported for confirmation before you Save.

The 3D picks are raycast onto the mesh in the URDF-root frame; the 2D picks are
in image pixels. Because the arm pose changes per frame (FK), **all clicks must
be on the same frame** (changing the frame slider clears the picks).

Run (CEI mode)::

    python -m spaces.extrinsic.gui_web \\
      --episode_json data/droid_cei/<outer>/<ep>/<ep>.json \\
      --camera ext1 --mask_root data/droid_cei_intermediate \\
      --fallback_fx 300 --fallback_fy 300 --fallback_cx 640 --fallback_cy 360 \\
      --host 0.0.0.0 --port 8000

Then open http://<server-ip>:8000/ in your local browser.

SECURITY: ``--host 0.0.0.0`` exposes the tool with NO authentication to anyone
who can reach the port. Use only on a trusted network / over an SSH tunnel
(``ssh -L 8000:localhost:8000 ...`` then browse http://localhost:8000/).
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch

from spaces.config import apply_config

from . import losses, renderer
from .camera import Intrinsics, project_points_numpy
from .fit import look_at_extrinsic
from .kinematics import build_fk_plan, forward_kinematics, transform_points_to_root
from .urdf_loader import (
    _build_primitive_mesh,
    origin_to_matrix,
    parse_urdf,
    sample_link_points,
)


# --------------------------------------------------------------------------- #
# Input loading helpers
# --------------------------------------------------------------------------- #
def _load_joints(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        return np.asarray(np.load(path), dtype=np.float32)
    with open(path) as f:
        data = json.load(f)
    rows = []
    for frame in data.get("frames", data.get("data", data)):
        if isinstance(frame, dict):
            for k in ("joints", "q", "follow_right_gripper", "follow_left_gripper"):
                if k in frame:
                    rows.append(frame[k])
                    break
        else:
            rows.append(frame)
    return np.asarray(rows, dtype=np.float32)


def _load_masks(masks_dir: str | None) -> list[np.ndarray] | None:
    if not masks_dir or not os.path.isdir(masks_dir):
        return None
    import cv2
    files = sorted(f for f in os.listdir(masks_dir) if f.endswith(".png"))
    out = []
    for f in files:
        m = cv2.imread(os.path.join(masks_dir, f), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            out.append((m > 127).astype(np.uint8))
    return out or None


def _load_video_frames(video: str | None) -> list[np.ndarray] | None:
    if not video or not os.path.isfile(video):
        return None
    import cv2
    cap = cv2.VideoCapture(video)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames or None


def _resolve_cei_inputs(args: argparse.Namespace) -> dict:
    """Use the CEI adapter to materialise joints/intrinsics/masks/video paths."""
    from .cei_adapter import (
        camera_mask_dir,
        default_joint_names_for,
        default_joint_source_for_camera,
        default_urdf_for_camera,
        prepare_cei_inputs,
    )

    ep = Path(args.episode_json).expanduser().resolve()
    # The CEI dataset root is two levels above the episode dir
    # (data/droid_cei/<outer>/<ep>/<ep>.json -> data/droid_cei).
    input_root = ep.parents[2]
    if args.joint_source is None:
        args.joint_source = default_joint_source_for_camera(args.camera)
    if args.urdf is None:
        args.urdf = default_urdf_for_camera(args.camera)
    joint_names = None
    if args.joint_names_json:
        with open(args.joint_names_json) as f:
            joint_names = list(json.load(f))
    if joint_names is None:
        joint_names = default_joint_names_for(args.camera, args.joint_source)

    prep_dir = Path(tempfile.mkdtemp(prefix=f"{args.camera}_gui_prep_"))
    prep = prepare_cei_inputs(
        episode_json=ep,
        output_dir=prep_dir,
        camera=args.camera,
        joint_source=args.joint_source,
        joint_names=joint_names,
        fallback_intrinsics_at_source_size={
            "fx": args.fallback_fx, "fy": args.fallback_fy,
            "cx": args.fallback_cx, "cy": args.fallback_cy,
        },
        fallback_hfov_deg=args.fallback_hfov_deg,
        fallback_vfov_deg=args.fallback_vfov_deg,
    )
    masks_dir = None
    if args.mask_root:
        md = camera_mask_dir(args.mask_root, ep, input_root, args.camera)
        masks_dir = str(md) if Path(md).is_dir() else None
    video = ep.parent / f"{args.camera}.mp4"
    return {
        "urdf": args.urdf,
        "joints": prep["joints"],
        "joint_names_json": prep["joint_names"],
        "intrinsics": prep["intrinsics"],
        "masks_dir": masks_dir,
        "video": str(video) if video.is_file() else None,
    }


# --------------------------------------------------------------------------- #
# Shared application state
# --------------------------------------------------------------------------- #
def _load_link_meshes(model) -> dict:
    """Return {link_name: (verts (N,3) f32 in link frame, faces (M,3) u32)}.

    Visual ``<origin>`` and mesh scale are baked into the vertices so each link
    only needs its FK link-in-root transform applied at render time.
    """
    import trimesh
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, link in model.links.items():
        mesh = None
        if link.geom_kind == "mesh" and link.mesh_file:
            try:
                mesh = trimesh.load(link.mesh_file, force="mesh", process=False)
            except Exception as e:
                print(f"[web] mesh load failed {link.mesh_file}: {e}")
                continue
        elif link.geom_kind in ("box", "cylinder", "sphere"):
            mesh = _build_primitive_mesh(link.geom_kind, link.primitive_size)
        if mesh is None or getattr(mesh, "is_empty", False):
            continue
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.uint32)
        if verts.size == 0 or faces.size == 0:
            continue
        if link.geom_kind == "mesh":
            verts = verts * link.mesh_scale[None]
        Tv = origin_to_matrix(link.mesh_origin_xyz, link.mesh_origin_rpy)
        vh = np.concatenate([verts, np.ones((len(verts), 1), np.float32)], axis=1)
        verts = (vh @ Tv.T)[:, :3].astype(np.float32)
        out[name] = (np.ascontiguousarray(verts), np.ascontiguousarray(faces))
    return out


class AppState:
    def __init__(self, *, urdf, joints, joint_names, intr, masks, frames,
                 n_points_per_link, output, masks_dir, device="cpu",
                 max_browser_points=6000, episode_json=None, camera=None,
                 mask_root=None, shutdown_after_save=False):
        self.intr = intr
        self.masks = masks
        self.frames = frames
        self.shutdown_after_save = shutdown_after_save
        # Set by the /save handler after a successful save; the server's main
        # thread waits on it to stop serving and hand control back to the caller
        # (used by the streaming fitter's warm-start-GUI refit).
        self.saved_event = threading.Event()
        self.episode_json = episode_json
        self.camera = camera
        self.mask_root = mask_root
        self.joints = np.asarray(joints, dtype=np.float32)
        self.joint_names = list(joint_names)
        self.n_frames = len(self.joints)
        self.urdf_path = urdf
        self.masks_dir = masks_dir
        self.output = Path(output)
        self.device = device

        print(f"[web] parsing URDF {urdf}")
        self.model = parse_urdf(urdf)
        sample_link_points(self.model, n_points_per_link=n_points_per_link, verbose=False)
        self.plan = build_fk_plan(self.model, {n: i for i, n in enumerate(joint_names)},
                                  device=device)

        self._pts_cache: dict[int, np.ndarray] = {}
        self._jpg_cache: dict[int, bytes] = {}
        self._pnp_preview: bytes = b""

        # Per-link triangle meshes for in-browser visualisation (geometry sent
        # once; only the per-link FK transforms change per frame).
        print("[web] loading link meshes for visualisation")
        self.link_meshes = _load_link_meshes(self.model)
        self.mesh_links = list(self.link_meshes.keys())
        self._mesh_verts_bytes = {
            n: v.astype("<f4").tobytes() for n, (v, _f) in self.link_meshes.items()
        }
        self._mesh_faces_bytes = {
            n: f.astype("<u4").tobytes() for n, (_v, f) in self.link_meshes.items()
        }
        n_tri = sum(len(f) for _v, f in self.link_meshes.values())
        print(f"[web] {len(self.mesh_links)} mesh links, {n_tri} triangles total")

        full0 = self._points_full(0)
        self.n_total = full0.shape[0]
        # Fixed downsample indices (consistent across frames).
        if self.n_total > max_browser_points:
            rng = np.random.default_rng(0)
            self.sub_idx = np.sort(rng.choice(self.n_total, max_browser_points, replace=False))
        else:
            self.sub_idx = np.arange(self.n_total)

        self.centroid = full0.mean(axis=0).astype(float)
        self.extent = float(np.linalg.norm(full0.max(0) - full0.min(0)))

        # Resolution.
        if self.frames is not None:
            self.h, self.w = self.frames[0].shape[:2]
        elif self.masks is not None:
            self.h, self.w = self.masks[0].shape
        else:
            self.w, self.h = (intr.width, intr.height) if intr else (640, 480)

        if intr is not None and (intr.width, intr.height) != (self.w, self.h):
            self.intr = intr.scaled(self.w, self.h)
        elif intr is None:
            f = 1.0 * max(self.w, self.h)
            self.intr = Intrinsics(fx=f, fy=f, cx=self.w / 2, cy=self.h / 2,
                                   width=self.w, height=self.h)

        # The browser PerspectiveCamera assumes a centred principal point. For
        # ext1/ext2 the intrinsics are guessed anyway, so we centre (cx,cy) =
        # (w/2,h/2) here to keep the in-browser projection, the python
        # cross-check overlay, and the saved intrinsics mutually consistent.
        if abs(self.intr.cx - self.w / 2) > 1 or abs(self.intr.cy - self.h / 2) > 1:
            print(f"[web] centring principal point "
                  f"({self.intr.cx:.0f},{self.intr.cy:.0f}) -> "
                  f"({self.w/2:.0f},{self.h/2:.0f}) for the GUI.")
        self.intr = Intrinsics(fx=self.intr.fx, fy=self.intr.fy,
                               cx=self.w / 2, cy=self.h / 2,
                               width=self.w, height=self.h)

        # Initial look-at seed for the browser camera.
        d0 = max(self.extent * 1.4, 0.4)
        az, el = np.radians(45.0), np.radians(25.0)
        self.init_cam_pos = (self.centroid + d0 * np.array(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])).tolist()

    def _points_full(self, idx: int) -> np.ndarray:
        if idx not in self._pts_cache:
            q = torch.tensor(self.joints[idx:idx + 1], dtype=torch.float32, device=self.device)
            with torch.no_grad():
                tf = forward_kinematics(self.plan, q)
                pts = transform_points_to_root(self.plan, tf).cpu().numpy()[0]
            self._pts_cache[idx] = pts.astype(np.float32)
        return self._pts_cache[idx]

    def points_sub(self, idx: int) -> np.ndarray:
        return self._points_full(idx)[self.sub_idx]

    def link_transforms(self, idx: int) -> dict:
        """Per-link 4x4 link-in-root transforms (row-major lists) for a frame."""
        q = torch.tensor(self.joints[idx:idx + 1], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            tf = forward_kinematics(self.plan, q)
        out = {}
        for name in self.mesh_links:
            if name in tf:
                out[name] = tf[name][0].cpu().numpy().astype(float).tolist()
        return out

    def frame_jpg(self, idx: int) -> bytes:
        if idx not in self._jpg_cache:
            import cv2
            if self.frames is not None and idx < len(self.frames):
                rgb = self.frames[idx]
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            else:
                bgr = np.zeros((self.h, self.w, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            self._jpg_cache[idx] = buf.tobytes() if ok else b""
        return self._jpg_cache[idx]

    def iou_for(self, T: np.ndarray, idx: int) -> float:
        if self.masks is None or idx >= len(self.masks):
            return float("nan")
        pts = self._points_full(idx)
        uv, infr = project_points_numpy(pts, T, self.intr)
        pred = renderer.splat_points_hard(uv, infr, self.h, self.w, dilate_radius=2)
        return float(losses.iou_hard(pred, self.masks[idx]))

    def mean_iou(self, T: np.ndarray, n_sample: int = 12) -> float:
        if self.masks is None:
            return float("nan")
        idxs = np.linspace(0, min(self.n_frames, len(self.masks)) - 1,
                           min(n_sample, self.n_frames)).round().astype(int)
        vals = [self.iou_for(T, int(i)) for i in idxs]
        vals = [v for v in vals if v == v]
        return float(np.mean(vals)) if vals else float("nan")

    def solve_pnp(self, points3d, points2d, frame_idx: int) -> np.ndarray:
        """Solve for T_cam_in_root from >=4 clicked 3D(root)<->2D(pixel) pairs.

        cv2.solvePnP returns root->cam ([R|t] in OpenCV); the codebase stores
        the inverse (camera pose in root), which is what iou_for / the fitter
        consume."""
        import cv2
        obj = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
        img = np.asarray(points2d, dtype=np.float64).reshape(-1, 2)
        if len(obj) < 4 or len(obj) != len(img):
            raise ValueError(f"need >=4 matched points, got {len(obj)} 3D / {len(img)} 2D")
        K = self.intr.K.astype(np.float64)
        dist = np.zeros(5, dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            raise RuntimeError("cv2.solvePnP failed to find a pose")
        # Non-linear refinement of the EPnP seed (reduces reprojection error).
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        T_root_in_cam = np.eye(4, dtype=np.float64)
        T_root_in_cam[:3, :3] = R
        T_root_in_cam[:3, 3] = tvec.reshape(3)
        return np.linalg.inv(T_root_in_cam).astype(np.float32)

    def reproj_error(self, T: np.ndarray, points3d, points2d) -> float:
        """Mean pixel reprojection error of the clicked correspondences."""
        obj = np.asarray(points3d, dtype=np.float32).reshape(-1, 3)
        img = np.asarray(points2d, dtype=np.float32).reshape(-1, 2)
        uv, infr = project_points_numpy(obj, T, self.intr)
        return float(np.mean(np.linalg.norm(uv - img, axis=1)))

    def overlay_png(self, T: np.ndarray, idx: int) -> bytes:
        """JPEG of the URDF projected with ``T`` (red) over the photo, with the
        SAM3 mask (green where uncovered) for visual confirmation."""
        import cv2
        pts = self._points_full(idx)
        uv, infr = project_points_numpy(pts, T, self.intr)
        pred = renderer.splat_points_hard(uv, infr, self.h, self.w, dilate_radius=2)
        bg = (self.frames[idx].copy() if self.frames is not None
              else np.zeros((self.h, self.w, 3), np.uint8))
        pm = pred.astype(bool)
        bg[pm] = (0.45 * bg[pm] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
        if self.masks is not None and idx < len(self.masks):
            gm = self.masks[idx].astype(bool)
            bg[gm & ~pm] = (0.5 * bg[gm & ~pm] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(bg, cv2.COLOR_RGB2BGR),
                               [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return buf.tobytes() if ok else b""

    def save(self, T: np.ndarray, frame_idx: int) -> dict:
        self.output.mkdir(parents=True, exist_ok=True)
        intr = self.intr
        init_blob = {
            "T_cam_in_root": T.astype(float).tolist(),
            "T_cam_in_urdf_root": T.astype(float).tolist(),
            "convention": "opencv (x-right, y-down, z-forward)",
            "source": "manual_web_gui_3d",
        }
        intr_blob = {
            "fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy,
            "image_width": self.w, "image_height": self.h, "source": "manual_web_gui_3d",
        }
        np.save(self.output / "joints.npy", self.joints)
        (self.output / "joint_names.json").write_text(json.dumps(self.joint_names, indent=2))
        (self.output / "init_extrinsic.json").write_text(json.dumps(init_blob, indent=2))
        (self.output / "intrinsics.json").write_text(json.dumps(intr_blob, indent=2))

        # Cross-check overlay (python projection) for the current frame.
        overlay_iou = self.iou_for(T, frame_idx)
        mean_iou = self.mean_iou(T)
        try:
            import cv2
            pts = self._points_full(frame_idx)
            uv, infr = project_points_numpy(pts, T, intr)
            pred = renderer.splat_points_hard(uv, infr, self.h, self.w, dilate_radius=2)
            bg = (self.frames[frame_idx].copy() if self.frames is not None
                  else np.zeros((self.h, self.w, 3), np.uint8))
            pm = pred.astype(bool)
            bg[pm] = (0.45 * bg[pm] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
            if self.masks is not None and frame_idx < len(self.masks):
                gm = self.masks[frame_idx].astype(bool)
                bg[gm & ~pm] = (0.5 * bg[gm & ~pm] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
            cv2.imwrite(str(self.output / "save_overlay.png"),
                        cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
        except Exception as e:
            print("[web] overlay write failed:", e)

        init_json = self.output / "init_extrinsic.json"
        if self.episode_json and self.mask_root:
            # CEI mode: fit_cei auto-prepares inputs, CMA-ES finetunes this warm
            # start and writes the RGB overlay debug video.
            fit_cmd = (
                "python -m spaces.fitting.fit_cei \\\n"
                f"  --episode_json {self.episode_json} \\\n"
                f"  --camera {self.camera} \\\n"
                f"  --mask_root {self.mask_root} \\\n"
                f"  --init_extrinsic {init_json}"
            )
        else:
            # Explicit-file mode: drive the general fitter directly.
            masks_dir = self.masks_dir or "<your_masks_dir>"
            fit_cmd = (
                "python -m spaces.extrinsic.fit_extrinsic \\\n"
                f"  --urdf {self.urdf_path} \\\n"
                f"  --joints {self.output / 'joints.npy'} \\\n"
                f"  --joint_names_json {self.output / 'joint_names.json'} \\\n"
                f"  --intrinsics {self.output / 'intrinsics.json'} \\\n"
                f"  --masks_dir {masks_dir} \\\n"
                f"  --init_T_json {init_json} \\\n"
                f"  --output {self.output / 'extrinsic.json'}"
            )
        print(f"\n[web] SAVED warm start -> {init_json}  "
              f"(frame IoU={overlay_iou:.3f}, mean IoU={mean_iou:.3f})")
        print("[web] fit command:\n" + fit_cmd + "\n")
        return {"frame_iou": overlay_iou, "mean_iou": mean_iou, "fit_command": fit_cmd,
                "output_dir": str(self.output)}


# --------------------------------------------------------------------------- #
# HTML / JS front-end
# --------------------------------------------------------------------------- #
INDEX_HTML = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<title>Extrinsic warm-start (3D)</title>
<style>
  body { margin:0; font-family:sans-serif; background:#111; color:#eee; }
  #wrap { display:flex; height:100vh; }
  #col3d, #colimg { position:relative; flex:1; min-width:0; background:#000; display:flex; flex-direction:column; }
  .colhdr { padding:6px 9px; font-size:13px; background:#222; color:#cde; border-bottom:1px solid #333; }
  .colhdr b.k { color:#ffd24a; }
  #gl3d { flex:1; display:block; width:100%; }
  #imgbox { position:relative; flex:1; }
  #photo, #preview, #ovl { position:absolute; }
  #photo, #preview { object-fit:contain; }
  #preview { display:none; }
  #ovl { cursor:crosshair; }
  #panel { width:330px; padding:12px; box-sizing:border-box; background:#1c1c1c; overflow:auto; }
  .row { margin:9px 0; }
  button { padding:7px 11px; margin:2px 4px 2px 0; cursor:pointer; }
  button:disabled { opacity:0.4; cursor:default; }
  #status { white-space:pre-wrap; font-size:12px; color:#9f9; }
  #cmd { white-space:pre-wrap; font-size:11px; color:#bbb; background:#000; padding:6px; }
  label { font-size:13px; }
  input[type=range]{ width:100%; }
  .hint { font-size:12px; color:#aaa; }
  #corrlist { font-size:11px; color:#cde; max-height:150px; overflow:auto; background:#000; padding:4px; margin-top:4px; }
  #iou { font-size:15px; font-weight:bold; color:#ff0; }
</style>
</head>
<body>
<div id="wrap">
  <div id="col3d">
    <div class="colhdr"><b class="k">1)</b> Orbit to see the robot, then <b>click a feature</b> on the mesh (drag=orbit, wheel=zoom)</div>
    <canvas id="gl3d"></canvas>
  </div>
  <div id="colimg">
    <div class="colhdr"><b class="k">2)</b> Click the <b>same feature</b> in the photo. Repeat &ge; 4 pairs, then Solve.</div>
    <div id="imgbox">
      <img id="photo"/>
      <img id="preview"/>
      <canvas id="ovl"></canvas>
    </div>
  </div>
  <div id="panel">
    <h3>Extrinsic warm-start (PnP)</h3>
    <div class="hint">Pick &ge;4 point correspondences between the 3D robot (left)
    and the photo (right), then <b>Solve PnP</b> to recover the camera pose.
    All picks must be on the <b>same frame</b>.</div>
    <div class="row">
      <label>frame: <span id="fnum">0</span></label>
      <input id="frame" type="range" min="0" max="0" value="0" step="1"/>
    </div>
    <div class="row">
      <button id="undo">Undo last</button>
      <button id="clear">Clear all</button>
    </div>
    <div class="row">
      correspondences: <span id="ncorr">0</span>
      <div id="corrlist"></div>
    </div>
    <div class="row">
      <button id="solve" disabled>Solve PnP</button>
      <button id="save" disabled>Save warm start</button>
    </div>
    <div class="row" id="iou">IoU: &ndash;</div>
    <hr style="border-color:#333"/>
    <div class="row">
      <label><input type="checkbox" id="prevon"/> show PnP result overlay (red=URDF, green=mask)</label>
    </div>
    <div class="row">
      <label>mesh opacity: <span id="psz">0.9</span></label>
      <input id="mopa" type="range" min="0.1" max="1" value="0.9" step="0.05"/>
    </div>
    <div class="row" id="status">loading…</div>
    <div class="row"><div id="cmd"></div></div>
  </div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
let meta, renderer, scene, camera, controls, raycaster;
let armGroup, armMat, linkMeshes = {};
let corr = [];              // [{p3:[x,y,z], p2:[u,v], sphere:Mesh}]
let pending3 = null;        // {p3, sphere} awaiting a 2D click
let lastT = null;           // solved extrinsic
const photo = document.getElementById('photo');
const preview = document.getElementById('preview');
const ovl = document.getElementById('ovl');
const octx = ovl.getContext('2d');
const statusEl = document.getElementById('status');

async function init(){
  meta = await (await fetch('./meta')).json();
  document.getElementById('frame').max = meta.n_frames - 1;

  const cv = document.getElementById('gl3d');
  renderer = new THREE.WebGLRenderer({canvas:cv, antialias:true});
  renderer.setClearColor(0x101014, 1);
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(50, 1, 0.01, 100);
  camera.up.set(0,0,1);
  camera.position.set(meta.init_cam_pos[0], meta.init_cam_pos[1], meta.init_cam_pos[2]);
  scene.add(camera);
  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.target.set(meta.centroid[0], meta.centroid[1], meta.centroid[2]);
  controls.update();
  scene.add(new THREE.AmbientLight(0xffffff, 0.8));
  const dir = new THREE.DirectionalLight(0xffffff, 0.6); dir.position.set(1,1,2); scene.add(dir);
  camera.add(new THREE.DirectionalLight(0xffffff, 0.4));
  scene.add(new THREE.AxesHelper(0.2));
  raycaster = new THREE.Raycaster();

  armMat = new THREE.MeshPhongMaterial({color:0x8fbcff, transparent:true, opacity:0.9,
    side:THREE.DoubleSide, shininess:20});
  armGroup = new THREE.Group();
  scene.add(armGroup);
  await buildMeshes();

  await loadFrame(0);
  layout();
  window.addEventListener('resize', layout);

  document.getElementById('frame').addEventListener('input', e=>{
    document.getElementById('fnum').textContent = e.target.value;
    loadFrame(parseInt(e.target.value));
  });
  document.getElementById('mopa').addEventListener('input', e=>{
    armMat.opacity = parseFloat(e.target.value);
    document.getElementById('psz').textContent = e.target.value;
  });
  document.getElementById('prevon').addEventListener('change', e=>{
    preview.style.display = e.target.checked ? 'block' : 'none';
  });
  cv.addEventListener('pointerdown', e=>{ if(e.button===0) cv._downXY=[e.clientX,e.clientY]; });
  cv.addEventListener('pointerup', e=>{
    if(e.button!==0 || !cv._downXY) return;
    const dx=e.clientX-cv._downXY[0], dy=e.clientY-cv._downXY[1]; cv._downXY=null;
    if(Math.hypot(dx,dy) > 5) return;   // it was an orbit drag, not a pick
    on3dPick(e);
  });
  ovl.addEventListener('pointerdown', on2dPick);
  document.getElementById('undo').addEventListener('click', undoLast);
  document.getElementById('clear').addEventListener('click', ()=>clearCorr(true));
  document.getElementById('solve').addEventListener('click', solve);
  document.getElementById('save').addEventListener('click', save);

  statusEl.textContent = `loaded: ${meta.n_frames} frames, ${meta.w}x${meta.h}, `+
    `fx=${meta.fx.toFixed(1)} fy=${meta.fy.toFixed(1)}, masks=${meta.has_masks?'yes':'no'}`;
  animate();
}

async function buildMeshes(){
  const idx = await (await fetch('./mesh_index')).json();
  for(const L of idx.links){
    const vb = await (await fetch('./mesh_verts/'+L.name)).arrayBuffer();
    const fb = await (await fetch('./mesh_faces/'+L.name)).arrayBuffer();
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(vb), 3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(fb), 1));
    g.computeVertexNormals();
    const m = new THREE.Mesh(g, armMat);
    m.matrixAutoUpdate = false; m.visible = false;
    armGroup.add(m);
    linkMeshes[L.name] = m;
  }
}

async function loadFrame(idx){
  photo.src = './frame/'+idx+'.jpg?'+Date.now();
  const tf = await (await fetch('./transforms/'+idx)).json();
  for(const name in linkMeshes){
    const T = tf[name]; const mesh = linkMeshes[name];
    if(!T){ mesh.visible=false; continue; }
    mesh.matrix.set(T[0][0],T[0][1],T[0][2],T[0][3], T[1][0],T[1][1],T[1][2],T[1][3],
                    T[2][0],T[2][1],T[2][2],T[2][3], T[3][0],T[3][1],T[3][2],T[3][3]);
    mesh.visible = true;
  }
  clearCorr(false);          // picks are frame-specific
  lastT = null; preview.style.display='none';
  document.getElementById('prevon').checked = false;
  document.getElementById('save').disabled = true;
  document.getElementById('iou').innerHTML = 'IoU: &ndash;';
}

function mkSphere(p, color){
  const s = new THREE.Mesh(new THREE.SphereGeometry(meta.extent*0.012, 12, 12),
                           new THREE.MeshBasicMaterial({color:color}));
  s.position.set(p[0],p[1],p[2]); scene.add(s); return s;
}

function on3dPick(e){
  if(e.button!==0) return;
  const r = renderer.domElement.getBoundingClientRect();
  const mx = ((e.clientX-r.left)/r.width)*2-1;
  const my = -((e.clientY-r.top)/r.height)*2+1;
  raycaster.setFromCamera({x:mx,y:my}, camera);
  const hits = raycaster.intersectObjects(armGroup.children, false);
  if(!hits.length){ statusEl.textContent='no mesh under cursor — orbit and click on the robot'; return; }
  if(pending3){ scene.remove(pending3.sphere); }
  const p = [hits[0].point.x, hits[0].point.y, hits[0].point.z];
  pending3 = {p3:p, sphere:mkSphere(p, 0xffd24a)};
  statusEl.textContent = `3D point set — now click the SAME feature in the photo (right).`;
}

function on2dPick(e){
  const r = ovl.getBoundingClientRect();
  const u = ((e.clientX-r.left)/r.width)*meta.w;
  const v = ((e.clientY-r.top)/r.height)*meta.h;
  if(!pending3){ statusEl.textContent='click a 3D point on the robot first, then its pixel here.'; return; }
  pending3.sphere.material.color.set(0x35d07f);   // confirmed = green
  corr.push({p3:pending3.p3, p2:[u,v], sphere:pending3.sphere});
  pending3 = null;
  refreshCorr(); drawOvl();
}

function refreshCorr(){
  document.getElementById('ncorr').textContent = corr.length;
  document.getElementById('corrlist').innerHTML = corr.map((c,i)=>
    `#${i+1}  3D(${c.p3.map(x=>x.toFixed(3)).join(', ')})  2D(${c.p2[0].toFixed(0)}, ${c.p2[1].toFixed(0)})`
  ).join('<br>');
  document.getElementById('solve').disabled = corr.length < 4;
}

function drawOvl(){
  octx.clearRect(0,0,ovl.width,ovl.height);
  const sx = ovl.width/meta.w, sy = ovl.height/meta.h;
  octx.font = '14px sans-serif'; octx.lineWidth = 2;
  corr.forEach((c,i)=>{
    const x=c.p2[0]*sx, y=c.p2[1]*sy;
    octx.strokeStyle='#35d07f'; octx.fillStyle='#35d07f';
    octx.beginPath(); octx.arc(x,y,6,0,7); octx.stroke();
    octx.fillText(String(i+1), x+8, y-6);
  });
}

function undoLast(){
  if(pending3){ scene.remove(pending3.sphere); pending3=null; }
  else if(corr.length){ const c=corr.pop(); scene.remove(c.sphere); }
  refreshCorr(); drawOvl();
}
function clearCorr(alsoPending){
  corr.forEach(c=>scene.remove(c.sphere)); corr=[];
  if(alsoPending && pending3){ scene.remove(pending3.sphere); pending3=null; }
  refreshCorr(); drawOvl();
}

async function solve(){
  if(corr.length<4){ statusEl.textContent='need >=4 correspondences.'; return; }
  const frame = parseInt(document.getElementById('frame').value);
  statusEl.textContent='solving PnP…';
  let j;
  try{
    const res = await fetch('./solve_pnp',{method:'POST',headers:{'Content-Type':'application/json'},
      body: JSON.stringify({points3d:corr.map(c=>c.p3), points2d:corr.map(c=>c.p2), frame:frame})});
    j = await res.json();
  }catch(e){
    statusEl.textContent='solve request failed: '+e+'\n(is the server still running? try reloading the page)';
    return;
  }
  if(j.error){ statusEl.textContent='PnP failed: '+j.error; return; }
  lastT = j.T;
  document.getElementById('iou').innerHTML =
    `IoU frame=${(j.frame_iou==null?'n/a':j.frame_iou.toFixed(3))} `+
    `mean=${(j.mean_iou==null?'n/a':j.mean_iou.toFixed(3))} &middot; reproj=${j.reproj_px.toFixed(1)}px`;
  preview.src = './pnp_preview.jpg?'+Date.now();
  preview.style.display='block'; document.getElementById('prevon').checked=true;
  document.getElementById('save').disabled=false;
  statusEl.textContent='PnP solved. Review the overlay, add more points to improve, or Save.';
}

async function save(){
  if(!lastT){ statusEl.textContent='solve PnP first.'; return; }
  const frame = parseInt(document.getElementById('frame').value);
  statusEl.textContent='saving…';
  try{
    const res = await fetch('./save',{method:'POST',headers:{'Content-Type':'application/json'},
      body: JSON.stringify({T:lastT, frame:frame})});
    const j = await res.json();
    if(j.error){ statusEl.textContent='save failed: '+j.error; return; }
    statusEl.textContent = `SAVED -> ${j.output_dir}\nframe IoU=${(j.frame_iou||0).toFixed(3)}  mean IoU=${(j.mean_iou||0).toFixed(3)}`;
    document.getElementById('cmd').textContent = j.fit_command;
  }catch(e){
    statusEl.textContent = 'save request failed: '+e+'\n(is the server still running? try reloading the page)';
  }
}

function layout(){
  // Left 3D canvas fills its column.
  const cv = renderer.domElement;
  const cw = cv.clientWidth, ch = cv.clientHeight;
  renderer.setSize(cw, ch, false);
  camera.aspect = cw/Math.max(1,ch); camera.updateProjectionMatrix();
  // Right image: fit meta aspect (contain) inside #imgbox; overlay canvas matches.
  const box = document.getElementById('imgbox');
  const bw = box.clientWidth, bh = box.clientHeight, ar = meta.w/meta.h;
  let dw=bw, dh=bh; if(bw/bh>ar){ dw=bh*ar; } else { dh=bw/ar; }
  const lft=(bw-dw)/2, top=(bh-dh)/2;
  for(const el of [photo, preview]){ el.style.left=lft+'px'; el.style.top=top+'px'; el.style.width=dw+'px'; el.style.height=dh+'px'; }
  ovl.style.left=lft+'px'; ovl.style.top=top+'px'; ovl.style.width=dw+'px'; ovl.style.height=dh+'px';
  ovl.width=Math.round(dw); ovl.height=Math.round(dh);
  drawOvl();
}

function animate(){ requestAnimationFrame(animate); controls.update(); renderer.render(scene, camera); }
init();
</script>
</body>
</html>
"""


def make_handler(state: AppState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quieter
            pass

        def _send(self, code, ctype, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                self._send(200, "text/html; charset=utf-8", INDEX_HTML.encode())
                return
            if path == "/meta":
                meta = {
                    "n_frames": state.n_frames, "w": state.w, "h": state.h,
                    "fx": state.intr.fx, "fy": state.intr.fy,
                    "cx": state.intr.cx, "cy": state.intr.cy,
                    "centroid": list(map(float, state.centroid)),
                    "extent": state.extent,
                    "init_cam_pos": list(map(float, state.init_cam_pos)),
                    "has_masks": state.masks is not None,
                }
                self._send(200, "application/json", json.dumps(meta).encode())
                return
            if path.startswith("/frame/"):
                try:
                    idx = int(path.split("/")[-1].split(".")[0])
                except ValueError:
                    self._send(404, "text/plain", b"bad frame")
                    return
                idx = max(0, min(idx, state.n_frames - 1))
                self._send(200, "image/jpeg", state.frame_jpg(idx))
                return
            if path.startswith("/points/"):
                try:
                    idx = int(path.split("/")[-1])
                except ValueError:
                    self._send(404, "text/plain", b"bad idx")
                    return
                idx = max(0, min(idx, state.n_frames - 1))
                arr = state.points_sub(idx).astype("<f4").tobytes()
                self._send(200, "application/octet-stream", arr)
                return
            if path == "/pnp_preview.jpg":
                self._send(200, "image/jpeg", state._pnp_preview or b"")
                return
            if path == "/mesh_index":
                idx = [
                    {"name": n,
                     "n_verts": int(len(state.link_meshes[n][0])),
                     "n_faces": int(len(state.link_meshes[n][1]))}
                    for n in state.mesh_links
                ]
                self._send(200, "application/json", json.dumps({"links": idx}).encode())
                return
            if path.startswith("/mesh_verts/"):
                name = path[len("/mesh_verts/"):]
                if name in state._mesh_verts_bytes:
                    self._send(200, "application/octet-stream", state._mesh_verts_bytes[name])
                else:
                    self._send(404, "text/plain", b"no such link")
                return
            if path.startswith("/mesh_faces/"):
                name = path[len("/mesh_faces/"):]
                if name in state._mesh_faces_bytes:
                    self._send(200, "application/octet-stream", state._mesh_faces_bytes[name])
                else:
                    self._send(404, "text/plain", b"no such link")
                return
            if path.startswith("/transforms/"):
                try:
                    idx = int(path.split("/")[-1])
                except ValueError:
                    self._send(404, "text/plain", b"bad idx")
                    return
                idx = max(0, min(idx, state.n_frames - 1))
                self._send(200, "application/json",
                           json.dumps(state.link_transforms(idx)).encode())
                return
            self._send(404, "text/plain", b"not found")

        def do_POST(self):
            path = urlparse(self.path).path
            if path == "/solve_pnp":
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n) if n else b"{}"
                try:
                    data = json.loads(body)
                    p3 = data["points3d"]
                    p2 = data["points2d"]
                    frame = int(data.get("frame", 0))
                    T = state.solve_pnp(p3, p2, frame)
                    fi = state.iou_for(T, frame)
                    mi = state.mean_iou(T)
                    rerr = state.reproj_error(T, p3, p2)
                    state._pnp_preview = state.overlay_png(T, frame)
                    self._send(200, "application/json", json.dumps({
                        "T": T.astype(float).tolist(),
                        "frame_iou": None if fi != fi else fi,
                        "mean_iou": None if mi != mi else mi,
                        "reproj_px": rerr,
                    }).encode())
                except Exception as e:
                    self._send(400, "application/json", json.dumps({"error": str(e)}).encode())
                return
            if path == "/save":
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n) if n else b"{}"
                try:
                    data = json.loads(body)
                    T = np.asarray(data["T"], dtype=np.float32).reshape(4, 4)
                    frame = int(data.get("frame", 0))
                    result = state.save(T, frame)
                    self._send(200, "application/json", json.dumps(result).encode())
                    if state.shutdown_after_save:
                        # Hand control back to the caller (streaming fitter):
                        # the response is already flushed, so signal the main
                        # thread to stop serving and continue the pipeline.
                        state.saved_event.set()
                except Exception as e:
                    self._send(500, "application/json",
                               json.dumps({"error": str(e)}).encode())
                return
            self._send(404, "text/plain", b"not found")

    return Handler


def main() -> int:
    p = argparse.ArgumentParser(description="Web 3D warm-start picker for the extrinsic fitter.")
    # CEI convenience mode
    p.add_argument("--episode_json", default=None)
    p.add_argument("--camera", default="ext1", choices=["wrist", "ext1", "ext2"])
    p.add_argument("--mask_root", default=None)
    p.add_argument("--joint_source", default=None, choices=["gripper", "qpos", "joint_positions"])
    # Optional fallback intrinsics (at the CEI source_size). When omitted, they
    # default from the episode JSON's source_size/output_size: principal point
    # at the source-image centre and fx=fy=source_width/2 (~90 deg hFOV), scaled
    # to output_size. Pass any subset to override just those values.
    p.add_argument("--fallback_fx", type=float, default=None,
                   help="Override fallback fx (at source_size). Default: source_width/2.")
    p.add_argument("--fallback_fy", type=float, default=None,
                   help="Override fallback fy (at source_size). Default: source_width/2.")
    p.add_argument("--fallback_cx", type=float, default=None,
                   help="Override fallback cx (at source_size). Default: source_width/2 (centre).")
    p.add_argument("--fallback_cy", type=float, default=None,
                   help="Override fallback cy (at source_size). Default: source_height/2 (centre).")
    p.add_argument("--fallback_hfov_deg", type=float, default=87.0,
                   help="Horizontal FoV (deg) used to derive fallback fx from source_size "
                        "when --fallback_fx is not given. Default 87 (RealSense D435).")
    p.add_argument("--fallback_vfov_deg", type=float, default=58.0,
                   help="Vertical FoV (deg) used to derive fallback fy. Default 58 (RealSense D435).")
    # Explicit-file mode
    p.add_argument("--urdf", default=None)
    p.add_argument("--joints", default=None)
    p.add_argument("--joint_names_json", default=None)
    p.add_argument("--intrinsics", default=None)
    p.add_argument("--masks_dir", default=None)
    p.add_argument("--video", default=None)
    p.add_argument("--n_points_per_link", type=int, default=1500)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dataset_root", default=None,
                   help="CEI dataset root for the default --output location "
                        "(PER DATASET). Default: the episode's data/droid_cei root.")
    p.add_argument("--output", default=None,
                   help="Output dir for the warm start. Default (CEI mode): "
                        "<dataset_root>/<camera>_ext_param (per dataset; the same "
                        "place fit_cei writes extrinsic.json).")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--shutdown_after_save", action="store_true",
                   help="Stop the server as soon as a warm start is saved (so a "
                        "caller can BLOCK on the GUI and resume once the human has "
                        "picked a pose). Used by the streaming fitter's warm-start "
                        "refit for unestimated cameras.")
    apply_config(p, "extrinsic.gui_web")
    args = p.parse_args()

    if args.output is None:
        if args.episode_json:
            ep = Path(args.episode_json).expanduser().resolve()
            dataset_root = (Path(args.dataset_root).expanduser().resolve()
                            if args.dataset_root else ep.parents[2])
            args.output = str(dataset_root / f"{args.camera}_ext_param")
        else:
            raise SystemExit("--output is required in explicit-file mode.")

    if args.episode_json:
        resolved = _resolve_cei_inputs(args)
        urdf = resolved["urdf"]
        joints = _load_joints(resolved["joints"])
        joint_names = json.loads(Path(resolved["joint_names_json"]).read_text())
        intr = Intrinsics.from_json(resolved["intrinsics"]) if resolved["intrinsics"] else None
        masks = _load_masks(resolved["masks_dir"])
        frames = _load_video_frames(resolved["video"])
        masks_dir = resolved["masks_dir"]
    else:
        if not (args.urdf and args.joints and args.joint_names_json):
            raise SystemExit("Explicit mode needs --urdf --joints --joint_names_json.")
        urdf = args.urdf
        joints = _load_joints(args.joints)
        joint_names = json.loads(Path(args.joint_names_json).read_text())
        intr = Intrinsics.from_json(args.intrinsics) if args.intrinsics else None
        masks = _load_masks(args.masks_dir)
        frames = _load_video_frames(args.video)
        masks_dir = args.masks_dir

    n = len(joints)
    if masks is not None:
        n = min(n, len(masks)); masks = masks[:n]
    joints = joints[:n]

    state = AppState(
        urdf=urdf, joints=joints, joint_names=joint_names, intr=intr,
        masks=masks, frames=frames, n_points_per_link=args.n_points_per_link,
        output=args.output, masks_dir=masks_dir, device=args.device,
        episode_json=(str(Path(args.episode_json).expanduser().resolve())
                      if args.episode_json else None),
        camera=args.camera, mask_root=args.mask_root,
        shutdown_after_save=args.shutdown_after_save,
    )
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"\n[web] serving 3D warm-start picker at http://{args.host}:{args.port}/")
    print(f"[web] frames={state.n_frames} res={state.w}x{state.h} "
          f"points/frame={len(state.sub_idx)} masks={'yes' if masks else 'no'}")
    if args.host == "0.0.0.0":
        print("[web] NOTE: bound on 0.0.0.0 with no auth. Prefer an SSH tunnel:")
        print(f"      ssh -L {args.port}:localhost:{args.port} <user>@<server>  then open "
              f"http://localhost:{args.port}/")
    if args.shutdown_after_save:
        print("[web] BLOCKING: pick a pose and click 'Save warm start' — the "
              "server will stop and the pipeline will resume automatically.")
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            state.saved_event.wait()
        except KeyboardInterrupt:
            print("\n[web] interrupted before save.")
            httpd.shutdown()
            return 1
        time.sleep(0.5)          # let the save response flush to the browser
        httpd.shutdown()
        print("[web] warm start saved; GUI shut down — resuming pipeline.")
        return 0
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] shutting down.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
