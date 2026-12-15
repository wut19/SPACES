#!/usr/bin/env python3
"""Write configs/cei/h1_2_inspire/{contact_points,contact_groups,penetration_points}.json for the
MJCF built by scripts/build_h1_2_inspire.py (CPU only: model compile and mesh geometry).

* contact_points: the SPACES Inspire-hand points (configs/cei/ur7e_inspirehand), the five
  fingertip pads, with the links renamed inspirehand_<x> -> R_<x>. The finger links of
  Unitree's H1-2 model and of the SPACES Inspire model have the same frames and the same meshes
  (compiled vertex bounding boxes agree to 0.9 mm); the points lie within 1.3 mm of the H1-2's
  meshes (checked here; the script stops above 2 mm).
* contact_groups: the thumb against index + middle, matched one-to-one with the Robotiq's two
  jaws (as for xarm7_dex3-1): the palm-down pinch the H1-2 can reach (scripts/h1_2_reach.py).
  Ring and little carry contact points (they enter the SPACES canonical hand frame) but are not
  matched.
* penetration_points: spheres inside the hand (finger links, palm), the right arm (upper arm,
  forearm) and the torso, so the aligner keeps the fingers out of each other and the palm, and
  the arm out of the body. SPACES penalises overlapping spheres of the target itself (pairwise);
  the shoulder and elbow links, which sit against the torso / their neighbours at every pose,
  carry none.
* ee_frame: the palm-down pinch as the SPACES grasp frame (see ee_frame()). The SPACES frame,
  derived from the open hand, points along the fingers, which the H1-2's wrist cannot turn down:
  the first-frame IK of the first smoke conversion ended 100 mm off the Franka's pads.

    python scripts/build_h1_2_inspire_configs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco as mj
import numpy as np

REPO = Path(__file__).resolve().parents[1]
NAME = "h1_2_inspire"
MJCF = REPO / "assets" / NAME / "mjcf" / f"{NAME}.xml"
OUT = REPO / "configs" / "cei" / NAME
SRC_CP = REPO / "configs" / "cei" / "ur7e_inspirehand" / "contact_points.json"
MAX_OFF = 0.002                       # contact points must lie this close to the H1-2's meshes
EE_LINK = "right_wrist_yaw_link"      # the SPACES ee_link for h1_2_inspire (embodiments.py)
PINCH_YAW = 1.15                      # thumb yaw opposing index + middle (scripts/h1_2_reach.py)
GAP = 0.045                           # pad gap of the grasp frame: the cube's edge
# link -> (spheres along the long axis, fraction of the clearance used as the radius)
PEN = {**{f"R_{f}_{s}": (2, 0.8) for f in ("index", "middle", "ring", "pinky") for s in ("proximal", "intermediate")},
       "R_thumb_proximal": (1, 0.8), "R_thumb_intermediate": (1, 0.8), "R_thumb_distal": (2, 0.8),
       "right_wrist_yaw_link": (3, 0.8),            # the palm (R_hand_base_link mesh) and the wrist
       "right_wrist_roll_link": (2, 0.8),           # forearm
       "right_shoulder_yaw_link": (3, 0.8),         # upper arm
       "torso_link": (4, 0.8)}                      # 4 along its height x 2 across


def body_triangles(m, body: str) -> np.ndarray:
    """The body's visual mesh triangles in the body frame (MuJoCo's compiled, re-centred vertices
    placed by the compiled geom pose -- the raw STL coordinates are not in this frame)."""
    b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body)
    out = []
    for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
        if m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]: m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        R = np.zeros(9)
        mj.mju_quat2Mat(R, m.geom_quat[g])
        out.append((v @ R.reshape(3, 3).T + m.geom_pos[g])[f])
    if not out:
        raise SystemExit(f"FATAL: {body} has no visual mesh")
    return np.concatenate(out)


def point_triangle_distance(p: np.ndarray, T: np.ndarray) -> float:
    a, b, c = T[:, 0], T[:, 1], T[:, 2]

    def seg(x, y):
        t = np.clip(np.einsum("ij,ij->i", p - x, y - x) / np.maximum(np.einsum("ij,ij->i", y - x, y - x), 1e-30), 0, 1)
        return np.linalg.norm(p - (x + (y - x) * t[:, None]), axis=1)

    n = np.cross(b - a, c - a)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    d_plane = np.einsum("ij,ij->i", p - a, n)
    q = p - d_plane[:, None] * n
    side = lambda x, y: np.einsum("ij,ij->i", np.cross(y - x, q - x), n) >= 0        # noqa: E731
    inside = side(a, b) & side(b, c) & side(c, a)
    d = np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a))
    return float(np.where(inside, np.abs(d_plane), d).min())


def winding(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Generalised winding number of each point (~1 inside a closed mesh, ~0 outside); robust
    to the small holes Unitree's meshes have."""
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        a, b, c = T[:, 0] - p, T[:, 1] - p, T[:, 2] - p
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la
               + np.einsum("ij,ij->i", c, a) * lb)
        out[i] = np.sum(2 * np.arctan2(num, den)) / (4 * np.pi)
    return out


def inscribed_spheres(T: np.ndarray, n: int, frac: float, across: int = 1) -> list:
    """n spheres inside a mesh along its longest axis (x `across` along the second): in each
    segment the interior grid point farthest from the surface, radius frac x that clearance."""
    V = T.reshape(-1, 3)
    lo, hi = V.min(0), V.max(0)
    ext = hi - lo
    order = np.argsort(-ext)
    step = max(float(ext.min()) / 12.0, 0.0012)
    axes = [np.arange(lo[k] + step / 2, hi[k], step) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    if len(grid) > 6000:
        grid = grid[np.random.default_rng(0).choice(len(grid), 6000, replace=False)]
    grid = grid[winding(T, grid) > 0.5]
    if not len(grid):
        raise SystemExit("FATAL: no interior grid point")
    vs = V[np.random.default_rng(1).choice(len(V), min(len(V), 20000), replace=False)]
    clear = np.array([np.linalg.norm(vs - p, axis=1).min() for p in grid])
    e0 = np.linspace(lo[order[0]], hi[order[0]], n + 1)
    e1 = np.linspace(lo[order[1]], hi[order[1]], across + 1)
    out = []
    for s in range(n):
        for t in range(across):
            sel = ((grid[:, order[0]] >= e0[s]) & (grid[:, order[0]] <= e0[s + 1])
                   & (grid[:, order[1]] >= e1[t]) & (grid[:, order[1]] <= e1[t + 1]))
            if sel.any():
                i = np.flatnonzero(sel)[np.argmax(clear[sel])]
                out.append([round(float(v), 4) for v in grid[i]] + [round(float(frac * clear[i]), 4)])
    return out


def main() -> int:
    m = mj.MjModel.from_xml_path(str(MJCF))
    OUT.mkdir(parents=True, exist_ok=True)
    cp = {}
    for link, pts in json.loads(SRC_CP.read_text()).items():
        body = link.replace("inspirehand_", "R_")
        T = body_triangles(m, body)
        d = [point_triangle_distance(np.asarray(p, dtype=float), T) for p in pts]
        if max(d) > MAX_OFF:
            raise SystemExit(f"FATAL: {link}'s contact points lie up to {1e3 * max(d):.1f} mm off {body}'s mesh")
        cp[body] = pts
        print(f"[cfg] {link} -> {body}: {len(pts)} points, within {1e3 * max(d):.2f} mm of the mesh")
    pen = {}
    for body, (n, frac) in PEN.items():
        T = body_triangles(m, body)
        pen[body] = inscribed_spheres(T, n, frac, across=2 if body == "torso_link" else 1)
        print(f"[cfg] {body}: {len(pen[body])} spheres, radii {[r[3] for r in pen[body]]}")
    groups = {"_comment": [
        "The Inspire hand's thumb against index + middle, matched one-to-one with the Robotiq's two",
        "jaws (as xarm7_dex3-1): the palm-down pinch the H1-2 reaches with its arm in natural",
        "ranges (scripts/h1_2_reach.py). Which group takes which jaw is chosen by the optimiser.",
        "Generated by scripts/build_h1_2_inspire_configs.py."],
        "groups": {"thumb": ["R_thumb_distal"], "fingers": ["R_index_intermediate", "R_middle_intermediate"]}}
    ee = ee_frame(m, cp)
    for f, blob in (("contact_points.json", cp), ("penetration_points.json", pen), ("contact_groups.json", groups),
                    ("ee_frame.json", ee)):
        (OUT / f).write_text(json.dumps(blob, indent=2) + "\n")
    print(f"[cfg] wrote contact_points, penetration_points, contact_groups, ee_frame -> {OUT.relative_to(REPO)}")
    return 0


def ee_frame(m, cp: dict) -> dict:
    """The palm-down pinch as the SPACES grasp frame (embodiments.ee_frame_path), in the wrist-yaw
    link (the ee_link): the thumb yawed to oppose index + middle (PINCH_YAW), thumb pitch and
    finger flexion at the same fraction of their ranges, the fraction that leaves the thumb pad
    and the index/middle pads (contact-point centroids) GAP apart; origin their midpoint, +x the
    closing axis (thumb -> fingers), +z the wrist -> origin direction made orthogonal to x. The
    frame scripts/h1_2_reach.py scored (there from the fingertip bodies)."""
    d = mj.MjData(m)
    jid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)                      # noqa: E731
    couple = [(e, mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, m.eq_obj1id[e]), mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, m.eq_obj2id[e]))
              for e in range(m.neq)]

    def pose(f):
        d.qpos[:] = 0
        q = {"R_thumb_proximal_yaw_joint": PINCH_YAW, "R_thumb_proximal_pitch_joint": 0.6 * f,
             **{f"R_{k}_proximal_joint": 1.47 * f for k in ("index", "middle", "ring", "pinky")}}
        for n, v in q.items():
            d.qpos[m.jnt_qposadr[jid(n)]] = v
        for e, child, parent in couple:
            c = m.eq_data[e][:5]
            x = d.qpos[m.jnt_qposadr[jid(parent)]]
            d.qpos[m.jnt_qposadr[jid(child)]] = c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3 + c[4] * x ** 4
        mj.mj_kinematics(m, d)

    def centroid(links):
        P = [np.asarray(cp[k]) @ d.xmat[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, k)].reshape(3, 3).T
             + d.xpos[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, k)] for k in links]
        return np.concatenate(P).mean(0)

    best = None
    for f in np.linspace(0.0, 1.0, 401):
        pose(f)
        g = float(np.linalg.norm(centroid(["R_index_intermediate", "R_middle_intermediate"]) - centroid(["R_thumb_distal"])))
        if best is None or abs(g - GAP) < best[0]:
            best = (abs(g - GAP), f, g)
    pose(best[1])
    th, fi = centroid(["R_thumb_distal"]), centroid(["R_index_intermediate", "R_middle_intermediate"])
    w = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, EE_LINK)
    Rw, pw = d.xmat[w].reshape(3, 3), d.xpos[w]
    o = 0.5 * (th + fi)
    x = (fi - th) / np.linalg.norm(fi - th)
    z = o - pw
    z -= (z @ x) * x
    z /= np.linalg.norm(z)
    R = Rw.T @ np.c_[x, np.cross(z, x), z]
    quat = np.zeros(4)
    mj.mju_mat2Quat(quat, R.flatten())
    print(f"[cfg] ee_frame: pinch at {best[1]:.3f} of the closing ranges (pad gap {1e3 * best[2]:.1f} mm), origin "
          f"{np.round(Rw.T @ (o - pw), 4).tolist()} in {EE_LINK}")
    return {"_comment": ["The SPACES grasp frame for the H1-2 + Inspire (embodiments.ee_frame_path): the palm-down",
                         "thumb vs index+middle pinch, pads 45 mm apart; origin between the pads, +x thumb ->",
                         "fingers, +z wrist -> origin made orthogonal to x. Generated by",
                         "scripts/build_h1_2_inspire_configs.py."],
            "link": EE_LINK, "pos": [round(float(v), 6) for v in Rw.T @ (o - pw)],
            "quat": [round(float(v), 6) for v in quat]}


if __name__ == "__main__":
    raise SystemExit(main())
