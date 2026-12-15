#!/usr/bin/env python3
"""Write configs/cei/xarm7_dex3-1/{joint_config,contact_points,penetration_points,contact_groups}.json
for the MJCF built by scripts/build_xarm7_dex3_1.py (CPU only: model compile, FK, IK).

* joint_config: arm/hand split in model order, plus ``arm_home``: the flange 0.33 m above
  (0.45, 0) pointing down, the thumb-finger axis along world y (as the Robotiq jaws close).
* contact_points: 12 points per distal link (thumb, index, middle), in link frames, on the
  pads that face each other when the hand closes on a 45 mm cube, selected with the same
  normal rule spaces's functional representation uses (see contact_points()).
* penetration_points: spheres inscribed in the three distal hand links (none in the palm)
  and fitted along the long axis of xArm link2-7.
* contact_groups: thumb vs (index, middle), matched one-to-one with the Robotiq's two jaws.
These are generated rather than hand-authored; inspect them with
``python -m spaces.cei.functional_visualizer --embodiment xarm7_dex3-1``.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[1]
NAME = "xarm7_dex3-1"
MJCF = REPO / "assets" / NAME / "mjcf" / f"{NAME}.xml"
OUT = REPO / "configs" / "cei" / NAME
GRASP_GAP = 0.045          # the cube's edge (tasks.CubeInBowl.CUBE = 22.5 mm half edge)
COS_MIN = 0.9              # pad normal vs direction to the opposing pad
PAD_DEPTH = 0.006          # how far behind the closest approach a pad face may lie
HALF = {"thumb_1": -0.5236, "thumb_2": -0.8727, "index_0": 0.7854, "index_1": 0.8727,
        "middle_0": 0.7854, "middle_1": 0.8727}                 # half of each closing range


def grasp_pose(f: float) -> dict:
    return {"thumb_0": 0.0, **{k: f * v for k, v in HALF.items()}}


PEN_LINKS = ["dex3_right_hand_thumb_2_link", "dex3_right_hand_index_1_link",
             "dex3_right_hand_middle_1_link"] + [f"xarm7_link{i}" for i in range(2, 8)]


def fps(p: np.ndarray, k: int) -> np.ndarray:
    idx = [int(np.argmax(np.linalg.norm(p - p.mean(0), axis=1)))]
    d = np.linalg.norm(p - p[idx[0]], axis=1)
    for _ in range(k - 1):
        idx.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(p - p[idx[-1]], axis=1))
    return p[idx]


def body_meshes(m):
    """{body name: (V, N) of its visual mesh in the body frame} (geoms sit at the body origin)."""
    out = {}
    for g in range(m.ngeom):
        if m.geom_group[g] != 2 or m.geom_dataid[g] < 0:
            continue
        b = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        mesh_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MESH, m.geom_dataid[g])
        f = mesh_file[mesh_name]
        tm = trimesh.load(f, process=False)
        V, N = np.asarray(tm.vertices), np.asarray(tm.vertex_normals)
        # Outward the way spaces's functional representation orients them (away from the link
        # mesh centroid), whatever the STL's winding: Unitree's are wound inward.
        N = N * np.where(np.sum(N * (V - V.mean(0)), axis=1) < 0, -1.0, 1.0)[:, None]
        out[b] = (V, N)
    return out


def mesh_files():
    import xml.etree.ElementTree as ET
    r = ET.parse(MJCF).getroot()
    return {x.get("name"): MJCF.parent / "assets" / x.get("file") for x in r.find("asset").findall("mesh")}


mesh_file = mesh_files()


def set_hand(m, d, q):
    d.qpos[:] = 0
    for k, v in q.items():
        d.qpos[m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"dex3_right_hand_{k}_joint")]] = v
    mj.mj_forward(m, d)


def contact_points(m, d, meshes) -> dict:
    """The pads that touch a grasped object, chosen with the normals spaces itself computes.

    1. Grasp pose: thumb_0 = 0 (the thumb opposes the gap between index and middle) and
       the other joints at a fraction f of their closing range, with f chosen so the
       closest surfaces of the thumb and the fingers' distal links are GRASP_GAP apart
       (the cube's edge, 45 mm).
    2. Candidates are face centres of each distal link (MuJoCo places the mesh at the
       body origin, so STL coordinates are link coordinates). Their normals follow
       spaces.cei.mujoco_robot_model exactly: the face normal, flipped to point away from
       the link's vertex mean -- so what is selected here is what alignment matches.
    3. Each digit's pad patch is the part of its surface within 4 mm of its closest
       approach to the opposing digit(s). A candidate is kept if its normal points at the
       opposing patch's centre (cos > COS_MIN) and it lies within PAD_DEPTH of that
       closest approach; 12 per link by farthest-point sampling.
    """
    from scipy.spatial import cKDTree

    bid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n)                 # noqa: E731
    links = {"thumb": "dex3_right_hand_thumb_2_link", "index": "dex3_right_hand_index_1_link",
             "middle": "dex3_right_hand_middle_1_link"}
    geo = {}
    for k, link in links.items():
        tm = trimesh.load(mesh_file[f"{link}_visual_0"])        # processed, as spaces loads it
        n = np.asarray(tm.face_normals)
        c = np.asarray(tm.triangles_center)
        n = n * np.where(np.sum(n * (c - tm.vertices.mean(0)), axis=1) < 0, -1.0, 1.0)[:, None]
        geo[k] = (np.asarray(tm.vertices), c, n)

    def world(f):
        set_hand(m, d, grasp_pose(f))
        out = {}
        for k, link in links.items():
            R, p = d.xmat[bid(link)].reshape(3, 3), d.xpos[bid(link)]
            V, c, n = geo[k]
            out[k] = (V @ R.T + p, c @ R.T + p, n @ R.T, R, p)
        return out

    def gap(f):
        w = world(f)
        return cKDTree(np.vstack([w["index"][0], w["middle"][0]])).query(w["thumb"][0])[0].min()

    fs = np.linspace(0.2, 1.4, 121)
    f = float(fs[np.argmin([abs(gap(x) - GRASP_GAP) for x in fs])])
    w = world(f)
    print(f"[cfg] grasp pose: closure {f:.2f} of half range, thumb-finger surface gap {1e3 * gap(f):.1f} mm")

    opp = {"thumb": np.vstack([w["index"][0], w["middle"][0]]), "index": w["thumb"][0], "middle": w["thumb"][0]}
    patch = {}
    for k in links:
        dist = cKDTree(opp[k]).query(w[k][0])[0]
        patch[k] = w[k][0][dist < dist.min() + 0.004].mean(0)
    target = {"thumb": 0.5 * (patch["index"] + patch["middle"]), "index": patch["thumb"], "middle": patch["thumb"]}
    out = {}
    for k, link in links.items():
        _, cw, nw, R, p = w[k]
        u = target[k] - cw
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        cosv = np.sum(nw * u, axis=1)
        dist = cKDTree(opp[k]).query(cw)[0]
        for cmin, depth in ((COS_MIN, PAD_DEPTH), (COS_MIN - 0.1, PAD_DEPTH + 0.004)):
            keep = (cosv > cmin) & (dist < dist.min() + depth)
            if keep.sum() >= 40:
                break
        pts = fps(geo[k][1][keep], 12)                           # link frame
        out[link] = [[round(float(v), 6) for v in q] for q in pts]
        print(f"[cfg] {link}: {keep.sum()} pad faces (cos > {cmin:.2f}, within {1e3 * depth:.0f} mm of the "
              f"closest approach) -> 12 points, mean cos {cosv[keep].mean():.2f}")
    return out


def _winding(tm, pts: np.ndarray) -> np.ndarray:
    """Generalised winding number of each point (~1 inside a closed mesh, ~0 outside)."""
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        a, b, c = (tm.vertices[tm.faces[:, k]] - p for k in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la
               + np.einsum("ij,ij->i", c, a) * lb)
        out[i] = np.sum(2 * np.arctan2(num, den)) / (4 * np.pi)
    return out


def inscribed_spheres(link: str, axis: int, n: int = 3, frac: float = 0.8, step: float = 0.0015) -> list:
    """n spheres INSIDE a hand link: along its long axis, in each of n equal segments the
    grid point farthest from the surface, radius frac x that clearance. Spheres that
    stick out of a finger push its pads off the object they should touch."""
    tm = trimesh.load(mesh_file[f"{link}_visual_0"])
    lo, hi = tm.bounds
    grid = np.stack(np.meshgrid(*[np.arange(lo[k] + step, hi[k], step) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
    grid = grid[_winding(tm, grid) > 0.5]
    clear = np.array([np.linalg.norm(tm.vertices - p, axis=1).min() for p in grid])
    edges = np.linspace(lo[axis], hi[axis], n + 1)
    out = []
    for s in range(n):
        m = (grid[:, axis] >= edges[s]) & (grid[:, axis] < edges[s + 1])
        if m.any():
            i = np.flatnonzero(m)[np.argmax(clear[m])]
            out.append([round(float(v), 4) for v in grid[i]] + [round(float(frac * clear[i]), 4)])
    return out


def penetration_points(meshes) -> dict:
    out = {}
    for link in PEN_LINKS:
        if link.startswith("dex3_"):
            out[link] = inscribed_spheres(link, 1 if "thumb" in link else 0)
            continue
        V = meshes[link][0]
        c = V.mean(0)
        u, s, vt = np.linalg.svd(V - c, full_matrices=False)
        proj = (V - c) @ vt.T
        ext = np.ptp(proj, axis=0)
        r = 0.4 * ext[1]
        n = max(1, int(round(max(ext[0] - 2 * r, 0) / (1.5 * r))) + 1)
        lo, hi = proj[:, 0].min() + r, proj[:, 0].max() - r
        ts = [0.5 * (lo + hi)] if n == 1 or hi <= lo else np.linspace(lo, hi, n)
        out[link] = [[round(float(x), 4) for x in (c + t * vt[0])] + [round(float(r), 4)] for t in ts]
    return out


def arm_home(m, d) -> dict:
    """DLS IK on the 7 arm joints for the flange pose above the workspace."""
    l7 = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "xarm7_link7")
    want_p = np.array([0.45, 0.0, 0.33])
    want_R = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])        # columns: flange x, y, z
    q = np.array([0.0, -0.3, 0.0, 0.9, 0.0, 1.2, 0.0])
    lo, hi = m.jnt_range[:7, 0], m.jnt_range[:7, 1]
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(500):
        d.qpos[:] = 0
        d.qpos[:7] = q
        mj.mj_forward(m, d)
        R = d.xmat[l7].reshape(3, 3)
        e_p = want_p - d.xpos[l7]
        e_r = 0.5 * sum(np.cross(R[:, i], want_R[:, i]) for i in range(3))
        e = np.r_[e_p, e_r]
        if np.linalg.norm(e) < 1e-6:
            break
        mj.mj_jacBody(m, d, jp, jr, l7)
        J = np.r_[jp[:, :7], jr[:, :7]]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        q = np.clip(q + dq, lo, hi)
    d.qpos[:7] = q
    mj.mj_forward(m, d)
    err = np.linalg.norm(want_p - d.xpos[l7])
    print(f"[cfg] arm_home: {np.round(q, 4).tolist()} (flange position error {1e3 * err:.3f} mm)")
    return {f"xarm7_joint{i + 1}": round(float(v), 4) for i, v in enumerate(q)}


def main() -> int:
    m = mj.MjModel.from_xml_path(str(MJCF))
    d = mj.MjData(m)
    meshes = body_meshes(m)
    names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    OUT.mkdir(parents=True, exist_ok=True)
    jc = {"hand_joints": [n for n in names if n.startswith("dex3_")],
          "arm_joints": [n for n in names if n.startswith("xarm7_")], "arm_home": arm_home(m, d)}
    files = {"joint_config.json": jc, "contact_points.json": contact_points(m, d, meshes),
             "penetration_points.json": penetration_points(meshes),
             "contact_groups.json": {"_comment": [
                 "Thumb against index + middle, matched one-to-one with the two Robotiq jaws (as for",
                 "ur7e_xhand / ur7e_wujihand); which group takes which jaw is chosen by the optimiser.",
                 "Generated by scripts/build_xarm7_dex3_1_configs.py."],
                 "groups": {"thumb": ["dex3_right_hand_thumb_2_link"],
                            "fingers": ["dex3_right_hand_index_1_link", "dex3_right_hand_middle_1_link"]}}}
    for f, blob in files.items():
        (OUT / f).write_text(json.dumps(blob, indent=2) + "\n")
    print(f"[cfg] wrote {', '.join(files)} -> {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
