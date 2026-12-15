#!/usr/bin/env python
"""Build the reference appearance that render_orbit_video.py applies to UR7e and XHand.

UR7e: Universal Robots' official ROS 2 description lists the UR5e visual meshes for the
UR7e (config/ur7e/visual_parameters.yaml). Those COLLADA files colour each link with four
materials (LinkGrey, JointGrey, Black, URBlue). Our asset's OBJ copies have the same
triangles but lost the materials, so MuJoCo draws the arm in one grey. This script splits
each .dae by material into OBJ parts (same frame as our OBJs, checked below).

XHand: the official XHAND1 URDF ver 1.3 package (30 visual meshes: dark body parts and
white back covers). Its palm frame differs from our model's ("updated coordinate systems"),
so the frame change is found by matching the palm meshes. Each official mesh is then
attached to the body of our model that carries that link, at a fixed offset; the script
checks that the offset stays fixed over random hand poses, so the meshes follow our
kinematics (and the retargeted joint angles) without drifting.

Output: appearance.json, ur7e_parts/*.obj, xhand1_v1.3/ next to this file. The tracked
assets are not modified; the renderer applies this to its own copy of the model.

    python assets/ur7e_xhand/sim_appearance/prepare_appearance.py --xhand_zip "XHAND1_URDF_ver 1.3.zip"

Needs git and network access (the UR description is fetched) and pycollada.
"""
from __future__ import annotations

import itertools
import json
import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import collada
import mujoco
import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
SRC = Path("/tmp/appearance")
ASSET = REPO / "assets/ur7e_xhand/mjcf/assets"
OUR_MJCF = REPO / "assets/ur7e_xhand/mjcf/ur7e_xhand.xml"
UR_SRC = ("https://github.com/UniversalRobots/Universal_Robots_ROS2_Description",
          "Universal_Robots_ROS2_Description", ["config/ur7e", "meshes/ur5e/visual"])
XH_ZIP = None                           # the official "XHAND1_URDF_ver 1.3.zip" (--xhand_zip)
XH_ROOT = "XHAND1_URDF_ver 1.3/xhand1_right"
PREFIX = "xhand_"                      # our model's name prefix for hand bodies/joints
PALM = "right_hand_link"


def fetch(url, name, paths):
    d = SRC / name
    if not d.exists():
        SRC.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url + ".git", str(d)],
                       check=True)
    subprocess.run(["git", "-C", str(d), "sparse-checkout", "set", "--no-cone", *paths], check=True)
    sha = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    return d, sha


def hexrgb(rgb):
    return "#" + "".join(f"{round(float(c) * 255):02X}" for c in rgb[:3])


def write_obj(path, V, VI, N=None, NI=None):
    used, inv = np.unique(VI.ravel(), return_inverse=True)
    lines = [f"v {p[0]:.8g} {p[1]:.8g} {p[2]:.8g}" for p in V[used]]
    fv = inv.reshape(-1, 3) + 1
    if N is not None:
        usedn, invn = np.unique(NI.ravel(), return_inverse=True)
        lines += [f"vn {n[0]:.6g} {n[1]:.6g} {n[2]:.6g}" for n in N[usedn]]
        fn = invn.reshape(-1, 3) + 1
        lines += [f"f {a[0]}//{b[0]} {a[1]}//{b[1]} {a[2]}//{b[2]}" for a, b in zip(fv, fn)]
    else:
        lines += [f"f {a[0]} {a[1]} {a[2]}" for a in fv]
    path.write_text("\n".join(lines) + "\n")
    return V[used]


def same_geometry(Va, Vb, na, nb):
    d1, _ = cKDTree(Vb).query(Va)
    d2, _ = cKDTree(Va).query(Vb)
    worst = float(max(d1.max(), d2.max()))
    return na == nb and worst < 1e-6, worst


# --------------------------------------------------------------------------- UR7e
def ur7e_parts(ur_dir):
    yaml.SafeLoader.add_constructor("!degrees", lambda l, n: math.radians(float(l.construct_scalar(n))))
    vis = yaml.safe_load((ur_dir / "config/ur7e/visual_parameters.yaml").read_text())["mesh_files"]
    parts_dir = OUT / "ur7e_parts"
    parts_dir.mkdir(exist_ok=True)
    materials, parts = {}, {}
    for link, entry in vis.items():
        rel = entry["visual"]["mesh"]["path"]
        name = Path(rel).stem
        dae = collada.Collada(str(ur_dir / rel))
        for m in dae.materials:
            e = m.effect
            spec = e.specular if isinstance(e.specular, tuple) else (0.0, 0.0, 0.0, 1.0)
            materials[m.name] = dict(rgba=[round(float(c), 4) for c in e.diffuse[:3]] + [1.0],
                                     specular=round(float(np.mean(spec[:3])), 4), hex=hexrgb(e.diffuse))
        groups = {}
        for bg in dae.scene.objects("geometry"):
            for prim in bg.primitives():
                if isinstance(prim, collada.polylist.BoundPolylist):
                    prim = prim.triangleset()
                if not isinstance(prim, collada.triangleset.BoundTriangleSet) or len(prim) == 0:
                    continue
                groups.setdefault(prim.material.name, []).append(prim)
        ours = trimesh.load(ASSET / f"ur7e/visual/{name}.obj", force="mesh", process=False)
        out, verts, ntri = [], [], 0
        for mat, prims in groups.items():
            V = np.concatenate([p.vertex for p in prims])
            offs = np.cumsum([0] + [len(p.vertex) for p in prims[:-1]])
            VI = np.concatenate([p.vertex_index + o for p, o in zip(prims, offs)])
            has_n = all(p.normal is not None and p.normal_index is not None for p in prims)
            N = NI = None
            if has_n:
                N = np.concatenate([p.normal for p in prims])
                noffs = np.cumsum([0] + [len(p.normal) for p in prims[:-1]])
                NI = np.concatenate([p.normal_index + o for p, o in zip(prims, noffs)])
            f = parts_dir / f"{name}_{mat}.obj"
            verts.append(write_obj(f, V, VI, N, NI))
            ntri += len(VI)
            out.append(dict(material=mat, file=str(f.relative_to(OUT)), triangles=int(len(VI)), normals=has_n))
        ok, worst = same_geometry(np.concatenate(verts), ours.vertices, ntri, len(ours.faces))
        if not ok:
            raise SystemExit(f"{name}: official mesh does not match our OBJ, refusing to swap it")
        parts[name] = out
    print(f"[ur7e] {sum(len(v) for v in parts.values())} coloured parts from {len(parts)} official link meshes, "
          f"geometry identical to ours; materials {[(k, v['hex']) for k, v in materials.items()]}")
    return materials, parts


# --------------------------------------------------------------------------- XHand v1.3
def T_of(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = Rot.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def f3(s):
    return np.array([float(x) for x in (s or "0 0 0").split()])


class Urdf:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.J, self.vis = {}, {}
        for j in root.iter("joint"):
            o, a, lim = j.find("origin"), j.find("axis"), j.find("limit")
            self.J[j.get("name")] = dict(
                type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                T=T_of(f3(o.get("xyz")), f3(o.get("rpy"))) if o is not None else np.eye(4),
                axis=f3(a.get("xyz")) if a is not None else None,
                lim=(float(lim.get("lower")), float(lim.get("upper"))) if lim is not None and lim.get("lower") else None)
        for link in root.iter("link"):
            v = link.find("visual")
            if v is None or v.find("geometry/mesh") is None:
                continue
            o, c = v.find("origin"), v.find("material/color")
            self.vis[link.get("name")] = dict(
                mesh=Path(v.find("geometry/mesh").get("filename")).name,
                T=T_of(f3(o.get("xyz")), f3(o.get("rpy"))) if o is not None else np.eye(4),
                rgba=[float(x) for x in c.get("rgba").split()] if c is not None else [0.8, 0.8, 0.8, 1.0])
        self.child = {j["child"]: (n, j) for n, j in self.J.items()}
        self.revolute = [n for n, j in self.J.items() if j["type"] == "revolute"]

    def fk(self, q):
        """Link poses in the palm frame."""
        out = {}

        def pose(link):
            if link in out:
                return out[link]
            if link not in self.child:
                out[link] = np.eye(4)
                return out[link]
            n, j = self.child[link]
            T = pose(j["parent"]) @ j["T"]
            if j["type"] in ("revolute", "continuous"):
                R = np.eye(4)
                R[:3, :3] = Rot.from_rotvec(j["axis"] * q.get(n, 0.0)).as_matrix()
                T = T @ R
            out[link] = T
            return T

        for link in self.vis:
            pose(link)
        return out


class OurHand:
    """Our MJCF hand, poses relative to its palm body."""

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(OUR_MJCF))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.jadr, self.jrange = {}, {}
        for j in range(m.njnt):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if n.startswith(PREFIX):
                self.jadr[n[len(PREFIX):]] = int(m.jnt_qposadr[j])
                self.jrange[n[len(PREFIX):]] = tuple(float(x) for x in m.jnt_range[j])
        self.bodies = {(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")[len(PREFIX):]: b
                       for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(PREFIX)}

    def poses(self, q):
        m, d = self.m, self.d
        d.qpos[:] = 0
        for n, v in q.items():
            d.qpos[self.jadr[n]] = v
        mujoco.mj_kinematics(m, d)
        T = {}
        for n, b in self.bodies.items():
            X = np.eye(4)
            X[:3, :3] = d.xmat[b].reshape(3, 3)
            X[:3, 3] = d.xpos[b]
            T[n] = X
        Pi = np.linalg.inv(T[PALM])
        return {n: Pi @ X for n, X in T.items()}

    def palm_vertices(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        mujoco.mj_kinematics(m, d)
        pb = self.bodies[PALM]
        R, p = d.xmat[pb].reshape(3, 3), d.xpos[pb]
        V = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == pb and m.geom_group[g] == 2 and m.geom_dataid[g] >= 0:
                did = m.geom_dataid[g]
                a, n = m.mesh_vertadr[did], m.mesh_vertnum[did]
                w = d.geom_xpos[g] + m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T
                V.append((w - p) @ R)
        return np.concatenate(V)


def signed_permutations():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                M[i, j] = s
            if np.linalg.det(M) > 0:
                yield M


def xhand_v13():
    base = SRC / "xhand1_v13"
    if not (base / XH_ROOT).exists():
        base.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(XH_ZIP) as z:
            z.extractall(base)
    root = base / XH_ROOT
    U = Urdf(root / "urdf/xhand_right.urdf")
    ours = OurHand()
    meshes = {L: trimesh.load(root / "meshes" / v["mesh"], process=False) for L, v in U.vis.items()}

    # 1) palm frame change: the proper axis rotation that lays the official palm on ours
    ours_palm = cKDTree(ours.palm_vertices())
    palm13 = (U.vis[PALM]["T"][:3, :3] @ meshes[PALM].vertices.T).T + U.vis[PALM]["T"][:3, 3]
    scored = sorted((float(np.median(ours_palm.query(palm13 @ M.T)[0])), i, M)
                    for i, M in enumerate(signed_permutations()))
    best, _, M = scored[0]
    G = np.eye(4)
    G[:3, :3] = M
    print(f"[xhand] palm frame change official -> ours: {M.astype(int).tolist()} "
          f"(palm surface median gap {best * 1000:.3f} mm; next best {scored[1][0] * 1000:.1f} mm)")

    # 2) per-joint direction: does the same angle move the same way in both models?
    carriers = {}
    for L in U.vis:
        c = L
        while c not in ours.bodies:
            n, j = U.child[c]
            if j["type"] != "fixed":
                raise SystemExit(f"{L}: no matching body in our model")
            c = j["parent"]
        carriers[L] = c
    sign = {}
    for n in U.revolute:
        lo, hi = ours.jrange[n]
        a = 0.6 * (hi if abs(hi) > abs(lo) else lo)
        O = ours.poses({n: a})
        gaps = {}
        for s in (1, -1):
            P = U.fk({n: s * a})
            gaps[s] = max(np.linalg.norm(O[c][:3, 3] - (G @ P[c])[:3, 3]) for c in set(carriers.values()))
        sign[n] = min(gaps, key=gaps.get)
    flipped = [n for n, s in sign.items() if s < 0]
    print(f"[xhand] joints whose angle turns the opposite way in the official model: {flipped or 'none'}")

    # 3) fixed offset of each official mesh on the body that carries it, checked over random poses
    P0, O0 = U.fk({}), ours.poses({})
    rel = {L: np.linalg.inv(O0[c]) @ G @ P0[L] @ U.vis[L]["T"] for L, c in carriers.items()}
    rng = np.random.default_rng(0)
    worst_p, worst_r = 0.0, 0.0
    for _ in range(60):
        q = {}
        for n in U.revolute:
            lo, hi = ours.jrange[n]
            l13, h13 = U.J[n]["lim"]
            l13, h13 = sorted((sign[n] * l13, sign[n] * h13))
            q[n] = rng.uniform(max(lo, l13), min(hi, h13))
        O, P = ours.poses(q), U.fk({n: sign[n] * v for n, v in q.items()})
        for L, c in carriers.items():
            X = np.linalg.inv(O[c]) @ G @ P[L] @ U.vis[L]["T"]
            worst_p = max(worst_p, np.linalg.norm(X[:3, 3] - rel[L][:3, 3]) * 1000)
            worst_r = max(worst_r, np.degrees(Rot.from_matrix(rel[L][:3, :3].T @ X[:3, :3]).magnitude()))
    print(f"[xhand] {len(rel)} official meshes on {len(set(carriers.values()))} bodies of ours; mesh offset drift "
          f"over 60 random poses: max {worst_p:.4f} mm, {worst_r:.4f} deg")
    if worst_p > 0.5 or worst_r > 0.2:
        raise SystemExit("official meshes would drift relative to our links; kinematics do not match")

    # 4) shape agreement at zero pose (official parts of one body vs our single mesh)
    m, d = ours.m, ours.d
    mujoco.mj_resetData(m, d)
    mujoco.mj_kinematics(m, d)
    gaps = []
    for c in sorted(set(carriers.values())):
        b = ours.bodies[c]
        mine = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b and m.geom_group[g] == 2 and m.geom_dataid[g] >= 0:
                did = m.geom_dataid[g]
                a, n = m.mesh_vertadr[did], m.mesh_vertnum[did]
                w = d.geom_xpos[g] + m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T
                mine.append((w - d.xpos[b]) @ d.xmat[b].reshape(3, 3))
        theirs = np.concatenate([meshes[L].vertices @ rel[L][:3, :3].T + rel[L][:3, 3]
                                 for L in rel if carriers[L] == c])
        gaps.append((c, float(np.median(cKDTree(np.concatenate(mine)).query(theirs)[0])) * 1000))
    print("[xhand] official vs our mesh surface, median gap per body (mm): "
          + ", ".join(f"{c.replace('right_hand_', '')} {g:.2f}" for c, g in gaps))

    # 5) copy the meshes, record placement and colours
    dst = OUT / "xhand1_v1.3"
    (dst / "meshes").mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "urdf/xhand_right.urdf", dst / "xhand_right.urdf")
    links = {}
    for L, T in rel.items():
        f = dst / "meshes" / U.vis[L]["mesh"]
        shutil.copy2(root / "meshes" / U.vis[L]["mesh"], f)
        q = Rot.from_matrix(T[:3, :3]).as_quat()                 # x y z w
        links[L] = dict(body=PREFIX + carriers[L], file=str(f.relative_to(OUT)),
                        pos=[round(float(x), 9) for x in T[:3, 3]],
                        quat=[round(float(x), 9) for x in (q[3], q[0], q[1], q[2])],
                        rgba=[round(float(x), 4) for x in U.vis[L]["rgba"]],
                        triangles=int(len(meshes[L].faces)))
    tri = sum(v["triangles"] for v in links.values())
    colours = sorted({hexrgb(v["rgba"]) for v in links.values()})
    m2 = mujoco.MjModel.from_xml_string(f'<mujoco><asset><mesh name="p" file="{OUT / links[PALM]["file"]}"/>'
                                        '</asset><worldbody><geom type="mesh" mesh="p"/></worldbody></mujoco>')
    print(f"[xhand] copied {len(links)} official meshes ({tri} triangles), colours {colours}; "
          f"MuJoCo load check palm: {m2.mesh_vertnum[0]} vertices, {m2.mesh_facenum[0]} faces")
    watertight = sum(mm.is_watertight for mm in meshes.values())
    limits = {n: dict(official=U.J[n]["lim"], ours=ours.jrange[n]) for n in U.revolute}
    return dict(source=dict(file=XH_ZIP.name, urdf=f"{XH_ROOT}/urdf/xhand_right.urdf", version="1.3"),
                frame_change=M.astype(int).tolist(), joint_sign=sign, links=links, limits=limits,
                open_meshes=len(meshes) - watertight,
                checks=dict(palm_gap_mm=round(best * 1000, 4), drift_mm=round(worst_p, 4), drift_deg=round(worst_r, 4)))


def main():
    import argparse

    global XH_ZIP
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xhand_zip", type=Path, required=True,
                    help='the official XHAND1 URDF package, "XHAND1_URDF_ver 1.3.zip"')
    XH_ZIP = ap.parse_args().xhand_zip.expanduser().resolve()
    ur_dir, ur_sha = fetch(*UR_SRC)
    materials, parts = ur7e_parts(ur_dir)
    xhand = xhand_v13()
    app = dict(ur7e=dict(source=dict(repo=UR_SRC[0], commit=ur_sha,
                                     files="config/ur7e/visual_parameters.yaml -> meshes/ur5e/visual/*.dae"),
                         materials=materials, parts=parts),
               xhand=xhand)
    (OUT / "appearance.json").write_text(json.dumps(app, indent=2))
    print(f"[done] wrote {OUT / 'appearance.json'}, {OUT / 'ur7e_parts'}/, {OUT / 'xhand1_v1.3'}/")


if __name__ == "__main__":
    main()
