#!/usr/bin/env python3
"""Write configs/cei/tidybot_leaphand/{joint_config,contact_points,contact_groups,penetration_points}.json
for the MJCF built by scripts/build_tidybot_leaphand.py (CPU only: model compile, mesh geometry, IK).

* contact_points, contact_groups: the SPACES LEAP Hand points and groups (configs/cei/ur7e_leaphand: the
  thumb against index + middle + ring). The LEAP palm subtree is copied unchanged, so the links and their
  frames are the same; the points are checked to lie as close to this model's meshes as to the UR7e-LEAP's.
* penetration_points: the LEAP spheres of ur7e_leaphand (its 7 hand links), and spheres inside the Gen3's
  half_arm_2, forearm, wrist and bracelet links in place of the UR7e's arm spheres, so the aligner keeps
  the fingers off the wrist and forearm. SPACES penalises overlapping spheres of the target itself
  (pairwise); the overlap between spheres of different links at the arm home pose and at the reach
  study's solutions is reported (it must be ~0, or the term would bend the arm at every frame).
* joint_config: the LEAP joints in the SPACES order, the Gen3 joints, and arm_home: the Gen3 pose that puts
  the hand's grasp frame (scripts/tidybot_reach.py: thumb vs fingers at a 45 mm pinch) at the source
  Franka's home TCP pose in the floor scene, the collision-free IK solution closest to the TidyBot's own
  "home" keyframe (continuous joints wrapped to -pi..pi). SPACES starts the first frame's solve there;
  spaces.sim uses it as the robot's home.

Movable variant (``--variant mobile``, configs/cei/tidybot_leaphand_mobile): the same contact points, groups and
spheres plus 5 spheres inside the base (its top half), so the hand and the forearm keep off the base; the base joints
first in arm_joints and ``base_joints`` (SPACES optimises them with the arm: align_dataset --base_weight /
--posture_weight); arm_home = the base at its starting pose + the parked robot's arm home.

    python scripts/build_tidybot_leaphand_configs.py --menagerie /tmp/menagerie [--src <source-demo dir>] [--variant mobile]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disabled")

import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
NAME = "tidybot_leaphand"
OUT = REPO / "configs" / "cei" / NAME
LEAP_CFG = REPO / "configs" / "cei" / "ur7e_leaphand"
MJCF = REPO / "assets" / NAME / "mjcf" / f"{NAME}.xml"
UR_LEAP_MJCF = REPO / "assets" / "ur7e_leaphand" / "mjcf" / "ur7e_leaphand.xml"
# Gen3 link -> (spheres along the long axis, fraction of the clearance used as the radius)
OUT_MOBILE = REPO / "configs" / "cei" / "tidybot_leaphand_mobile"
# spheres inside the base's upper half (base frame; the top plate is 0.335 m above the floor, the base +-0.241 m)
BASE_PEN = [[x, y, 0.225, 0.11] for x, y in ((0.12, 0.12), (0.12, -0.12), (-0.12, 0.12), (-0.12, -0.12), (0.0, 0.0))]
GEN3_PEN = {"gen3_half_arm_2_link": (3, 0.8), "gen3_forearm_link": (3, 0.8), "gen3_spherical_wrist_1_link": (1, 0.8),
            "gen3_spherical_wrist_2_link": (1, 0.8), "gen3_bracelet_link": (1, 0.8)}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sphere_overlaps(m, d, pen: dict) -> float:
    """Largest overlap (m) between penetration spheres of different links at the current pose."""
    pts, rad, link = [], [], []
    for body, spheres in pen.items():
        b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body)
        R, p = d.xmat[b].reshape(3, 3), d.xpos[b]
        for x, y, z, r in spheres:
            pts.append(R @ np.array([x, y, z]) + p)
            rad.append(r)
            link.append(body)
    P, r = np.array(pts), np.array(rad)
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    ov = (r[:, None] + r[None]) - D
    same = np.array(link)[:, None] == np.array(link)[None]
    ov[same] = -1.0
    return float(ov.max())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--menagerie", required=True, help="mujoco_menagerie checkout (scripts/build_tidybot_leaphand.py)")
    ap.add_argument("--src", action="append", default=[],
                    help="source-demo directories: also check the sphere overlaps along their IK (repeatable)")
    ap.add_argument("--variant", default="parked", choices=("parked", "mobile"))
    a = ap.parse_args()
    if a.variant == "mobile":
        return write_mobile(a)
    h12 = _load("h12cfg", HERE / "build_h1_2_inspire_configs.py")
    reach = _load("tbreach", HERE / "tidybot_reach.py")
    btl = reach.btl
    m = mj.MjModel.from_xml_path(str(MJCF))
    m_ur = mj.MjModel.from_xml_path(str(UR_LEAP_MJCF))
    OUT.mkdir(parents=True, exist_ok=True)

    cp = json.loads((LEAP_CFG / "contact_points.json").read_text())
    for link, pts in cp.items():
        d_tb = [h12.point_triangle_distance(np.asarray(p, float), h12.body_triangles(m, link)) for p in pts]
        d_ur = [h12.point_triangle_distance(np.asarray(p, float), h12.body_triangles(m_ur, link)) for p in pts]
        if abs(max(d_tb) - max(d_ur)) > 1e-6:
            raise SystemExit(f"FATAL: {link}: contact points {1e3 * max(d_tb):.2f} mm off this model's mesh, "
                             f"{1e3 * max(d_ur):.2f} mm off the UR7e-LEAP's")
        print(f"[cfg] {link}: {len(pts)} contact points, within {1e3 * max(d_tb):.2f} mm of the mesh (as on the UR7e-LEAP)")
    groups = json.loads((LEAP_CFG / "contact_groups.json").read_text())

    pen = {k: v for k, v in json.loads((LEAP_CFG / "penetration_points.json").read_text()).items()
           if k.startswith("leaphand_")}
    for body, (n, frac) in GEN3_PEN.items():
        pen[body] = h12.inscribed_spheres(h12.body_triangles(m, body), n, frac)
        print(f"[cfg] {body}: {len(pen[body])} spheres, radii {[s[3] for s in pen[body]]}")

    # arm_home: the grasp frame at the Franka's home TCP pose (floor scene)
    sys.path.insert(0, str(REPO / "src"))
    from spaces.sim.scene import SimScene

    fr = SimScene("franka_robotiq", "cube_in_bowl", wrist_camera=False, scene="floor")
    fr.reset(0, init_state=fr.home_state(), settle_s=0.0)
    p_t, R_t = fr.tcp_pose()
    tb = reach.TB(btl.Builder(Path(a.menagerie)), btl.PARK, btl.RISER)
    key = np.array(reach.GEN3_HOME)
    rng = np.random.default_rng(0)
    sols = []
    for k in range(60):
        q0 = key.copy() if k == 0 else rng.uniform(np.maximum(tb.lo, -math.pi), np.minimum(tb.hi, math.pi))
        for roll in (0, 1):
            Rt = R_t if roll == 0 else R_t @ np.diag([-1.0, -1.0, 1.0])
            q, e_p, e_a, _ = tb.ik(p_t, Rt, q0, iters=300)
            if e_p < 1e-3 and e_a < 1.0 and not tb.collides():
                qw = (q + math.pi) % (2 * math.pi) - math.pi
                for i in (1, 3, 5):                    # limited joints: keep their own value
                    qw[i] = q[i]
                sols.append((float(np.linalg.norm(qw - key)), qw, roll))
    if not sols:
        raise SystemExit("FATAL: no collision-free IK solution for the home pose")
    sols.sort(key=lambda s: s[0])
    dist, q_home, roll = sols[0]
    tb._set(q_home)
    p, R = tb.frame()
    print(f"[cfg] arm_home: {len(sols)} solutions; chosen {np.round(q_home, 4).tolist()} (|q - home key| {dist:.2f} rad, "
          f"roll {roll}); grasp frame {np.round(p, 4).tolist()} vs Franka TCP {np.round(p_t, 4).tolist()}")
    over = {"home": sphere_overlaps(tb.m, tb.d, pen)}
    if a.src:
        worst, n = 0.0, 0
        for _, _, traj in reach.franka_targets(a.src, 8):
            best = None
            for roll in (0, 1):
                R0 = traj[0][1] if roll == 0 else traj[0][1] @ np.diag([-1.0, -1.0, 1.0])
                q, e_p, e_a, _ = tb.ik(traj[0][0], R0, q_home, iters=300)
                if best is None or e_p + 0.002 * e_a < best[0]:
                    best = (e_p + 0.002 * e_a, roll, q)
            roll, q = best[1], best[2]
            for p_, R_, _ in traj:
                q, e_p, _, _ = tb.ik(p_, R_ if roll == 0 else R_ @ np.diag([-1.0, -1.0, 1.0]), q)
                if e_p < 5e-3:
                    worst, n = max(worst, sphere_overlaps(tb.m, tb.d, pen)), n + 1
        over[f"{n} demo frames"] = worst
    jc = json.loads((LEAP_CFG / "joint_config.json").read_text())
    joint_config = {"hand_joints": jc["hand_joints"], "arm_joints": list(btl.ARM_JOINTS),
                    "arm_home": {j: round(float(v), 6) for j, v in zip(btl.ARM_JOINTS, q_home)}}
    for f, blob in (("joint_config.json", joint_config), ("contact_points.json", cp), ("contact_groups.json", groups),
                    ("penetration_points.json", pen)):
        (OUT / f).write_text(json.dumps(blob, indent=2) + "\n")
    print(f"[cfg] penetration spheres, largest overlap between links: "
          f"{', '.join(f'{k} {1e3 * v:.1f} mm' for k, v in over.items())}")
    print(f"[cfg] wrote joint_config, contact_points, contact_groups, penetration_points -> {OUT.relative_to(REPO)}")
    return 0


def write_mobile(a) -> int:
    """configs/cei/tidybot_leaphand_mobile from the parked robot's configs (which must exist)."""
    reach = _load("tbreach", HERE / "tidybot_reach.py")
    btl = reach.btl
    src = {f: json.loads((OUT / f).read_text()) for f in ("joint_config.json", "contact_points.json",
                                                         "contact_groups.json", "penetration_points.json")}
    m = mj.MjModel.from_xml_path(str(REPO / "assets" / btl.NAME_MOBILE / "mjcf" / f"{btl.NAME_MOBILE}.xml"))
    joints = {mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)}
    if not set(btl.BASE_JOINTS) <= joints:
        raise SystemExit(f"FATAL: {btl.NAME_MOBILE}'s model lacks {set(btl.BASE_JOINTS) - joints}")
    jc = src["joint_config.json"]
    park = dict(zip(btl.BASE_JOINTS, (0.0, 0.0, 0.0)))     # the joints are relative to the park pose
    joint_config = {"hand_joints": jc["hand_joints"], "arm_joints": [*btl.BASE_JOINTS, *jc["arm_joints"]],
                    "base_joints": list(btl.BASE_JOINTS), "arm_home": {**park, **jc["arm_home"]}}
    pen = {**src["penetration_points.json"], "tidybot_base": BASE_PEN}
    # sphere overlaps between links (the base's spheres included) at the home pose and along demo IK, on the
    # parked model: its base sits where the movable one starts
    tb = reach.TB(btl.Builder(Path(a.menagerie)), btl.PARK, btl.RISER)
    q_home = np.array([jc["arm_home"][j] for j in btl.ARM_JOINTS])
    tb._set(q_home)
    over = {"home": sphere_overlaps(tb.m, tb.d, pen)}
    if a.src:
        worst, n = 0.0, 0
        for _, _, traj in reach.franka_targets(a.src, 8):
            q = q_home
            for p_, R_, _ in traj:
                q, e_p, _, _ = tb.ik(p_, R_, q)
                if e_p < 5e-3:
                    worst, n = max(worst, sphere_overlaps(tb.m, tb.d, pen)), n + 1
        over[f"{n} demo frames"] = worst
    OUT_MOBILE.mkdir(parents=True, exist_ok=True)
    for f, blob in (("joint_config.json", joint_config), ("contact_points.json", src["contact_points.json"]),
                    ("contact_groups.json", src["contact_groups.json"]), ("penetration_points.json", pen)):
        (OUT_MOBILE / f).write_text(json.dumps(blob, indent=2) + "\n")
    print(f"[cfg] {btl.NAME_MOBILE}: base joints {list(btl.BASE_JOINTS)} first of {len(joint_config['arm_joints'])} "
          f"arm joints; {sum(len(v) for v in pen.values())} spheres (5 in the base); largest overlap between links: "
          + ", ".join(f"{k} {1e3 * v:.1f} mm" for k, v in over.items()))
    print(f"[cfg] wrote -> {OUT_MOBILE.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
