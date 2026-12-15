#!/usr/bin/env python3
"""Reach study for the parked TidyBot + LEAP Hand (scripts/build_tidybot_leaphand.py) as a SPACES target.

CPU only (MuJoCo compile, FK, damped-least-squares IK; MUJOCO_GL=disabled). For each candidate park pose
of the base (centre x, y, heading) and arm riser height, solve IK of the 7 Gen3 joints so the LEAP Hand's
grasp frame follows the Franka TCP of source demos, frame by frame (warm-started), and count
the frames reached:
  strict  position within 5 mm and orientation within 5 deg (approach and closing axis; either roll,
          i.e. the thumb on either jaw's side)
  axis    position within 5 mm and the closing axis within 10 deg, the approach free (the same grasp
          taken from another direction, e.g. from the robot's side instead of from above)
Both also require that no arm or hand collision mesh penetrates the floor or the base by more than 2 mm
(MuJoCo collision). The scene is the table-less one (spaces.sim.scene, SPACES_SIM_SCENE=floor): the objects
and the robot on the floor, z = 0; the parked base must stay clear of every object layout.

The hand is held in the SPACES LEAP grasp: the median closed posture of the SPACES alignment of a DROID
demo to ur7e_leaphand (SPACES/data/droid_cei_intermediate, read only), moved along the line to that
demo's open posture until the thumb's contact points are 45 mm from the fingers'. Grasp frame: origin
the midpoint of the thumb's and the fingers' contact-point centroids (configs/cei/ur7e_leaphand), x the
closing axis (thumb -> fingers), z the approach (flange -> origin, made orthogonal to x).
Frames per episode: every --every-th, plus the grasp (first closed) and release (last closed) frames,
closed as in scripts/filter_final_data.py (above the midpoint of the episode's gripper range).

    python scripts/tidybot_reach.py --src /tmp/h12/src --src /tmp/h12/src60 --menagerie /tmp/menagerie --grid coarse
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import itertools
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disabled")

import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
_spec = importlib.util.spec_from_file_location("btl", HERE / "build_tidybot_leaphand.py")
btl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(btl)

CP = REPO / "configs" / "cei" / "ur7e_leaphand" / "contact_points.json"
# The SPACES LEAP Hand grasp, from the DROID episode Sun_Jun_11_14:38:15_2023 retargeted to ur7e_leaphand
# (316 frames): the hand joints at the first frame (open) and their median over the 160 frames with the
# source gripper more than 0.7 closed (the pinch).
LEAP_JOINTS = ["leaphand_1", "leaphand_0", "leaphand_2", "leaphand_3", "leaphand_5", "leaphand_4", "leaphand_6",
               "leaphand_7", "leaphand_9", "leaphand_8", "leaphand_10", "leaphand_11", "leaphand_12", "leaphand_13",
               "leaphand_14", "leaphand_15"]
LEAP_OPEN = [0.2778197228908539, 0.19087444245815277, 0.41743484139442444, 0.4275665283203125, 0.36492422223091125,
             -0.13755862414836884, 0.396727055311203, 0.39423900842666626, 0.3241662383079529, -0.30220678448677063,
             0.368211954832077, 0.3544793426990509, 0.3862120807170868, 0.03291681036353111, 0.32613644003868103,
             0.3115141987800598]
LEAP_PINCH = [1.0359282493591309, 0.6462381184101105, 0.8055896759033203, 0.12205814942717552, 0.9622456133365631,
              0.08631667494773865, 0.8662760853767395, 0.24917804449796677, 1.7727625966072083, -0.5785963237285614,
              -0.10290434211492538, -0.1821530982851982, 1.8490087985992432, 0.06680243462324142, 0.6895972490310669,
              -0.5975193977355957]
FINGERS = ("leaphand_fingertip", "leaphand_fingertip_2", "leaphand_fingertip_3")
GEN3_HOME = (0.0, 0.26179939, 3.14159265, -2.26892803, 0.0, 0.95993109, 1.57079633)   # tidybot.xml's "home" key
THUMB = "leaphand_thumb_fingertip"
GAP = 0.045
# Where the objects can be (spaces.sim.tasks: WORKSPACE_X/Y, Task._separated keeps centres r/2 inside, the
# widest objects are the plate, r 0.09, and the bowl, r 0.082): x 0.335 .. 0.685, y -0.285 .. 0.285; with a
# 2.5 cm margin the parked base's footprint (+-0.241 m) must not enter this box
OBJECTS = ((0.31, -0.31), (0.71, 0.31))
BASE_HALF = 0.241


def pinch_posture():
    """(joint names, open posture, closed posture) of the SPACES LEAP grasp (LEAP_JOINTS, LEAP_OPEN, LEAP_PINCH)."""
    return list(LEAP_JOINTS), np.array(LEAP_OPEN), np.array(LEAP_PINCH)


class TB:
    def __init__(self, builder, park, riser: float):
        root = builder.build(park=park, riser=riser)
        world = root.find("worldbody")
        ET.SubElement(world, "geom", name="reach_floor", type="plane", pos="0 0 0", size="4 4 0.05")
        self.m = mj.MjModel.from_xml_string(btl.xml_string(root, builder))
        self.d = mj.MjData(self.m)
        m = self.m
        jid = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, j) for j in btl.ARM_JOINTS]
        self.arm_q = np.array([m.jnt_qposadr[j] for j in jid])
        self.arm_v = np.array([m.jnt_dofadr[j] for j in jid])
        self.lo, self.hi = m.jnt_range[jid, 0].copy(), m.jnt_range[jid, 1].copy()
        self.tool = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "gen3_tool0")
        self.base = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "tidybot_base")
        names, q_open, q_closed = pinch_posture()
        self.hand_q = np.array([m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, j)] for j in names])
        hid = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, j) for j in names]
        self.hlo, self.hhi = m.jnt_range[hid, 0], m.jnt_range[hid, 1]
        cp = json.load(open(CP))
        self.cp = {k: (mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, k), np.asarray(v, float)) for k, v in cp.items()}
        self.table = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "reach_floor")}
        static_robot = {g for g in range(m.ngeom) if m.body_weldid[m.geom_bodyid[g]] == 0
                        and m.geom_bodyid[g] != 0 and g not in self.table}
        self.obstacles = self.table | static_robot
        self.moving = {g for g in range(m.ngeom) if m.body_weldid[m.geom_bodyid[g]] != 0}
        # the shoulder turns on the static arm base and touches it at the mount: not a collision
        self.allowed = {(mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "gen3_shoulder_link"),
                         mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "gen3_base_link"))}
        best = None
        for s in np.linspace(0.0, 1.4, 141):
            q = np.clip(q_open + s * (q_closed - q_open), self.hlo, self.hhi)
            self.pinch = q
            self._set(np.zeros(7))
            t, f = self._pads()
            gap = float(np.linalg.norm(f - t))
            if best is None or abs(gap - GAP) < best[0]:
                best = (abs(gap - GAP), s, q, gap)
        self.pinch_s, self.pinch, self.pinch_gap = best[1], best[2], best[3]
        self._set(np.zeros(7))
        self.local = self._frame_local()

    def _set(self, q_arm):
        d = self.d
        d.qpos[:] = 0
        d.qpos[self.arm_q] = q_arm
        d.qpos[self.hand_q] = self.pinch
        mj.mj_kinematics(self.m, d)
        mj.mj_comPos(self.m, d)

    def _pts(self, link):
        b, P = self.cp[link]
        return P @ self.d.xmat[b].reshape(3, 3).T + self.d.xpos[b]

    def _pads(self):
        t = self._pts(THUMB).mean(0)
        f = np.concatenate([self._pts(k) for k in FINGERS]).mean(0)
        return t, f

    def _frame_local(self):
        t, f = self._pads()
        o = 0.5 * (t + f)
        x = (f - t) / np.linalg.norm(f - t)
        Rw, pw = self.d.xmat[self.tool].reshape(3, 3), self.d.xpos[self.tool]
        z = o - pw
        z -= (z @ x) * x
        z /= np.linalg.norm(z)
        R = np.c_[x, np.cross(z, x), z]
        return Rw.T @ (o - pw), Rw.T @ R

    def frame(self):
        Rw, pw = self.d.xmat[self.tool].reshape(3, 3), self.d.xpos[self.tool]
        return pw + Rw @ self.local[0], Rw @ self.local[1]

    def collides(self) -> bool:
        mj.mj_collision(self.m, self.d)
        gb = self.m.geom_bodyid
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.dist > -0.002:
                continue
            g1, g2 = c.geom1, c.geom2
            if (g1 in self.moving and g2 in self.obstacles) or (g2 in self.moving and g1 in self.obstacles):
                pair = (int(gb[g1]), int(gb[g2]))
                if pair in self.allowed or pair[::-1] in self.allowed:
                    continue
                return True
        return False

    def ik(self, p_t, R_t, q0, axis_only=False, w_rot=0.3, iters=60):
        q = np.clip(q0.copy(), self.lo, self.hi)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            self._set(q)
            p, R = self.frame()
            e_p = p_t - p
            if axis_only:
                e_r = np.cross(R[:, 0], R_t[:, 0])
            else:
                e_r = 0.5 * sum(np.cross(R[:, i], R_t[:, i]) for i in range(3))
            if np.linalg.norm(e_p) < 2e-4 and np.linalg.norm(e_r) < 2e-3:
                break
            mj.mj_jac(self.m, self.d, jp, jr, p, self.tool)
            J = np.r_[jp[:, self.arm_v], w_rot * jr[:, self.arm_v]]
            e = np.r_[e_p, w_rot * e_r]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        self._set(q)
        p, R = self.frame()
        ang = math.degrees(math.acos(np.clip((np.trace(R.T @ R_t) - 1) / 2, -1, 1)))
        ax = math.degrees(math.acos(np.clip(abs(float(R[:, 0] @ R_t[:, 0])), -1, 1)))
        return q, float(np.linalg.norm(p_t - p)), ang, ax

    def base_blocked(self) -> bool:
        """The parked base's footprint inside the region the objects can occupy (OBJECTS)."""
        c = self.d.xpos[self.base][:2]
        R = self.d.xmat[self.base].reshape(3, 3)[:2, :2]
        corners = np.array([c + R @ np.array(v) for v in itertools.product((-BASE_HALF, BASE_HALF), repeat=2)])
        lo, hi = corners.min(0), corners.max(0)
        (ox0, oy0), (ox1, oy1) = OBJECTS
        return bool(lo[0] < ox1 and hi[0] > ox0 and lo[1] < oy1 and hi[1] > oy0)


def franka_targets(dirs, every: int):
    """Per episode: (name, task, [(p, R, kind)]) of the Franka TCP (z approach, x jaw closing axis);
    kind 'grasp' / 'release' for the first / last closed frame, else 'carry'."""
    sys.path.insert(0, str(REPO / "src"))
    from spaces.sim.scene import SimScene

    sc, out = {}, []
    files = sorted(f for d in dirs for f in glob.glob(str(Path(d) / "*.json")))
    for f in files:
        blob = json.load(open(f))
        task = blob["sim"]["task"]
        if task not in sc:
            sc[task] = SimScene("franka_robotiq", task, wrist_camera=False)
        s = sc[task]
        frames = blob["frames"]
        g = np.array([fr["gripper_position"] for fr in frames])
        ci = np.flatnonzero(g > g.min() + 0.5 * (g.max() - g.min()))
        idx = sorted(set(range(0, len(frames), every)) | {int(ci[0]), int(ci[-1])})
        traj = []
        for i in idx:
            s.data.qpos[s.arm_qadr] = frames[i]["joint_positions"]
            mj.mj_kinematics(s.model, s.data)
            p, R = s.tcp_pose()
            kind = "grasp" if i == ci[0] else "release" if i == ci[-1] else "carry"
            traj.append((p.copy(), R.copy(), kind))
        out.append((Path(f).stem, task, traj))
    return out


def run_mount(builder, targets, park, riser, seeds=8):
    tb = TB(builder, park, riser)
    if tb.base_blocked():
        return {"blocked": True}
    rng = np.random.default_rng(0)
    res = {}
    for mode in ("strict", "axis"):
        axis_only = mode == "axis"
        n_ok = n_tot = 0
        ep = {"grasp": [], "release": [], "both": [], "full": []}
        per_task = {}
        for _, task, traj in targets:
            p0, R0, _ = traj[0]
            best = None
            for roll in (0, 1):
                Rt = R0 if roll == 0 else R0 @ np.diag([-1.0, -1.0, 1.0])
                for k in range(seeds):
                    q0 = rng.uniform(np.maximum(tb.lo, -math.pi), np.minimum(tb.hi, math.pi)) if k else \
                        np.array(GEN3_HOME)
                    q, e_p, e_a, e_x = tb.ik(p0, Rt, q0, axis_only=axis_only, iters=200)
                    score = e_p + 0.002 * (e_x if axis_only else e_a) + (1.0 if tb.collides() else 0.0)
                    if best is None or score < best[0]:
                        best = (score, roll, q)
            roll, q = best[1], best[2]
            oks = {}
            n_ep = 0
            for p, R, kind in traj:
                Rt = R if roll == 0 else R @ np.diag([-1.0, -1.0, 1.0])
                q, e_p, e_a, e_x = tb.ik(p, Rt, q, axis_only=axis_only)
                ok = e_p < 0.005 and (e_x < 10.0 if axis_only else e_a < 5.0) and not tb.collides()
                n_ep += ok
                if kind != "carry":
                    oks[kind] = ok
            n_ok += n_ep
            n_tot += len(traj)
            g, r = oks.get("grasp", False), oks.get("release", False)
            ep["grasp"].append(g)
            ep["release"].append(r)
            ep["both"].append(g and r)
            ep["full"].append(n_ep == len(traj))
            per_task.setdefault(task, []).append(g and r)
        res[mode] = {"frames": n_ok / n_tot, **{k: float(np.mean(v)) for k, v in ep.items()},
                     "both_per_task": {t: int(sum(v)) for t, v in per_task.items()}}
    res.update(pinch_gap_mm=round(1e3 * tb.pinch_gap, 1), pinch_s=round(float(tb.pinch_s), 2))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", action="append", required=True, help="a directory of source-demo jsons (repeatable)")
    ap.add_argument("--menagerie", required=True, help="mujoco_menagerie checkout at build_tidybot_leaphand.COMMIT")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--grid", default="coarse", choices=("coarse", "one"))
    ap.add_argument("--park", default="", help="x,y,heading_deg,riser for --grid one")
    ap.add_argument("--part", default="0/1", help="k/n: evaluate every n-th grid point from the k-th")
    ap.add_argument("--json", default="", help="append results as json lines to this file")
    a = ap.parse_args()
    builder = btl.Builder(Path(a.menagerie))
    targets = franka_targets(a.src, a.every)
    allp = np.concatenate([[p for p, _, _ in t] for _, _, t in targets])
    print(f"[reach] {len(targets)} episodes, {len(allp)} frames; Franka TCP x {allp[:, 0].min():.2f}..{allp[:, 0].max():.2f} "
          f"y {allp[:, 1].min():.2f}..{allp[:, 1].max():.2f} z {allp[:, 2].min():.3f}..{allp[:, 2].max():.3f}", flush=True)
    if a.grid == "one":
        grid = [tuple(float(v) for v in a.park.split(","))]
    else:
        # Behind the objects, where the Franka stands (the base's front edge at most x 0.31; in front it
        # would block ext2, which looks at the objects from x 1.25); heading 0 (a turned square base
        # sticks out further). Riser 0 = the TidyBot as built.
        grid = [(x, y, 0.0, r) for r in (0.0, 0.10) for y in (0.0, -0.10, 0.10)
                for x in (-0.12, -0.08, -0.04, 0.0, 0.03, 0.06)]
    k, n = (int(v) for v in a.part.split("/"))
    for x, y, h, r in grid[k::n]:
        res = run_mount(builder, targets, (x, y, h), r)
        line = {"park": [x, y, h], "riser": r, **res}
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps(line) + "\n")
        if res.get("blocked"):
            print(f"[reach] base ({x:+.2f}, {y:+.2f}) heading {h:.0f} riser {r:.2f}: blocked by a table leg", flush=True)
            continue
        s, ax = res["strict"], res["axis"]
        print(f"[reach] base ({x:+.2f}, {y:+.2f}) heading {h:.0f} riser {r:.2f}: strict frames {s['frames']:.2f} "
              f"grasp {s['grasp']:.2f} release {s['release']:.2f} both {s['both']:.2f} {s['both_per_task']} | axis-only "
              f"frames {ax['frames']:.2f} both {ax['both']:.2f} {ax['both_per_task']} | pinch {res['pinch_gap_mm']} mm",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
