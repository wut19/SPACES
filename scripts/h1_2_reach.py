#!/usr/bin/env python3
"""Reach study for a fixed-base Unitree H1-2 (right arm + Inspire hand) as a SPACES target.

CPU only (MuJoCo compile, FK, damped-least-squares IK; MUJOCO_GL=disabled). For each candidate
mount of the H1-2 upper body (pelvis position, yaw, forward pitch), solve IK of the 7 right-arm
joints so the hand's grasp frame follows the Franka TCP of real source demos, frame
by frame (warm-started), and count the frames reached:

  strict   position within 5 mm and orientation within 5 deg (approach + jaw axis, either roll)
  relaxed  position within 5 mm and orientation within 30 deg
  no part of the hand or forearm below the table top (z < 0)

The hand is held at a 45 mm thumb-to-fingers pinch with the Inspire couplings; its grasp frame:
origin the midpoint of the thumb tip and the index/middle tips, x the closing axis (thumb ->
fingers), z the hand's approach (wrist -> grasp point, made orthogonal to x).

    python scripts/h1_2_reach.py --src <dir of source-demo jsons> --h12 <unitree_ros>/robots/h1_2_description --frame pinch --natural
"""
from __future__ import annotations

import argparse
import glob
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

ARM = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
       "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
# Inspire RH56 couplings (Inspire's own hand description, as configs/cei/ur7e_inspirehand):
# child = c0 + c1 * parent
COUPLE = {"R_thumb_intermediate_joint": ("R_thumb_proximal_pitch_joint", 0.0, 1.334),
          "R_thumb_distal_joint": ("R_thumb_proximal_pitch_joint", 0.0, 0.667),
          **{f"R_{f}_intermediate_joint": (f"R_{f}_proximal_joint", -0.04545, 1.06399)
             for f in ("index", "middle", "ring", "pinky")}}
TIPS = {"R_thumb_distal": (0.0202, 0.014, -0.006), "R_index_intermediate": (-0.0008, 0.045, -0.005),
        "R_middle_intermediate": (-0.001, 0.048, -0.005)}


def quat_zy(yaw: float, pitch: float) -> np.ndarray:
    qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    qy = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0])
    out = np.zeros(4)
    mj.mju_mulQuat(out, qz, qy)
    return out


def h12_xml(src: Path, pos, quat) -> str:
    """Unitree's h1_2.xml with a fixed pelvis at the mount pose, no legs, no left arm,
    torso yaw fixed at 0, no actuators."""
    root = ET.parse(src / "h1_2.xml").getroot()
    root.find("compiler").set("meshdir", str(src / "meshes"))
    for tag in ("actuator", "sensor"):
        for e in root.findall(tag):
            root.remove(e)

    def drop(parent):
        for b in list(parent.findall("body")):
            if b.get("name") in ("left_hip_yaw_link", "right_hip_yaw_link", "left_shoulder_pitch_link"):
                parent.remove(b)
            else:
                drop(b)
    world = root.find("worldbody")
    pelvis = world.find("body")
    pelvis.set("pos", " ".join(f"{v:.6g}" for v in pos))
    pelvis.set("quat", " ".join(f"{v:.6g}" for v in quat))
    for j in list(pelvis.findall("joint")):
        pelvis.remove(j)
    drop(pelvis)
    for b in pelvis.iter("body"):
        for j in list(b.findall("joint")):
            if j.get("name") == "torso_joint":
                b.remove(j)
    return ET.tostring(root, encoding="unicode")


CP = Path(__file__).resolve().parents[1] / "configs" / "cei" / "ur7e_inspirehand" / "contact_points.json"
# --natural: shoulder pitch / roll / yaw, elbow, wrist roll / pitch / yaw limits (radians)
NATURAL_RANGES = ((-2.2, 0.6), (-1.3, 0.38), (-1.6, 1.6), (-0.95, 3.18), (-2.0, 2.0), (-0.4625, 0.4625), (-1.27, 1.27))
NATURAL: tuple = ()


class H12:
    def __init__(self, src: Path, pos, quat, pinch_yaw: float = 1.15, frame: str = "pinch"):
        self.m = mj.MjModel.from_xml_string(h12_xml(src, pos, quat))
        self.d = mj.MjData(self.m)
        jid = lambda n: mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, n)        # noqa: E731
        self.arm_q = np.array([self.m.jnt_qposadr[jid(n)] for n in ARM])
        self.arm_v = np.array([self.m.jnt_dofadr[jid(n)] for n in ARM])
        self.lo = self.m.jnt_range[[jid(n) for n in ARM], 0].copy()
        self.hi = self.m.jnt_range[[jid(n) for n in ARM], 1].copy()
        if NATURAL:                   # a right arm working at a table in front of the body
            for k, (a, b) in enumerate(NATURAL):
                self.lo[k], self.hi[k] = max(self.lo[k], a), min(self.hi[k], b)
        self.jid = jid
        self.wrist = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self.hand_q = self._pinch(pinch_yaw)
        self._set(np.zeros(7))
        self.tcp_local = self._tcp_local() if frame == "pinch" else self._canonical_local()
        # points that must stay above the table: tips, finger bases, wrist links, elbow
        self.torso = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "torso_link")
        self.low_bodies = [mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, n) for n in
                           ("right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
                            "R_index_proximal", "R_pinky_proximal", "R_thumb_proximal_base")]

    def _hand(self, yaw, pitch, fing):
        q = {"R_thumb_proximal_yaw_joint": yaw, "R_thumb_proximal_pitch_joint": pitch,
             **{f"R_{f}_proximal_joint": fing for f in ("index", "middle", "ring", "pinky")}}
        for c, (p, c0, c1) in COUPLE.items():
            q[c] = c0 + c1 * q[p]
        return q

    def _apply_hand(self, q):
        for n, v in q.items():
            self.d.qpos[self.m.jnt_qposadr[self.jid(n)]] = v

    def _tips(self):
        out = {}
        for b, p in TIPS.items():
            bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, b)
            out[b] = self.d.xpos[bid] + self.d.xmat[bid].reshape(3, 3) @ np.asarray(p)
        return out

    def _pinch(self, yaw):
        """Thumb yaw fixed; thumb pitch and finger flexion at the same fraction of their
        range, the fraction that leaves 45 mm between the thumb tip and the fingertips."""
        best = None
        for f in np.linspace(0.0, 1.0, 201):
            q = self._hand(yaw, 0.6 * f, 1.47 * f)
            self._apply_hand(q)
            mj.mj_kinematics(self.m, self.d)
            t = self._tips()
            gap = np.linalg.norm(t["R_thumb_distal"] - 0.5 * (t["R_index_intermediate"] + t["R_middle_intermediate"]))
            if best is None or abs(gap - 0.045) < best[0]:
                best = (abs(gap - 0.045), f, q, gap)
        self.pinch_f, self.pinch_gap = best[1], best[3]
        return best[2]

    def _set(self, q_arm):
        self.d.qpos[:] = 0
        self.d.qpos[self.arm_q] = q_arm
        self._apply_hand(self.hand_q)
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)

    def _tcp_local(self):
        t = self._tips()
        fing = 0.5 * (t["R_index_intermediate"] + t["R_middle_intermediate"])
        o = 0.5 * (t["R_thumb_distal"] + fing)
        x = fing - t["R_thumb_distal"]
        x /= np.linalg.norm(x)
        z = o - self.d.xpos[self.wrist]
        z -= (z @ x) * x
        z /= np.linalg.norm(z)
        R = np.c_[x, np.cross(z, x), z]
        Rw, pw = self.d.xmat[self.wrist].reshape(3, 3), self.d.xpos[self.wrist]
        return Rw.T @ (o - pw), Rw.T @ R

    def _canonical_local(self):
        """The SPACES canonical EE frame (mujoco_robot_model.ee_canonical_frame) for this hand:
        contact-point centroid at the neutral pose (hand joints 0), z = hand base -> centroid,
        x = the points' principal spread axis made orthogonal to z."""
        q_save = self.hand_q
        self.hand_q = {k: 0.0 for k in self.hand_q}
        self._set(np.zeros(7))
        self.hand_q = q_save
        pts = []
        for link, P in json.load(open(CP)).items():
            b = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, link.replace("inspirehand_", "R_"))
            pts.append(np.asarray(P) @ self.d.xmat[b].reshape(3, 3).T + self.d.xpos[b])
        P = np.concatenate(pts)
        Rw, pw = self.d.xmat[self.wrist].reshape(3, 3), self.d.xpos[self.wrist]
        hb = pw + Rw @ np.array([0.054, 0.0, 0.0])
        c = P.mean(0)
        z = (c - hb) / np.linalg.norm(c - hb)
        sp = np.linalg.svd(P - c)[2][0]
        x = sp - (sp @ z) * z
        x /= np.linalg.norm(x)
        R = np.c_[x, np.cross(z, x), z]
        self._set(np.zeros(7))
        return Rw.T @ (c - pw), Rw.T @ R

    def tcp(self):
        Rw, pw = self.d.xmat[self.wrist].reshape(3, 3), self.d.xpos[self.wrist]
        p_loc, R_loc = self.tcp_local
        return pw + Rw @ p_loc, Rw @ R_loc

    def ik(self, p_t, R_t, q0, w_rot=0.3, iters=60):
        q = np.clip(q0.copy(), self.lo, self.hi)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        p_loc = self.tcp_local[0]
        for _ in range(iters):
            self._set(q)
            p, R = self.tcp()
            e_p = p_t - p
            e_r = 0.5 * sum(np.cross(R[:, i], R_t[:, i]) for i in range(3))
            if np.linalg.norm(e_p) < 2e-4 and np.linalg.norm(e_r) < 2e-3:
                break
            mj.mj_jac(self.m, self.d, jp, jr, self.d.xpos[self.wrist] + self.d.xmat[self.wrist].reshape(3, 3) @ p_loc,
                      self.wrist)
            J = np.r_[jp[:, self.arm_v], w_rot * jr[:, self.arm_v]]
            e = np.r_[e_p, w_rot * e_r]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        self._set(q)
        p, R = self.tcp()
        ang = math.degrees(math.acos(np.clip((np.trace(R.T @ R_t) - 1) / 2, -1, 1)))
        pts = [self.d.xpos[b] for b in self.low_bodies] + list(self._tips().values())
        low = min(float(v[2]) for v in pts)
        # the arm through the torso (its mesh box in the torso frame, shrunk by 1.5 cm)
        Rt_, pt_ = self.d.xmat[self.torso].reshape(3, 3), self.d.xpos[self.torso]
        loc = np.array([Rt_.T @ (v - pt_) for v in pts])
        inside = ((loc[:, 0] > -0.06) & (loc[:, 0] < 0.11) & (np.abs(loc[:, 1]) < 0.14)
                  & (loc[:, 2] > 0.02) & (loc[:, 2] < 0.74))
        return q, float(np.linalg.norm(p_t - p)), ang, (low if not inside.any() else -1.0)


def franka_targets(src_dir: Path, every: int):
    """Per episode: Franka TCP poses (p, R with z = approach, x = jaw closing axis)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from spaces.sim.scene import SimScene

    sc = {}
    out = []
    for f in sorted(glob.glob(str(src_dir / "*.json"))):
        blob = json.load(open(f))
        task = blob["sim"]["task"]
        if task not in sc:
            sc[task] = SimScene("franka_robotiq", task, wrist_camera=False)
        s = sc[task]
        traj = []
        for fr in blob["frames"][::every]:
            s.data.qpos[s.arm_qadr] = fr["joint_positions"]
            mj.mj_kinematics(s.model, s.data)
            p, R = s.tcp_pose()
            traj.append((p.copy(), R.copy(), float(fr["gripper_position"])))
        out.append((Path(f).stem, traj))
    return out


def run_mount(src: Path, targets, pos, yaw, pitch, seeds: int = 12, frame: str = "pinch"):
    h = H12(src, pos, quat_zy(yaw, pitch), frame=frame)
    rng = np.random.default_rng(0)
    tot = strict = relaxed = 0
    worst = []
    for _, traj in targets:
        p0, R0, _ = traj[0]
        best = None
        for roll in (0, 1):
            Rt = R0 if roll == 0 else R0 @ np.diag([-1.0, -1.0, 1.0])
            for k in range(seeds):
                q0 = rng.uniform(h.lo, h.hi) if k else np.array([-0.6, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0])
                q, ep, ea, low = h.ik(p0, Rt, q0, iters=200)
                score = ep + 0.002 * ea
                if best is None or score < best[0]:
                    best = (score, roll, q)
        roll, q = best[1], best[2]
        n_s = n_r = 0
        for p, R, _ in traj:
            Rt = R if roll == 0 else R @ np.diag([-1.0, -1.0, 1.0])
            q, ep, ea, low = h.ik(p, Rt, q)
            ok_pos = ep < 0.005 and low > 0.0
            n_s += ok_pos and ea < 5.0
            n_r += ok_pos and ea < 30.0
        tot += len(traj)
        strict += n_s
        relaxed += n_r
        worst.append(n_r / len(traj))
    return {"strict": strict / tot, "relaxed": relaxed / tot, "episodes_fully_relaxed": float(np.mean(np.array(worst) > 0.999)),
            "pinch_gap_mm": round(1e3 * h.pinch_gap, 1), "pinch_f": round(h.pinch_f, 3)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--h12", required=True)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--grid", default="coarse", choices=("coarse", "fine", "palm", "palm_right", "forward", "forward_fine", "one"))
    ap.add_argument("--part", default="0/1", help="k/n: evaluate every n-th grid point from the k-th")
    ap.add_argument("--mount", default="", help="x,y,z,yaw_deg,pitch_deg for --grid one")
    ap.add_argument("--natural", action="store_true", help="keep the right arm in natural ranges (NATURAL_RANGES)")
    ap.add_argument("--frame", default="pinch", choices=("pinch", "canonical"),
                    help="hand grasp frame: palm-down pinch, or the SPACES canonical EE frame (hand axis = approach)")
    a = ap.parse_args()
    global NATURAL
    NATURAL = NATURAL_RANGES if a.natural else ()
    src = Path(a.h12)
    targets = franka_targets(Path(a.src), a.every)
    allp = np.concatenate([[p for p, _, _ in t] for _, t in targets])
    print(f"[reach] {len(targets)} episodes, {len(allp)} frames; Franka TCP x {allp[:, 0].min():.2f}..{allp[:, 0].max():.2f} "
          f"y {allp[:, 1].min():.2f}..{allp[:, 1].max():.2f} z {allp[:, 2].min():.3f}..{allp[:, 2].max():.3f}", flush=True)
    if a.grid == "one":
        x, y, z, yaw, pitch = (float(v) for v in a.mount.split(","))
        r = run_mount(src, targets, (x, y, z), math.radians(yaw), math.radians(pitch), frame=a.frame)
        print(f"[reach] mount {a.mount} frame {a.frame}: {r}")
        return 0
    if a.grid == "palm":              # the palm-down grasp, arm in natural ranges
        grid = [(x, y, z, yaw, pitch) for x, y, yaw, pitch in itertools.product((-0.10, 0.0, 0.10), (0.10, 0.20, 0.30),
                                                                               (0, 15, 30), (0, 10, 20))
                for z in (0.05, 0.15, 0.25) if z >= 0.125 * math.sin(math.radians(pitch)) + 0.005]
    elif a.grid == "forward":         # facing forward, moved forward, base raised
        grid = list(itertools.product((0.0, 0.05, 0.10, 0.15), (0.10, 0.20, 0.30), (0.10, 0.25, 0.40), (0,), (0, 15)))
    elif a.grid == "forward_fine":    # around the best forward-facing mount
        grid = list(itertools.product((0.10, 0.15), (0.15, 0.20, 0.25), (0.20, 0.25, 0.30, 0.35), (0,), (10, 15, 20)))
    elif a.grid == "palm_right":      # the torso further right
        grid = [(x, y, z, yaw, pitch) for x, y, yaw, pitch in itertools.product((-0.05, 0.05), (-0.20, -0.10, 0.0, 0.10),
                                                                               (-15, 0, 15), (0, 10, 20))
                for z in (0.05, 0.15) if z >= 0.125 * math.sin(math.radians(pitch)) + 0.005]
    else:
        grid = None
    grid = grid or (itertools.product((-0.10, 0.0, 0.10, 0.20), (0.0, 0.10, 0.20), (0.0, 0.10), (0, 20, 40), (0, 15))
            if a.grid == "coarse" else
            [(x, y, z, yaw, pitch) for x, y, yaw, pitch in itertools.product((-0.05, 0.0, 0.05), (0.15, 0.20, 0.25, 0.30),
                                                                          (10, 20, 30), (15, 20, 25))
             for z in (0.0, round(0.125 * math.sin(math.radians(pitch)) + 0.005, 3))])
    k, n = (int(v) for v in a.part.split("/"))
    grid = list(grid)[k::n]
    rows = []
    for x, y, z, yaw, pitch in grid:
        r = run_mount(src, targets, (x, y, z), math.radians(yaw), math.radians(pitch), seeds=6, frame=a.frame)
        rows.append(((x, y, z, yaw, pitch), r))
        print(f"[reach] pelvis ({x:+.2f}, {y:+.2f}, {z:+.2f}) yaw {yaw:2d} pitch {pitch:2d}: strict {r['strict']:.2f} "
              f"relaxed {r['relaxed']:.2f} episodes fully reached {r['episodes_fully_relaxed']:.2f}", flush=True)
    rows.sort(key=lambda t: (-t[1]["strict"], -t[1]["relaxed"]))
    print("[reach] best:", rows[:8])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
