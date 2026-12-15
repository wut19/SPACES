#!/usr/bin/env python3
"""Build assets/h1_2_inspire: the upper body of a Unitree H1-2 with Inspire RH56 hands, as a
fixed-base SPACES target for the simulation test bed.

Source (pinned): ``robots/h1_2_description/h1_2.xml`` of unitreerobotics/unitree_ros (BSD-3,
Unitree), the H1-2 with its two Inspire hands, and its meshes. Bodies, inertias, joint axes and
meshes are taken unchanged; what is new:

* Fixed base. The pelvis hangs off a static ``h1_2_mount`` body at the world origin (the CEI
  root, like every other robot of the repo) at MOUNT_POS / MOUNT_YAW / MOUNT_PITCH: the upper
  body stands on the table top where the arm robots' bases are, turned left and leaning
  forward. A standing H1-2 at the table's edge reaches none of the source demos' gripper poses
  (scripts/h1_2_reach.py); this mount reaches most of them with the hand pointing down.
  The legs and the pelvis geometry (below the table top there) are dropped; the pelvis keeps
  its inertia.
* The waist (torso_joint) and the left arm and hand are fixed: their joints are baked into the
  body orientations at LEFT_PARK / LEFT_HAND (the left arm folded on the table to the robot's
  left, clear of the objects).
* The right Inspire hand gets the hand's real transmission: 6 actuated joints (thumb yaw,
  thumb pitch, and the proximal joint of each finger) and joint equality constraints for the
  6 coupled ones, with the couplings and joint ranges of Inspire's own hand description (the
  ones the SPACES ur7e_inspirehand uses). Unitree's h1_2.xml has no couplings (12 free joints);
  its URDF's mimic ratios (thumb 1.6 / 2.4) drive the thumb's distal joint past its limit
  above 0.5 rad of pitch. Fingertip bodies (``R_<digit>_tip``) as in that description.
* The repo's conventions (see assets/xarm7_dex3-1): ``visual`` (group 2, no contacts) and
  ``collision`` (group 3) geom classes, ``<body>_visual_k`` / ``<body>_collision_k`` names, no
  actuators (spaces.sim adds them), the top light every robot MJCF of the repo carries.

    python scripts/build_h1_2_inspire.py                 # fetches the pinned unitree_ros commit
    python scripts/build_h1_2_inspire.py --src /tmp/unitree_ros/robots/h1_2_description
"""
from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
NAME = "h1_2_inspire"
UNITREE_ROS = "https://github.com/unitreerobotics/unitree_ros.git"
COMMIT = "157ff950351e5f535e03c5d85a16b7d594b3dbcc"
SUBDIR = "robots/h1_2_description"
OUT = REPO / "assets" / NAME / "mjcf"

# Pelvis pose in the world (= CEI root) frame: facing forward, moved forward,
# with an offset under the base. scripts/h1_2_reach.py, palm-down pinch, right arm in natural
# ranges (ARM_RANGE), IK to the Franka TCP of 90 scripted source demos (every 2nd frame, 5 mm /
# 5 deg): at this mount the hand reaches the grasp (the 3 frames up to the gripper closing) in 80%
# of the demos, the release in 87%, both in 72% (cube 17, stack 22, can 26 of 30), and 87% of the
# carry frames; the earlier mount (turned 30 deg left, base 5 cm) 57 / 62 / 39%. The H1-2's wrist
# pitches only +-0.46 rad, so it cannot point the hand straight down; a standing H1-2 behind the
# table's edge reaches none. The pelvis is 25 cm above the table top on a stand (STAND_RADIUS):
# this offset, and the static h1_2_mount body at the world origin (= CEI root, where the Franka's
# base is), place the robot for SPACES with no change to it.
MOUNT_POS = (0.15, 0.20, 0.25)
MOUNT_YAW = math.radians(0.0)         # facing forward (+x, the workspace)
MOUNT_PITCH = math.radians(20.0)      # leaning forward over the table
STAND_RADIUS = 0.07                   # a column from the table top up to the torso (the pelvis is above it)

RIGHT_ARM = ("right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
             "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint")
ACTUATED = ("R_thumb_proximal_yaw_joint", "R_thumb_proximal_pitch_joint", "R_index_proximal_joint",
            "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint")
# child = c0 + c1 * parent (Inspire's hand description; configs/cei/ur7e_inspirehand's MJCF)
COUPLE = {"R_thumb_intermediate_joint": ("R_thumb_proximal_pitch_joint", 0.0, 1.334),
          "R_thumb_distal_joint": ("R_thumb_proximal_pitch_joint", 0.0, 0.667),
          **{f"R_{f}_intermediate_joint": (f"R_{f}_proximal_joint", -0.04545, 1.06399)
             for f in ("index", "middle", "ring", "pinky")}}
RANGE = {"R_thumb_proximal_yaw_joint": (0.0, 1.308), "R_thumb_proximal_pitch_joint": (0.0, 0.6),
         "R_thumb_intermediate_joint": (0.0, 0.8), "R_thumb_distal_joint": (0.0, 0.4),
         **{f"R_{f}_proximal_joint": (0.0, 1.47) for f in ("index", "middle", "ring", "pinky")},
         **{f"R_{f}_intermediate_joint": (-0.04545, 1.56) for f in ("index", "middle", "ring", "pinky")}}
TIPS = {"R_thumb_distal": ("R_thumb_tip", "0.0202 0.014 -0.006"),
        "R_index_intermediate": ("R_index_tip", "-0.0008 0.045 -0.005"),
        "R_middle_intermediate": ("R_middle_tip", "-0.001 0.048 -0.005"),
        "R_ring_intermediate": ("R_ring_tip", "-0.0008 0.045 -0.005"),
        "R_pinky_intermediate": ("R_pinky_tip", "-0.0008 0.037 -0.005")}
# Left arm parked (joint angles baked in), and its hand's joints (relaxed, slightly curled).
# (an FK search: arm and hand above and over the table top, y >= 0.45 wherever x > 0.15, the hand
# lying on the table to the robot's left, the elbow beside the torso)
LEFT_PARK = {"left_shoulder_pitch_joint": -0.48, "left_shoulder_roll_joint": 0.351, "left_shoulder_yaw_joint": -0.0, "left_elbow_joint": 1.558, "left_wrist_roll_joint": 1.154, "left_wrist_pitch_joint": -0.219, "left_wrist_yaw_joint": 0.984}
LEFT_HAND = 0.25                      # every left-hand joint at this angle (radians)
DROP = ("left_hip_yaw_link", "right_hip_yaw_link")       # the legs
# The right arm limited to natural table-manipulation ranges (Unitree's: shoulder pitch
# -3.14..1.57, roll -3.4..0.38, yaw -3.01..2.66, wrist roll -2.75..3.01): with the full ranges the
# aligner's IK raises the arm 160 deg sideways over the head to point the hand down.
ARM_RANGE = {"right_shoulder_pitch_joint": (-2.2, 0.6), "right_shoulder_roll_joint": (-1.3, 0.38),
             "right_shoulder_yaw_joint": (-1.6, 1.6), "right_wrist_roll_joint": (-2.0, 2.0)}
ARM_DAMPING, ARM_ARMATURE = "2", "0.05"
HAND_ARMATURE, HAND_FRICTIONLOSS = "0.01", "0.05"


def fetch(dst: Path) -> Path:
    if not (dst / SUBDIR).is_dir():
        subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", UNITREE_ROS, str(dst)], check=True)
        subprocess.run(["git", "-C", str(dst), "sparse-checkout", "set", SUBDIR], check=True)
        subprocess.run(["git", "-C", str(dst), "checkout", COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(dst), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        raise SystemExit(f"FATAL: {dst} is at {head}, expected {COMMIT}")
    return dst / SUBDIR


def quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def axis_quat(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    return np.r_[math.cos(angle / 2), math.sin(angle / 2) * a]


def fmt(v) -> str:
    return " ".join(f"{float(x):.7g}" for x in v)


def mount_quat() -> np.ndarray:
    return quat_mul(axis_quat((0, 0, 1), MOUNT_YAW), axis_quat((0, 1, 0), MOUNT_PITCH))


def sub(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items() if v is not None})


class Builder:
    def __init__(self, src: Path):
        self.src = src
        self.h = ET.parse(src / "h1_2.xml").getroot()
        self.mesh_file = {m.get("name"): m.get("file") for m in self.h.find("asset").findall("mesh")}
        self.used: set[str] = set()

    def geoms(self, src_body, nb, name):
        """One visual + one collision geom per mesh of the source body (Unitree lists each mesh
        twice: a group-1 visual copy and a colliding copy), primitives as collision only."""
        seen, k = set(), 0
        for g in src_body.findall("geom"):
            mesh = g.get("mesh")
            key = (mesh, g.get("pos"), g.get("quat"), g.get("type"), g.get("size"))
            if key in seen:
                continue
            seen.add(key)
            pose = {"pos": g.get("pos"), "quat": g.get("quat")}
            if mesh:
                self.used.add(mesh)
                mat = "h1_2_logo" if mesh == "logo_link" else "h1_2_black"
                sub(nb, "geom", name=f"{name}_visual_{k}", type="mesh", mesh=f"h1_2_{mesh}", material=mat,
                    **{"class": "visual"}, **pose)
                if mesh != "logo_link":
                    sub(nb, "geom", name=f"{name}_collision_{k}", type="mesh", mesh=f"h1_2_{mesh}",
                        **{"class": "collision"}, **pose)
            else:
                sub(nb, "geom", name=f"{name}_collision_{k}", type=g.get("type"), size=g.get("size"),
                    **{"class": "collision"}, **pose)
            k += 1

    def copy(self, src_body, parent, *, fixed: dict, keep_joints: bool, pos=None, quat=None):
        n = src_body.get("name")
        q = np.array([float(v) for v in (quat or src_body.get("quat") or "1 0 0 0").split()])
        j = src_body.find("joint")
        joint = None
        if j is not None and j.get("type") != "free":
            if keep_joints and j.get("name") not in fixed:
                joint = j
            else:                     # bake the joint at its parked angle (joints sit at the body origin)
                q = quat_mul(q, axis_quat([float(v) for v in j.get("axis").split()], fixed.get(j.get("name"), 0.0)))
        nb = sub(parent, "body", name=n, pos=pos or src_body.get("pos"), quat=fmt(q))
        inertial = src_body.find("inertial")
        if inertial is not None:
            sub(nb, "inertial", **inertial.attrib)
        if joint is not None:
            jn = joint.get("name")
            attrs = {"name": jn, "type": "hinge", "axis": joint.get("axis")}
            if jn.startswith("R_"):
                lo, hi = RANGE[jn]
                attrs.update(range=f"{lo:.6g} {hi:.6g}", armature=HAND_ARMATURE, frictionloss=HAND_FRICTIONLOSS)
            else:
                rng = ARM_RANGE.get(jn)
                attrs.update(range=f"{rng[0]:.6g} {rng[1]:.6g}" if rng else joint.get("range"),
                             damping=ARM_DAMPING, armature=ARM_ARMATURE)
            sub(nb, "joint", **attrs)
        self.geoms(src_body, nb, n)
        if n in TIPS:
            sub(nb, "body", name=TIPS[n][0], pos=TIPS[n][1])
        for c in src_body.findall("body"):
            if c.get("name") not in DROP:
                self.copy(c, nb, fixed=fixed, keep_joints=keep_joints)
        return nb

    def build(self) -> ET.Element:
        root = ET.Element("mujoco", {"model": NAME})
        sub(root, "compiler", angle="radian", meshdir="assets", autolimits="true")
        d = sub(root, "default")
        sub(sub(d, "default", **{"class": "visual"}), "geom", contype="0", conaffinity="0", group="2")
        sub(sub(d, "default", **{"class": "collision"}), "geom", group="3", rgba="0.15 0.55 0.85 0.0")
        asset = sub(root, "asset")
        # Unitree's colours (rgba 0.1 grey everywhere, the logo white), with a little specular so
        # the black shells read as shapes under the scene's lights.
        sub(asset, "material", name="h1_2_black", rgba="0.1 0.1 0.1 1", specular="0.3", shininess="0.3")
        sub(asset, "material", name="h1_2_logo", rgba="1 1 1 1")
        world = sub(root, "worldbody")
        sub(world, "light", name="top", pos="0 0 2", mode="trackcom")
        mount = sub(world, "body", name="h1_2_mount", pos="0 0 0")
        pelvis_src = self.h.find("worldbody").find("body")
        assert pelvis_src.get("name") == "pelvis"
        pelvis = sub(mount, "body", name="pelvis", pos=fmt(MOUNT_POS), quat=fmt(mount_quat()))
        # the stand: from the table top to just inside the torso's lower end
        top = MOUNT_POS[2] + 0.02
        for cls in ("visual", "collision"):
            sub(mount, "geom", name=f"h1_2_stand_{cls}_0", type="cylinder", **{"class": cls},
                size=f"{STAND_RADIUS:.6g} {top / 2:.6g}", pos=fmt((MOUNT_POS[0], MOUNT_POS[1], top / 2)),
                material="h1_2_black" if cls == "visual" else None)
        sub(pelvis, "inertial", **pelvis_src.find("inertial").attrib)
        fixed = {"torso_joint": 0.0, **LEFT_PARK}
        for c in pelvis_src.findall("body"):
            if c.get("name") in DROP:
                continue
            self._torso(c, pelvis, fixed)
        eq = sub(root, "equality")
        for child, (parent, c0, c1) in COUPLE.items():
            sub(eq, "joint", name=f"{child}_coupling", joint1=child, joint2=parent,
                polycoef=f"{c0:.6g} {c1:.6g} 0 0 0", solref="0.005 1")
        for m in sorted(self.used):
            sub(asset, "mesh", name=f"h1_2_{m}", file=f"h1_2/{self.mesh_file[m]}")
        return root

    def _torso(self, torso_src, pelvis, fixed):
        """torso_link (waist fixed) with the right arm and hand free, the left arm parked."""
        tb = sub(pelvis, "body", name="torso_link", pos=torso_src.get("pos"), quat=torso_src.get("quat"))
        sub(tb, "inertial", **torso_src.find("inertial").attrib)
        self.geoms(torso_src, tb, "torso_link")
        left_fixed = {**fixed, **{j.get("name"): LEFT_HAND for b in torso_src.iter("body")
                                  for j in b.findall("joint") if b.get("name").startswith("L_")}}
        for c in torso_src.findall("body"):
            if c.get("name").startswith("right_"):
                self.copy(c, tb, fixed={}, keep_joints=True)
            else:
                self.copy(c, tb, fixed=left_fixed, keep_joints=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=None, help="an existing h1_2_description checkout (default: fetch the pinned commit)")
    a = ap.parse_args()
    tmp = None
    if a.src:
        src = Path(a.src)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="unitree_ros_"))
        src = fetch(tmp / "unitree_ros")
    try:
        b = Builder(src)
        root = b.build()
        dst = OUT / "assets" / "h1_2"
        if dst.is_dir():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for m in sorted(b.used):
            shutil.copy2(src / "meshes" / b.mesh_file[m], dst / b.mesh_file[m])
        lic = src.parents[1] / "LICENSE"
        if lic.is_file():
            shutil.copy2(lic, dst / "LICENSE")
        ET.indent(root)
        path = OUT / f"{NAME}.xml"
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=False)
        (OUT / "PROVENANCE.md").write_text(
            f"# {NAME} MJCF provenance\n\nBuilt by `scripts/build_h1_2_inspire.py` from unitreerobotics/unitree_ros "
            f"commit `{COMMIT}`, `{SUBDIR}/h1_2.xml` and its meshes (BSD-3, Unitree; `assets/h1_2/LICENSE`).\n\n"
            f"* fixed base: pelvis at {fmt(MOUNT_POS)} m, yaw {math.degrees(MOUNT_YAW):.0f} deg, forward pitch "
            f"{math.degrees(MOUNT_PITCH):.0f} deg, under a static `h1_2_mount` body at the world origin, on a "
            f"{STAND_RADIUS * 100:.0f} cm-radius stand; legs and pelvis geometry removed\n"
            f"* right arm in natural table-manipulation ranges: {ARM_RANGE}\n* waist and left arm fixed (left arm parked: {LEFT_PARK}, left hand joints "
            f"{LEFT_HAND} rad)\n* right Inspire hand: 6 actuated joints ({', '.join(ACTUATED)}) and joint "
            f"equality couplings and ranges from Inspire's hand description (as the SPACES ur7e_inspirehand)\n")
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(path))
        print(f"[build] {path.relative_to(REPO)}: {m.nbody} bodies, {m.njnt} joints, {m.neq} couplings, "
              f"{m.ngeom} geoms, {m.nmesh} meshes, mass {m.body_mass.sum():.2f} kg, "
              f"{sum(f.stat().st_size for f in dst.iterdir()) / 1e6:.1f} MB of meshes")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
