"""The two robots of the simulation test bed.

``franka_robotiq``  the SOURCE: a scripted expert drives it to collect demonstrations,
                    exactly as a teleoperator drives the real one in DROID.
``ur7e_xhand``      the TARGET: SPACES converts the demonstrations to it, and the trained
                    policy then drives it in closed loop.

Both are loaded from the MJCFs the SPACES pipeline itself retargets and renders with
(``assets/<robot>/mjcf/``), so the robot that is simulated is, joint for joint, the robot
the pipeline reasons about. The files are never edited on disk. Each scene loads a copy
and adds only what simulation needs and the pipeline never did:

* gravity compensation on every robot body, as both real arms provide it in firmware;
* position actuators on the target, whose MJCF ships none (``nu = 0``);
* a tool-centre site and a wrist camera on the source gripper;
* on the target, the appearance it is rendered with in the training videos, so the robot
  that is simulated at evaluation looks like the robot composited into them: for the
  UR7e-XHand the reference appearance of ``spaces.sim.appearance`` (applied by ``SimScene``),
  otherwise the one ``spaces.rendering.render_sim`` gives it.

This module imports only numpy and MuJoCo (plus ``spaces.rendering.render_sim`` and
``spaces.sim.appearance``, which are equally light), so the evaluation can run inside the
openpi environment as well.
"""
from __future__ import annotations

import dataclasses
import json
import os
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

from .appearance import has_reference_appearance

REPO_ROOT = Path(__file__).resolve().parents[3]
ASSET_ROOT = REPO_ROOT / "assets"


@dataclasses.dataclass(frozen=True)
class RobotSpec:
    """What the test bed needs to know about one robot."""

    name: str
    mjcf: Path
    root_body: str                       # body whose frame is the CEI "urdf root"
    arm_joints: tuple[str, ...]
    # Individually position-controlled hand joints (dexterous hands). Empty for the
    # parallel gripper, which is one tendon actuator commanded by an opening in [0, 1].
    hand_joints: tuple[str, ...] = ()
    gripper_actuator: str | None = None
    home: tuple[float, ...] = ()         # arm home posture
    # Position-actuator gains to ADD (target robot only), per joint group.
    arm_kp: tuple[float, ...] = ()
    arm_force: tuple[float, ...] = ()
    hand_kp: float = 0.0
    hand_force: float = 0.0
    hand_armature: float = 0.0
    appearance: bool = False             # apply the target-render appearance (spaces.sim.appearance
                                         # for the UR7e-XHand, else render_sim's)
    tcp_body: str | None = None          # body carrying the added tool-centre site
    tcp_pos: tuple[float, float, float] | None = None
    tcp_quat: tuple[float, float, float, float] | None = None   # site orientation (w x y z); None = body's
    wrist_camera_body: str | None = None
    scene: str | None = None             # the only scene variant the model is built for (None: any)

    @property
    def is_gripper(self) -> bool:
        return self.gripper_actuator is not None

    @property
    def state_joints(self) -> tuple[str, ...]:
        """Names of the CEI ``qpos`` columns, in order (the gripper is one scalar)."""
        if self.is_gripper:
            return (*self.arm_joints, "gripper_position")
        return (*self.arm_joints, *self.hand_joints)

    @property
    def state_dim(self) -> int:
        return len(self.state_joints)


def _target_joints(name: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[float, ...]]:
    cfg = REPO_ROOT / "configs" / "cei" / name / "joint_config.json"
    blob = json.loads(cfg.read_text())
    arm = tuple(blob["arm_joints"])
    # a hand with coupled joints (h1_2_inspire): the simulator drives only the actuated ones
    hand = tuple(blob.get("actuated_hand_joints") or blob["hand_joints"])
    home = tuple(float(blob["arm_home"][j]) for j in arm)
    return arm, hand, home


def _specs() -> dict[str, RobotSpec]:
    ur_arm, ur_hand, ur_home = _target_joints("ur7e_xhand")
    xa_arm, xa_hand, xa_home = _target_joints("xarm7_dex3-1")
    h1_arm, h1_hand, h1_home = _target_joints("h1_2_inspire")
    tb_arm, tb_hand, tb_home = _target_joints("tidybot_leaphand")
    tm_arm, tm_hand, tm_home = _target_joints("tidybot_leaphand_mobile")
    return {
        "franka_robotiq": RobotSpec(
            name="franka_robotiq",
            mjcf=ASSET_ROOT / "franka_robotiq" / "mjcf" / "panda_2f85.xml",
            root_body="link0",
            arm_joints=tuple(f"joint{i}" for i in range(1, 8)),
            gripper_actuator="fingers_actuator",
            # DROID-like ready pose: gripper pointing down, 0.36 m in front of the base.
            home=(0.0, -np.pi / 5, 0.0, -4 * np.pi / 5, 0.0, 3 * np.pi / 5, 0.0),
            tcp_body="base",
            # Between the pads: their centre sits at z 0.140 (open) .. 0.155 (closed) in
            # the Robotiq base frame (measured on this MJCF).
            tcp_pos=(0.0, 0.0, 0.150),
            wrist_camera_body="base",
        ),
        "ur7e_xhand": RobotSpec(
            name="ur7e_xhand",
            mjcf=ASSET_ROOT / "ur7e_xhand" / "mjcf" / "ur7e_xhand.xml",
            root_body="base_link",
            arm_joints=ur_arm,
            hand_joints=ur_hand,
            home=ur_home,
            # UR e-Series joint torque limits (size 3 for base/shoulder/elbow, size 1 for
            # the wrists). The gains are stiff enough that tracking error under the
            # policy's 15 Hz targets stays well below a centimetre; the bodies are
            # gravity-compensated, so they do not have to hold the arm up.
            arm_kp=(3000.0, 3000.0, 2000.0, 800.0, 800.0, 500.0),
            arm_force=(150.0, 150.0, 150.0, 28.0, 28.0, 28.0),
            hand_kp=8.0,
            hand_force=2.5,
            # The MJCF gives the hand joints no armature; with finger links of ~20 g the
            # unmodified joints are too light for a stable 2 ms step under position control.
            hand_armature=0.005,
            # Grasp frame for the native scripted expert (spaces.sim.collect_robot), as for the
            # xArm7-Dex3-1: the midpoint of the thumb pad and the index + middle pads
            # (configs/cei/ur7e_xhand/contact_points) at the synergy closure that meets a
            # 45 mm cube; x = thumb -> fingers closing axis, z = approach (the wrist -> grasp
            # axis made orthogonal to x). A site only (group 5, not rendered): the physics
            # and the images of every other use of this robot are unchanged.
            tcp_body="xhand_right_hand_link",
            tcp_pos=(0.0182, 0.0894, -0.1183),
            tcp_quat=(0.41043, -0.47786, 0.69648, 0.34368),
            appearance=True,
        ),
        "xarm7_dex3-1": RobotSpec(
            name="xarm7_dex3-1",
            mjcf=ASSET_ROOT / "xarm7_dex3-1" / "mjcf" / "xarm7_dex3-1.xml",
            root_body="xarm7_link_base",
            arm_joints=xa_arm,
            hand_joints=xa_hand,
            home=xa_home,
            # MuJoCo Menagerie's xArm7 position servos (gain = force limit / 33 mrad):
            # 1500 / 1000 / 800 with 50 / 30 / 20 N m for joints 1-2 / 3-5 / 6-7.
            arm_kp=(1500.0, 1500.0, 1000.0, 1000.0, 1000.0, 800.0, 800.0),
            arm_force=(50.0, 50.0, 30.0, 30.0, 30.0, 20.0, 20.0),
            # Dex3-1 joints: Menagerie's G1 caps them at 1.4 N m (2.45 for thumb_0); the
            # gain follows the XHand's (finger links of ~20 g, gravity-compensated).
            hand_kp=10.0,
            hand_force=1.4,
            hand_armature=0.01,
            # Grasp frame for the native scripted expert (spaces.sim.collect_robot): the
            # midpoint of the thumb and finger pads (configs/cei/xarm7_dex3-1/contact_points)
            # with the hand closed on a 45 mm cube; x = thumb -> fingers closing axis,
            # z = approach (the hand axis made orthogonal to x: the palm faces the object).
            tcp_body="dex3_right_hand_palm_link",
            tcp_pos=(0.1007, 0.0693, -0.0001),
            tcp_quat=(0.68855, -0.68531, 0.16811, -0.16732),
            # Menagerie's own materials (xArm white / grey, Dex3-1 metal); there is no
            # reference appearance for this robot.
            appearance=False,
        ),
        "h1_2_inspire": RobotSpec(
            name="h1_2_inspire",
            mjcf=ASSET_ROOT / "h1_2_inspire" / "mjcf" / "h1_2_inspire.xml",
            root_body="h1_2_mount",
            arm_joints=h1_arm,
            # the Inspire hand's 6 actuated joints; its other 6 follow by joint couplings
            hand_joints=h1_hand,
            home=h1_home,
            # position servos at Unitree's torque limits (40 / 18 / 19 N m), gain = limit / 33 mrad
            arm_kp=(1200.0, 1200.0, 550.0, 550.0, 575.0, 575.0, 575.0),
            arm_force=(40.0, 40.0, 18.0, 18.0, 19.0, 19.0, 19.0),
            # Inspire fingers: Unitree's 1 N m limit; each actuated joint also moves its coupled one
            hand_kp=10.0,
            hand_force=1.0,
            hand_armature=0.01,
            # Unitree's colours (black, white logo); no reference appearance for this robot
            appearance=False,
        ),
        # Stanford TidyBot: holonomic base parked on the floor + Kinova Gen3, with a LEAP Hand in place
        # of its Robotiq (scripts/build_tidybot_leaphand.py), for the table-less scene only.
        "tidybot_leaphand": RobotSpec(
            name="tidybot_leaphand",
            mjcf=ASSET_ROOT / "tidybot_leaphand" / "mjcf" / "tidybot_leaphand.xml",
            root_body="tidybot_mount",
            arm_joints=tb_arm,
            hand_joints=tb_hand,
            home=tb_home,
            # MuJoCo Menagerie's Kinova Gen3 position servos (kinova_gen3: large / small actuators)
            arm_kp=(2000.0, 2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0),
            arm_force=(105.0, 105.0, 105.0, 105.0, 52.0, 52.0, 52.0),
            # LEAP Hand: Dynamixel XC330-M288-T motors (stall torque 0.93 N m); gain as the other hands
            hand_kp=10.0,
            hand_force=0.9,
            hand_armature=0.005,
            appearance=False,
            scene="floor",
        ),
        # The same robot with its base movable (planar x, y, yaw): the base joints are the first
        # three "arm" joints, so states and actions are 26 values (3 base + 7 arm + 16 hand).
        "tidybot_leaphand_mobile": RobotSpec(
            name="tidybot_leaphand_mobile",
            mjcf=ASSET_ROOT / "tidybot_leaphand_mobile" / "mjcf" / "tidybot_leaphand_mobile.xml",
            root_body="tidybot_mount",
            arm_joints=tm_arm,
            hand_joints=tm_hand,
            home=tm_home,
            # base: position servos like the real TidyBot's position-controlled base (x, y 20 kN/m capped at
            # 500 N, yaw 5 kN m/rad capped at 200 N m; 69 kg moving), then Menagerie's Gen3 servos
            arm_kp=(20000.0, 20000.0, 5000.0, 2000.0, 2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0),
            arm_force=(500.0, 500.0, 200.0, 105.0, 105.0, 105.0, 105.0, 52.0, 52.0, 52.0),
            hand_kp=10.0,
            hand_force=0.9,
            hand_armature=0.005,
            appearance=False,
            scene="floor",
        ),
    }


ROBOTS: dict[str, RobotSpec] = _specs()


def get_robot(name: str) -> RobotSpec:
    if name not in ROBOTS:
        raise KeyError(f"unknown sim robot {name!r}; known: {sorted(ROBOTS)}")
    return ROBOTS[name]


# ── MJCF preparation ─────────────────────────────────────────────────────────
def _absolutize_dirs(root: ET.Element, base_dir: Path) -> None:
    """Make compiler asset directories absolute, so the tree loads from a string."""
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    for attr in ("meshdir", "texturedir", "assetdir"):
        v = comp.get(attr)
        if v is not None and not os.path.isabs(v):
            comp.set(attr, str((base_dir / v).resolve()))
    if comp.get("meshdir") is None:
        comp.set("meshdir", str(base_dir.resolve()))


def _find_body(root: ET.Element, name: str) -> ET.Element:
    for b in root.iter("body"):
        if b.get("name") == name:
            return b
    raise KeyError(f"body {name!r} not found")


def lookat_xyaxes(pos, target, up=(0.0, 0.0, 1.0)) -> str:
    """MJCF ``xyaxes`` for a camera at ``pos`` looking at ``target``.

    A MuJoCo camera looks down its own -z with +y up, so x = forward x up and
    y = x x forward (all in the parent frame).
    """
    pos, target, up = (np.asarray(v, dtype=float) for v in (pos, target, up))
    f = target - pos
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    if np.linalg.norm(x) < 1e-6:
        raise ValueError("camera 'up' is parallel to its viewing direction")
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return " ".join(f"{v:.9g}" for v in (*x, *y))


def prepare_robot_tree(spec: RobotSpec, *, wrist_camera: bool = True) -> ET.Element:
    """The robot's MJCF tree, ready to be merged into a scene (not yet written anywhere)."""
    root = ET.parse(spec.mjcf).getroot()
    mjcf_dir = spec.mjcf.parent

    if spec.appearance and not has_reference_appearance(spec.name):
        # The same appearance the training composites were rendered with. Must run before
        # the directories are made absolute: it derives texturedir from meshdir.
        # A robot with a reference appearance (spaces.sim.appearance) is left as authored
        # here; SimScene applies that appearance to the scene's MjSpec.
        from spaces.rendering.render_sim import apply_sim_appearance

        apply_sim_appearance(root, mjcf_dir)
    _absolutize_dirs(root, mjcf_dir)

    robot_root = _find_body(root, spec.root_body)
    for body in robot_root.iter("body"):
        body.set("gravcomp", "1")
    robot_root.set("gravcomp", "1")

    if spec.tcp_body and spec.tcp_pos is not None:
        tb = _find_body(root, spec.tcp_body)
        site = {"name": "tcp", "pos": " ".join(f"{v:.6g}" for v in spec.tcp_pos),
                "size": "0.004", "rgba": "1 0 0 0.6", "group": "5"}
        if spec.tcp_quat is not None:
            site["quat"] = " ".join(f"{v:.6g}" for v in spec.tcp_quat)
        ET.SubElement(tb, "site", site)

    if wrist_camera and spec.wrist_camera_body:
        wb = _find_body(root, spec.wrist_camera_body)
        # DROID's wrist camera sits beside the gripper, looking past the fingertips. Offset
        # along the base y axis, which is free of the fingers (they close along x).
        cam_pos = (0.0, 0.078, 0.035)
        ET.SubElement(wb, "camera", {
            "name": "wrist", "mode": "fixed", "fovy": "75",
            "pos": " ".join(f"{v:.6g}" for v in cam_pos),
            "xyaxes": lookat_xyaxes(cam_pos, (0.0, 0.0, 0.20), up=(0.0, 1.0, 0.0)),
        })

    joint_ids = {j.get("name"): j for j in root.iter("joint")}
    if spec.hand_armature > 0:
        for name in spec.hand_joints:
            joint_ids[name].set("armature", f"{spec.hand_armature:.6g}")

    if spec.arm_kp:
        act = root.find("actuator")
        if act is None:
            act = ET.SubElement(root, "actuator")
        for name, kp, frc in zip(spec.arm_joints, spec.arm_kp, spec.arm_force):
            ET.SubElement(act, "position", {
                "name": f"act_{name}", "joint": name, "kp": f"{kp:.6g}",
                "kv": f"{0.1 * kp:.6g}", "inheritrange": "1",
                "forcerange": f"{-frc:.6g} {frc:.6g}",
            })
        for name in spec.hand_joints:
            ET.SubElement(act, "position", {
                "name": f"act_{name}", "joint": name, "kp": f"{spec.hand_kp:.6g}",
                "kv": f"{0.02 * spec.hand_kp:.6g}", "inheritrange": "1",
                "forcerange": f"{-spec.hand_force:.6g} {spec.hand_force:.6g}",
            })
    return root


# ── Robotiq opening <-> linkage pose ─────────────────────────────────────────
# CEI-DROID stores the gripper as ONE scalar in [0, 1] (0 open, 1 closed), DROID's
# measured ``observation/robot_state/gripper_position``. The aligner turns it back into
# the six linkage joints by commanding fingers_actuator = opening * 255 on the bare
# panda_2f85.xml and letting it settle for 800 steps (align_dataset.gripper_joint_qpos).
# The recorder must therefore report, for the gripper it actually simulated, the opening
# whose settled pose IS that pose -- which means inverting the very same procedure. It is
# measured here rather than taken from a linear guess, so the two cannot drift apart.
_GRIPPER_TABLE_POINTS = 41


@lru_cache(maxsize=1)
def gripper_opening_table() -> tuple[np.ndarray, np.ndarray]:
    """(openings, left_driver_joint angles) of the settled Robotiq, monotonic."""
    import mujoco

    spec = get_robot("franka_robotiq")
    m = mujoco.MjModel.from_xml_path(str(spec.mjcf))
    d = mujoco.MjData(m)
    aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, spec.gripper_actuator)
    jadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_driver_joint")]
    openings = np.linspace(0.0, 1.0, _GRIPPER_TABLE_POINTS)
    angles = np.zeros_like(openings)
    for i, o in enumerate(openings):
        mujoco.mj_resetData(m, d)
        d.ctrl[aid] = float(o) * 255.0
        for _ in range(800):
            mujoco.mj_step(m, d)
        angles[i] = d.qpos[jadr]
    angles = np.maximum.accumulate(angles)       # guard against settle noise
    return openings, angles


def opening_from_driver(angle: float) -> float:
    """Measured opening in [0, 1] for a left_driver_joint angle."""
    o, a = gripper_opening_table()
    return float(np.clip(np.interp(angle, a, o), 0.0, 1.0))
