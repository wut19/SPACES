"""One simulated tabletop: a robot, a table, a room, two exterior cameras and a task
(SPACES_SIM_SCENE=floor: the same without the table, everything on the floor).

The robot's root body sits at the world origin with identity orientation, on the table
top (z = 0). That is the SPACES convention: retargeting places the source and the target
robot in ONE root frame, the fitted extrinsics are ``T_cam_in_urdf_root``, and the target
is rendered with its own root at the origin. In this scene those all coincide with the
world frame, so the ground-truth extrinsic of a camera is simply its world pose.

Control runs at ``control_hz`` (15 Hz, DROID's effective rate) with ``substeps`` physics
steps per control period. A command is a target in CEI ``qpos`` space -- arm joints plus
the gripper opening in [0, 1] for the source robot, all 18 joints for the target -- and
is reached by linear interpolation over the period, so a 15 Hz stream of targets does not
arrive as a train of steps.

Lighting is ``spaces.rendering.render_sim``'s (its headlight and fill light, plus the
robot's own top light), so the source scene, the target renders composited into it and
the evaluation scene are all lit the same way. No light casts shadows. SAM 3 masks the
robot but not its shadow, so a source robot's shadow would survive inpainting and sit
under the composited target, which casts none; without shadows the training images and
the evaluation scene match.
"""
from __future__ import annotations

import dataclasses
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from .appearance import reference_appearance_hook  # noqa: E402
from .robots import RobotSpec, get_robot, lookat_xyaxes, opening_from_driver, prepare_robot_tree  # noqa: E402
from .tasks import Task, get_task  # noqa: E402

CONTROL_HZ = 15
SUBSTEPS = 34                     # 15 Hz * 34 = 510 Hz physics (dt 1.96 ms)
TABLE_TOP = 0.0

# What the robot and the objects stand on (SPACES_SIM_SCENE). "table" (the default): a
# 1.24 x 1.60 m table whose top is z = 0, the floor 0.76 m below. "floor" (for a mobile
# robot, which cannot reach over a table): no table; the floor is
# z = 0, with the table top's friction, so the robot's base, the objects and their layouts,
# the cameras and the lights are where they were, and the scripted demonstrations are the
# same motions. The room's walls are unchanged.
SCENES = ("table", "floor")
SCENE = os.environ.get("SPACES_SIM_SCENE", "table")
if SCENE not in SCENES:
    raise ValueError(f"SPACES_SIM_SCENE={SCENE!r}, expected one of {SCENES}")
SUPPORT_GEOM = {"table": "scene_table_top", "floor": "scene_floor"}


def check_scene(sim_meta: dict | None, scene: str | None = None) -> None:
    """Fail loudly when an episode recorded in one scene variant is replayed in another
    (an episode without ``scene`` counts as the table scene)."""
    scene = scene or SCENE
    got = (sim_meta or {}).get("scene", "table")
    if got != scene:
        raise SystemExit(f"FATAL: episode recorded in the {got!r} scene, this run uses {scene!r} "
                         f"(SPACES_SIM_SCENE)")


@dataclasses.dataclass(frozen=True)
class CameraSpec:
    name: str
    pos: tuple[float, float, float]
    lookat: tuple[float, float, float]
    fovy: float = 58.0            # DROID's exterior cameras: fy 433 px over 480 rows


# Two world-fixed exterior views, placed like DROID's: ext1 beside the robot, ext2 across the
# table. Both see the whole robot and the whole workspace.
EXTERIOR_CAMERAS: tuple[CameraSpec, ...] = (
    CameraSpec("ext1", pos=(0.48, -1.12, 0.74), lookat=(0.33, 0.0, 0.27)),
    CameraSpec("ext2", pos=(1.25, 0.62, 0.62), lookat=(0.32, 0.0, 0.27)),
)


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.atleast_1d(v))


def _build_room(asset: ET.Element, world: ET.Element, scene: str = "table") -> None:
    ET.SubElement(asset, "texture", {"name": "tex_sky", "type": "skybox", "builtin": "gradient",
                                     "rgb1": "0.78 0.80 0.82", "rgb2": "0.45 0.47 0.50",
                                     "width": "256", "height": "256"})
    ET.SubElement(asset, "texture", {"name": "tex_floor", "type": "2d", "builtin": "checker",
                                     "rgb1": "0.42 0.42 0.44", "rgb2": "0.36 0.36 0.38",
                                     "width": "512", "height": "512"})
    ET.SubElement(asset, "material", {"name": "mat_floor", "texture": "tex_floor",
                                      "texrepeat": "8 8", "reflectance": "0"})
    # A wood-coloured top with fine speckle: enough texture to look like a surface, and
    # little enough that inpainting the robot out of it is a fair test, not a lottery.
    ET.SubElement(asset, "texture", {"name": "tex_table", "type": "2d", "builtin": "flat",
                                     "rgb1": "0.66 0.54 0.40", "rgb2": "0.58 0.46 0.33",
                                     "mark": "random", "random": "0.25",
                                     "markrgb": "0.60 0.48 0.35",
                                     "width": "512", "height": "512"})
    ET.SubElement(asset, "material", {"name": "mat_table", "texture": "tex_table",
                                      "texrepeat": "3 3", "specular": "0.15",
                                      "shininess": "0.2", "reflectance": "0"})
    ET.SubElement(asset, "material", {"name": "mat_leg", "rgba": "0.25 0.25 0.27 1"})
    ET.SubElement(asset, "material", {"name": "mat_wall", "rgba": "0.80 0.78 0.74 1",
                                      "specular": "0.05"})

    if scene == "floor":
        ET.SubElement(world, "geom", {"name": "scene_floor", "type": "plane",
                                      "pos": _fmt([0, 0, TABLE_TOP]), "size": "4 4 0.05",
                                      "material": "mat_floor", "friction": "1.0 0.005 0.0001",
                                      "group": "0"})
    floor_z = TABLE_TOP - 0.76
    if scene == "table":
        ET.SubElement(world, "geom", {"name": "scene_floor", "type": "plane",
                                      "pos": _fmt([0, 0, floor_z]), "size": "4 4 0.05",
                                      "material": "mat_floor", "group": "0"})
    _build_walls(world)
    if scene == "floor":
        return
    table = ET.SubElement(world, "body", {"name": "scene_table", "pos": "0 0 0"})
    ET.SubElement(table, "geom", {"name": "scene_table_top", "type": "box",
                                  "pos": _fmt([0.35, 0, TABLE_TOP - 0.025]),
                                  "size": "0.62 0.80 0.025", "material": "mat_table",
                                  "friction": "1.0 0.005 0.0001", "group": "0"})
    leg_h = (TABLE_TOP - 0.05 - floor_z) / 2
    for i, (x, y) in enumerate([(-0.22, -0.74), (-0.22, 0.74), (0.92, -0.74), (0.92, 0.74)]):
        ET.SubElement(table, "geom", {"name": f"scene_table_leg{i}", "type": "box",
                                      "pos": _fmt([x, y, floor_z + leg_h]),
                                      "size": _fmt([0.025, 0.025, leg_h]),
                                      "material": "mat_leg", "group": "0"})


def _build_walls(world: ET.Element) -> None:
    for i, (pos, size) in enumerate([((2.4, 0, 0.5), (0.02, 3.0, 1.6)),
                                     ((-1.6, 0, 0.5), (0.02, 3.0, 1.6)),
                                     ((0.4, 2.2, 0.5), (3.0, 0.02, 1.6)),
                                     ((0.4, -2.2, 0.5), (3.0, 0.02, 1.6))]):
        ET.SubElement(world, "geom", {"name": f"scene_wall{i}", "type": "box",
                                      "pos": _fmt(pos), "size": _fmt(size),
                                      "material": "mat_wall", "contype": "0",
                                      "conaffinity": "0", "group": "0"})


def compose_scene_xml(robot: RobotSpec, task: Task, *,
                      cameras: tuple[CameraSpec, ...] = EXTERIOR_CAMERAS,
                      width: int = 640, height: int = 480,
                      control_hz: int = CONTROL_HZ, substeps: int = SUBSTEPS,
                      wrist_camera: bool = True, scene: str | None = None) -> str:
    """The scene as an MJCF string (asset paths absolute, so no temp file is needed). No
    light casts shadows (see the module docstring)."""
    scene = scene or SCENE
    if scene not in SCENES:
        raise ValueError(f"scene {scene!r}, expected one of {SCENES}")
    if robot.scene not in (None, scene):
        raise ValueError(f"{robot.name} is built for the {robot.scene!r} scene, not {scene!r} "
                         f"(SPACES_SIM_SCENE)")
    from spaces.rendering.render_sim import apply_sim_lighting, disable_shadows

    root = prepare_robot_tree(robot, wrist_camera=wrist_camera)
    root.set("model", f"cei_sim_{robot.name}_{task.name}")

    option = root.find("option")
    if option is None:
        option = ET.Element("option")
        root.insert(1, option)
    option.set("timestep", f"{1.0 / (control_hz * substeps):.9g}")
    option.set("cone", "elliptic")
    option.set("impratio", "10")
    option.set("integrator", "implicitfast")

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(max(int(width), 640)))
    glob.set("offheight", str(max(int(height), 480)))
    apply_sim_lighting(root)

    stat = root.find("statistic")
    if stat is None:
        stat = ET.SubElement(root, "statistic")
    stat.set("center", "0.4 0 0.2")
    stat.set("extent", "1.5")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    world = root.find("worldbody")
    _build_room(asset, world, scene)
    for cam in cameras:
        ET.SubElement(world, "camera", {"name": cam.name, "mode": "fixed",
                                        "pos": _fmt(cam.pos), "fovy": f"{cam.fovy:.6g}",
                                        "xyaxes": lookat_xyaxes(cam.pos, cam.lookat)})
    task.build(asset, world)
    disable_shadows(root)
    return ET.tostring(root, encoding="unicode")


class SimScene:
    """Physics, control and rendering for one (robot, task) pair."""

    def __init__(self, robot: str | RobotSpec, task: str | Task, *,
                 cameras: tuple[CameraSpec, ...] = EXTERIOR_CAMERAS,
                 width: int = 640, height: int = 480, control_hz: int = CONTROL_HZ,
                 substeps: int = SUBSTEPS, wrist_camera: bool = True,
                 scene: str | None = None):
        import mujoco

        self.mujoco = mujoco
        self.robot = robot if isinstance(robot, RobotSpec) else get_robot(robot)
        self.task = task if isinstance(task, Task) else get_task(task)
        self.cameras = tuple(cameras)
        self.width, self.height = int(width), int(height)
        self.control_hz, self.substeps = int(control_hz), int(substeps)
        self.scene_name = scene or SCENE              # what everything stands on (SCENES)
        self.xml = compose_scene_xml(self.robot, self.task, cameras=self.cameras,
                                     width=width, height=height,
                                     control_hz=control_hz, substeps=substeps,
                                     wrist_camera=wrist_camera, scene=self.scene_name)
        hook = reference_appearance_hook(self.robot.name) if self.robot.appearance else None
        self.double_sided = False
        if hook is None:
            self.model = mujoco.MjModel.from_xml_string(self.xml)
        else:
            # The look the training composites were rendered with (render_sim through the
            # same hook). Visual geoms only: physics is unchanged (tests/test_sim.py).
            spec = mujoco.MjSpec.from_string(self.xml)
            self.double_sided = bool(hook(spec))
            self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._renderer = None
        self._sized: dict[tuple[int, int], object] = {}      # renderers at other image sizes
        self._index()
        self._filter_self_collisions()
        self._prev_target = None

    def _filter_self_collisions(self) -> None:
        """Robot geoms collide with the world and the objects, never with each other.

        Both MJCFs use mesh convex hulls for collision, and on the XHand the palm's hull
        swallows the base of the index finger: left on, that contact pins the index joints
        against their limits at rest. Bit 2 marks robot geoms; everything else that
        collides also accepts bit 2, so robot-object and object-object contacts are
        unchanged while robot-robot pairs fail the (contype & conaffinity) test.
        """
        m = self.model
        live = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        rob = live & self.robot_geom
        m.geom_contype[rob] = 2
        m.geom_conaffinity[rob] = 1
        other = live & ~self.robot_geom
        m.geom_conaffinity[other] = m.geom_conaffinity[other] | 2
        self.mujoco.mj_forward(m, self.data)

    # ── indexing ─────────────────────────────────────────────────────────────
    def _index(self) -> None:
        mj, m = self.mujoco, self.model
        jid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)            # noqa: E731
        self.root_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, self.robot.root_body)
        self.arm_qadr = np.array([m.jnt_qposadr[jid(n)] for n in self.robot.arm_joints])
        self.arm_dadr = np.array([m.jnt_dofadr[jid(n)] for n in self.robot.arm_joints])
        self.hand_qadr = np.array([m.jnt_qposadr[jid(n)] for n in self.robot.hand_joints],
                                  dtype=int)
        joint_to_act = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)
                        if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT}
        names = (*self.robot.arm_joints, *self.robot.hand_joints)
        missing = [n for n in names if jid(n) not in joint_to_act]
        if missing:
            raise RuntimeError(f"no position actuator on {missing}")
        self.joint_act = np.array([joint_to_act[jid(n)] for n in names])
        self.grip_act = (mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, self.robot.gripper_actuator)
                         if self.robot.is_gripper else -1)
        self.grip_qadr = (m.jnt_qposadr[jid("left_driver_joint")]
                          if self.robot.is_gripper else -1)
        self.robot_bodies = np.array([b for b in range(m.nbody)
                                      if m.body_rootid[b] == self.root_id])
        self._robot_body_set = set(self.robot_bodies.tolist())
        self.robot_geom = np.isin(m.geom_bodyid, self.robot_bodies)
        self.cam_ids = {c.name: mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, c.name)
                        for c in self.cameras}
        if self.robot.wrist_camera_body:
            wid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, "wrist")
            if wid >= 0:
                self.cam_ids["wrist"] = wid
        self.tcp_site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, "tcp")
        self._free_qadr = {}
        for b in range(m.nbody):
            if m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == mj.mjtJoint.mjJNT_FREE:
                name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b)
                self._free_qadr[name] = int(m.jnt_qposadr[m.body_jntadr[b]])

    # ── state ────────────────────────────────────────────────────────────────
    @property
    def dt_control(self) -> float:
        return 1.0 / self.control_hz

    def home_state(self) -> np.ndarray:
        if self.robot.is_gripper:
            return np.r_[np.asarray(self.robot.home, dtype=float), 0.0]
        return np.r_[np.asarray(self.robot.home, dtype=float),
                     np.zeros(len(self.robot.hand_joints))]

    def robot_state(self) -> np.ndarray:
        """CEI ``qpos``: arm joints + measured opening, or every joint of the hand."""
        d = self.data
        arm = d.qpos[self.arm_qadr]
        if self.robot.is_gripper:
            return np.r_[arm, opening_from_driver(float(d.qpos[self.grip_qadr]))]
        return np.r_[arm, d.qpos[self.hand_qadr]]

    def _apply_ctrl(self, target: np.ndarray) -> None:
        n = len(self.joint_act)
        self.data.ctrl[self.joint_act] = target[:n]
        if self.robot.is_gripper:
            self.data.ctrl[self.grip_act] = float(np.clip(target[n], 0.0, 1.0)) * 255.0

    def set_robot_state(self, q: np.ndarray, *, settle_steps: int = 0) -> None:
        q = np.asarray(q, dtype=float)
        if q.shape != (self.robot.state_dim,):
            raise ValueError(f"expected {self.robot.state_dim} values, got {q.shape}")
        d = self.data
        d.qpos[self.arm_qadr] = q[: len(self.arm_qadr)]
        if len(self.hand_qadr):
            d.qpos[self.hand_qadr] = q[len(self.arm_qadr):]
        d.qvel[:] = 0.0
        self._apply_ctrl(q)
        self._prev_target = q.copy()
        self.mujoco.mj_forward(self.model, d)
        for _ in range(settle_steps):
            self.mujoco.mj_step(self.model, d)

    def reset(self, seed: int, *, init_state: np.ndarray | None = None,
              home_noise: float = 0.0, settle_s: float = 0.3) -> np.random.Generator:
        """New episode: sample the layout from ``seed``, place the robot, let it settle.

        Returns the episode's generator, already advanced past the layout and the home
        noise, so a scripted expert that keeps drawing from it stays reproducible.
        """
        mj = self.mujoco
        mj.mj_resetData(self.model, self.data)
        rng = np.random.default_rng(int(seed))
        layout = self.task.sample_layout(rng)
        for body, (pos, quat) in layout.items():
            a = self._free_qadr[body]
            self.data.qpos[a:a + 3] = pos
            self.data.qpos[a + 3:a + 7] = quat
        q0 = self.home_state() if init_state is None else np.asarray(init_state, dtype=float)
        if home_noise > 0 and init_state is None:
            q0 = q0.copy()
            q0[: len(self.arm_qadr)] += rng.normal(0.0, home_noise, len(self.arm_qadr))
        self.set_robot_state(q0, settle_steps=int(round(settle_s / self.model.opt.timestep)))
        self.layout = {k: (np.asarray(p).tolist(), np.asarray(q).tolist())
                       for k, (p, q) in layout.items()}
        return rng

    def step(self, target: np.ndarray, on_substep=None) -> None:
        """Advance one control period towards ``target`` (CEI qpos space). ``on_substep(k)``,
        if given, is called after physics substep k = 1 .. substeps (e.g. to film between
        control steps; it must not change the state)."""
        target = np.asarray(target, dtype=float)
        prev = self._prev_target if self._prev_target is not None else target
        for k in range(1, self.substeps + 1):
            self._apply_ctrl(prev + (target - prev) * (k / self.substeps))
            self.mujoco.mj_step(self.model, self.data)
            if on_substep is not None:
                on_substep(k)
        self._prev_target = target.copy()

    # ── object queries ───────────────────────────────────────────────────────
    def body_id(self, name: str) -> int:
        bid = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(name)
        return bid

    def body_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.body_id(name)
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def body_velocity(self, name: str) -> np.ndarray:
        """(linear xyz, angular xyz) in the world frame."""
        v = np.zeros(6)
        self.mujoco.mj_objectVelocity(self.model, self.data, self.mujoco.mjtObj.mjOBJ_BODY,
                                      self.body_id(name), v, 0)
        return np.r_[v[3:], v[:3]]

    def robot_touches(self, name: str) -> bool:
        b = self.body_id(name)
        gb = self.model.geom_bodyid
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1, b2 = int(gb[c.geom1]), int(gb[c.geom2])
            if (b1 == b and b2 in self._robot_body_set) or (b2 == b and b1 in self._robot_body_set):
                return True
        return False

    def robot_table_contact(self) -> bool:
        """Any contact between the robot and the surface the objects stand on, the table top
        or, in the floor scene, the floor (a sign of a bad motion)."""
        top = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_GEOM,
                                     SUPPORT_GEOM[self.scene_name])
        gb = self.model.geom_bodyid
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == top and int(gb[c.geom2]) in self._robot_body_set:
                return True
            if c.geom2 == top and int(gb[c.geom1]) in self._robot_body_set:
                return True
        return False

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        if self.tcp_site < 0:
            raise RuntimeError(f"{self.robot.name} has no tcp site")
        return (self.data.site_xpos[self.tcp_site].copy(),
                self.data.site_xmat[self.tcp_site].reshape(3, 3).copy())

    # ── rendering ────────────────────────────────────────────────────────────
    def _get_renderer(self):
        if self._renderer is None:
            mj = self.mujoco
            self._renderer = mj.Renderer(self.model, height=self.height, width=self.width)
            if self.double_sided:          # the XHand meshes are open surfaces
                self._renderer.scene.flags[mj.mjtRndFlag.mjRND_CULL_FACE] = False
            self._opt_full = mj.MjvOption()
            self._opt_no_robot = mj.MjvOption()
            # robot visual geoms are group 2 in both MJCFs; the scene uses group 0
            self._opt_no_robot.geomgroup[2] = 0
        return self._renderer

    def _sized_renderer(self, size: tuple[int, int]):
        """A renderer at another image size (width, height), e.g. for a high-resolution video
        beside the policy's view; one per size, cached. A renderer's offscreen buffer is
        allocated when it is made, from the model's offwidth/offheight, so those are raised
        first when the size needs it (renderers made earlier keep their buffers)."""
        size = (int(size[0]), int(size[1]))
        if size == (self.width, self.height):
            return self._get_renderer()
        r = self._sized.get(size)
        if r is None:
            self._get_renderer()                                     # the scene options
            mj, g = self.mujoco, self.model.vis.global_
            g.offwidth, g.offheight = max(int(g.offwidth), size[0]), max(int(g.offheight), size[1])
            r = mj.Renderer(self.model, height=size[1], width=size[0])
            if self.double_sided:
                r.scene.flags[mj.mjtRndFlag.mjRND_CULL_FACE] = False
            self._sized[size] = r
        return r

    def render(self, camera: str, *, hide_robot: bool = False,
               size: tuple[int, int] | None = None) -> np.ndarray:
        """RGB uint8 (H, W, 3), at the scene's image size or at ``size`` = (width, height).
        The camera's vertical field of view is fixed, so a size with the same aspect ratio
        frames the same view."""
        r = self._get_renderer() if size is None else self._sized_renderer(size)
        opt = self._opt_no_robot if hide_robot else self._opt_full
        r.update_scene(self.data, camera=self.cam_ids[camera], scene_option=opt)
        return r.render().copy()

    def render_robot_mask(self, camera: str) -> np.ndarray:
        """bool (H, W): pixels where the robot is the visible surface."""
        r = self._get_renderer()
        r.enable_segmentation_rendering()
        try:
            r.update_scene(self.data, camera=self.cam_ids[camera], scene_option=self._opt_full)
            seg = r.render()
        finally:
            r.disable_segmentation_rendering()
        ids, types = seg[..., 0], seg[..., 1]
        is_geom = (types == int(self.mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        out = np.zeros(ids.shape, dtype=bool)
        out[is_geom] = self.robot_geom[ids[is_geom]]
        return out

    def close(self) -> None:
        for r in [self._renderer, *self._sized.values()]:
            if r is not None:
                try:
                    r.close()
                except Exception:                                    # noqa: BLE001
                    pass
        self._renderer = None
        self._sized = {}

    # ── cameras in the SPACES fitter's format ─────────────────────────────────
    def camera_intrinsics(self, camera: str) -> dict:
        fovy = float(self.model.cam_fovy[self.cam_ids[camera]])
        fy = (self.height / 2.0) / math.tan(math.radians(fovy) / 2.0)
        # MuJoCo renders square pixels with the principal point at the image centre.
        return {"fx": fy, "fy": fy, "cx": self.width / 2.0, "cy": self.height / 2.0,
                "width": self.width, "height": self.height}

    def camera_T_in_root(self, camera: str) -> np.ndarray:
        """4x4 camera-in-robot-root pose, OpenCV axes (x right, y down, z forward)."""
        self.mujoco.mj_forward(self.model, self.data)
        if not (np.allclose(self.data.xpos[self.root_id], 0.0)
                and np.allclose(self.data.xmat[self.root_id].reshape(3, 3), np.eye(3))):
            raise RuntimeError("the robot root is not at the world origin")
        cid = self.cam_ids[camera]
        R_mj = self.data.cam_xmat[cid].reshape(3, 3)
        T = np.eye(4)
        T[:3, :3] = R_mj @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = self.data.cam_xpos[cid]
        return T

    def extrinsic_record(self, camera: str) -> dict:
        """The ``extrinsic.json`` the fitter would write, but exact."""
        return {
            "T_cam_in_urdf_root": self.camera_T_in_root(camera).tolist(),
            "convention": "opencv (x-right, y-down, z-forward)",
            "intrinsics": self.camera_intrinsics(camera),
            # The pipeline's name for the source robot's root; in this scene it is the
            # MJCF body below, at the world origin.
            "urdf_root_link": "panda_link0",
            "sim_root_body": self.robot.root_body,
            "camera": camera,
            "fit_stats": {"mode": "ground_truth_sim",
                          "note": "exact camera pose from the simulator (spaces.sim)"},
        }
