"""Several robots in ONE scene on the floor, each replaying its own trajectory, filmed at high resolution: a row of
robots doing the same task and layout (``--task --episode``), or a grid (``--row`` per task: rows = tasks, each with
its own layout; columns = robots).

Each robot gets a cell: its model (as in its own simulation scene: actuators, gravity compensation, appearance) and
its own copy of its row's task objects, at the layout of the row's episode seed, shifted together to the cell's
place. Names are prefixed per cell (``c<i>_``). Every robot is driven the way spaces.sim drives it alone (position
servos, targets interpolated over the physics substeps of each 15 Hz control step) and replays either its own
recorded demonstration (``demo``: the commands it recorded, from the episode's seed and home noise, e.g. the
Franka's scripted demos) or a retargeted trajectory (``traj``: a deliverable's joint trajectory, open loop from its
first frame, like ``eval --mode replay``). Robots that finish first hold their last target.

Placement: the robots stand next to each other. A first
physics pass, with the cells far apart, measures every cell's envelope -- the box its robot (visual meshes) and its
objects occupy over the whole replay -- and the cells are then packed so that neighbouring envelopes are ``--gap``
apart (columns in y, rows in x, the first row at the back); no robot can touch another or another cell's objects.
``--gap -1``: fixed spacing (SPACING, ROW_SPACING) instead.

The scene has no table (the floor at z = 0, like SPACES_SIM_SCENE=floor), no shadows, no walls (``--walls`` adds
them), a light floor and sky (``--theme dark``: the spaces.sim scene's colours), one even overhead light (with the
headlight and fill light of spaces.sim's scenes; the robots' own spotlights are left out), and two
cameras, ``front`` and ``oblique`` (from the front right), each placed where all the cells fit in its frame
(fit_camera; directions ROW_CAMERAS for a row, GRID_CAMERAS for a grid). Each cell's task outcome is checked with
the task's own success and clean checks.

    python -m spaces.sim.lineup --task cube_in_bowl --episode cube_in_bowl_0000000 \\
        --cell franka_robotiq:demo:data/sim_floor_cei --cell ur7e_xhand:traj:data/sim_cei_final ... \\
        --out data/sim_lineup                                    # one row, 3840x1600
    python -m spaces.sim.lineup --row cube_in_bowl_0000000 --row stack_cubes_0100000 --row can_on_plate_0200001 \\
        --cell ... --out data/sim_lineup                         # 3 tasks x the robots, 3840x2160
"""
from __future__ import annotations

import argparse
import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

SPACING = 1.2                        # m between columns with --gap -1
ROW_SPACING = 2.0                    # m between rows with --gap -1
PACK_GAP = 0.05                      # m between neighbouring cells' envelopes (the default packing)
MEASURE_SPACING = (3.0, 2.5)         # (row, column) spacing of the envelope pass: no robot reaches another cell
CONTROL_HZ, SUBSTEPS = 15, 34        # as spaces.sim.scene
# Floor (checker) and sky (gradient, top -> bottom) colours. "light" (the default): a light floor and sky;
# "dark": the spaces.sim scene's own.
THEMES = {"light": {"floor": ("0.87 0.87 0.88", "0.80 0.80 0.82"), "sky": ("1 1 1", "0.89 0.91 0.94")},
          "dark": {"floor": ("0.42 0.42 0.44", "0.36 0.36 0.38"), "sky": ("0.78 0.80 0.82", "0.45 0.47 0.50")}}
# A cell's content in its own frame when it is not measured (x, y, z ranges: every robot over its motion, the
# objects), for framing
CELL_BOX = ((-0.70, 0.80), (-0.60, 0.60), (0.0, 1.15))
# Camera directions: azimuth (deg, from +x toward +y; the robots face +x), elevation (deg), vertical field of view
ROW_CAMERAS = {"front": (0.0, 6.0, 26.0), "oblique": (-35.0, 11.0, 30.0)}
GRID_CAMERAS = {"front": (0.0, 42.0, 24.0), "oblique": (-35.0, 35.0, 24.0)}


def _fmt(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.atleast_1d(v))


def _absolute_files(root: ET.Element) -> None:
    """Every mesh / texture / hfield file as an absolute path, so no meshdir of any spec matters after attach."""
    comp = root.find("compiler")
    dirs = {"mesh": (comp.get("meshdir") if comp is not None else None) or "",
            "texture": (comp.get("texturedir") if comp is not None else None) or (comp.get("meshdir") if comp is not None else "") or "",
            "hfield": (comp.get("meshdir") if comp is not None else None) or ""}
    asset = root.find("asset")
    if asset is not None:
        for el in asset:
            f = el.get("file")
            if f and not os.path.isabs(f) and el.tag in dirs:
                el.set("file", str(Path(dirs[el.tag]) / f))
    if comp is not None:
        for k in ("meshdir", "texturedir", "assetdir"):
            comp.attrib.pop(k, None)


def cell_places(n_rows: int, n_cols: int, row_x=None, col_y=None) -> list[tuple[float, float]]:
    """(x, y) of every cell, row by row: the first row at the back (smallest x), the first column on the front
    camera's left (smallest y). Default: the fixed spacing."""
    row_x = list(row_x) if row_x is not None else [ROW_SPACING * (r - (n_rows - 1) / 2) for r in range(n_rows)]
    col_y = list(col_y) if col_y is not None else [SPACING * (c - (n_cols - 1) / 2) for c in range(n_cols)]
    return [(float(row_x[r]), float(col_y[c])) for r in range(n_rows) for c in range(n_cols)]


def box_corners(boxes) -> np.ndarray:
    """The 8 corners of every (lo, hi) box."""
    return np.array([[(lo, hi)[i & 1][0], (lo, hi)[(i >> 1) & 1][1], (lo, hi)[(i >> 2) & 1][2]]
                     for lo, hi in boxes for i in range(8)], dtype=float)


def default_boxes(places):
    lo, hi = np.array([b[0] for b in CELL_BOX]), np.array([b[1] for b in CELL_BOX])
    return [(lo + [x, y, 0.0], hi + [x, y, 0.0]) for x, y in places]


def project(points, pos, look, fovy: float, aspect: float):
    """Normalised image coordinates (x right, y up; +-1 at the frame's edges) and depths of ``points`` for a camera
    at ``pos`` looking at ``look`` (up = +z), as MuJoCo renders it."""
    f = np.asarray(look, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    ty = np.tan(np.radians(fovy) / 2)
    v = np.asarray(points, float) - np.asarray(pos, float)
    z = v @ f
    return (v @ r) / (z * ty * aspect), (v @ u) / (z * ty), z


def fit_camera(points, azimuth: float, elevation: float, fovy: float, aspect: float, margin: float = 0.04):
    """(position, look-at point) of a camera seeing ``points`` from ``azimuth`` / ``elevation`` (deg) as close as
    it can with every point inside the frame, ``margin`` (fraction of the half-width / half-height) from its edges,
    and the points' projection centred."""
    P = np.asarray(points, float)
    az, el = np.radians(azimuth), np.radians(elevation)
    back = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])      # look-at -> camera

    def fits(look, d):
        x, y, z = project(P, look + d * back, look, fovy, aspect)
        return bool((z > 0.05).all() and np.abs(x).max() <= 1 - margin and np.abs(y).max() <= 1 - margin)

    look = P.mean(axis=0)
    hi = 500.0
    for _ in range(12):
        lo, hi = 0.1, 500.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if fits(look, mid) else (mid, hi)
        x, y, z = project(P, look + hi * back, look, fovy, aspect)
        cx, cy = 0.5 * (x.max() + x.min()), 0.5 * (y.max() + y.min())
        if max(abs(cx), abs(cy)) < 2e-3:
            break
        f = -back
        r = np.cross(f, [0.0, 0.0, 1.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        zc, ty = float(np.median(z)), np.tan(np.radians(fovy) / 2)
        look = look + r * (cx * zc * ty * aspect) + u * (cy * zc * ty)
    return look + hi * back, look


def base_xml(n_rows: int, n_cols: int, width: int, height: int, walls: bool = False, theme: str = "light",
             places=None, boxes=None, cams_out: dict | None = None) -> str:
    """The shared scene: options as spaces.sim scenes, a large floor (the table top's friction) under the sky,
    optionally walls, and the two cameras, fitted to ``boxes`` (each cell's content, world frame; default CELL_BOX
    around ``places``)."""
    from spaces.rendering.render_sim import apply_sim_lighting
    from spaces.sim.robots import lookat_xyaxes

    th = THEMES[theme]
    places = places or cell_places(n_rows, n_cols)
    pts = box_corners(boxes or default_boxes(places))
    pts[:, 2] = np.maximum(pts[:, 2], 0.0)
    root = ET.Element("mujoco", model="cei_sim_lineup")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true", balanceinertia="true")
    ET.SubElement(root, "option", timestep=f"{1.0 / (CONTROL_HZ * SUBSTEPS):.9g}", cone="elliptic", impratio="10",
                  integrator="implicitfast")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(max(width, 640)), offheight=str(max(height, 480)))
    ET.SubElement(visual, "quality", shadowsize="4096")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="tex_sky", type="skybox", builtin="gradient", rgb1=th["sky"][0],
                  rgb2=th["sky"][1], width="256", height="256")
    ET.SubElement(asset, "texture", name="tex_floor", type="2d", builtin="checker", rgb1=th["floor"][0],
                  rgb2=th["floor"][1], width="512", height="512")
    ET.SubElement(asset, "material", name="mat_floor", texture="tex_floor", texrepeat="50 50", reflectance="0")
    ET.SubElement(asset, "material", name="mat_wall", rgba="0.80 0.78 0.74 1", specular="0.05")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="scene_floor", type="plane", pos="0 0 0", size=_fmt((25, 25, 0.05)),
                  material="mat_floor", friction="1.0 0.005 0.0001")
    # one even overhead light for the whole floor (the robots' own spotlights, removed in Lineup, left bright pools
    # and bands on it), with the headlight and fill light of apply_sim_lighting
    ET.SubElement(world, "light", name="lineup_sun", directional="true", pos="0 0 6", dir="-0.25 0.15 -1",
                  diffuse="0.55 0.55 0.55", specular="0.15 0.15 0.15", castshadow="false")
    x_back, x_front = pts[:, 0].min() - 1.2, pts[:, 0].max() + 4.0
    half = np.abs(pts[:, 1]).max() + 1.0
    xc, xh = (x_back + x_front) / 2, (x_front - x_back) / 2
    for name, pos, size in ((("scene_wall_back", (x_back, 0, 1.2), (0.02, half, 1.6)),
                             ("scene_wall_left", (xc, half, 1.2), (xh, 0.02, 1.6)),
                             ("scene_wall_right", (xc, -half, 1.2), (xh, 0.02, 1.6))) if walls else ()):
        ET.SubElement(world, "geom", name=name, type="box", pos=_fmt(pos), size=_fmt(size), material="mat_wall",
                      contype="0", conaffinity="0")
    for name, (az, el, fovy) in (ROW_CAMERAS if n_rows == 1 else GRID_CAMERAS).items():
        pos, look = fit_camera(pts, az, el, fovy, width / height)
        ET.SubElement(world, "camera", name=name, mode="fixed", pos=_fmt(pos), fovy=f"{fovy:g}",
                      xyaxes=lookat_xyaxes(pos, look))
        if cams_out is not None:
            cams_out[name] = {"pos": [round(float(v), 4) for v in pos], "look": [round(float(v), 4) for v in look],
                              "fovy": fovy, "azimuth": az, "elevation": el}
    apply_sim_lighting(root)
    return ET.tostring(root, encoding="unicode")


class Cell:
    """One robot and its objects in the shared model (names prefixed ``c<i>_``), driven like spaces.sim.scene drives
    a robot alone, with the Task-facing queries (body_pose, body_velocity, robot_touches) its checks need."""

    def __init__(self, lineup, i: int, robot: str, task: str, place):
        import mujoco as mj

        from .robots import get_robot
        from .tasks import get_task

        self.mj, self.lu, self.i = mj, lineup, i
        self.robot, self.task = get_robot(robot), get_task(task)
        x, y = (0.0, float(place)) if np.isscalar(place) else (float(place[0]), float(place[1]))
        self.prefix, self.offset = f"c{i}_", np.array([x, y, 0.0])
        self.row = self.col = 0
        self.prev = None

    def index(self, m) -> None:
        mj, p, r = self.mj, self.prefix, self.robot
        jid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, p + n)       # noqa: E731
        for n in (*r.arm_joints, *r.hand_joints):
            if jid(n) < 0:
                raise RuntimeError(f"{p}{n} not in the lineup model")
        self.arm_qadr = np.array([m.jnt_qposadr[jid(n)] for n in r.arm_joints])
        self.hand_qadr = np.array([m.jnt_qposadr[jid(n)] for n in r.hand_joints], dtype=int)
        to_act = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu) if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT}
        self.joint_act = np.array([to_act[jid(n)] for n in (*r.arm_joints, *r.hand_joints)])
        self.grip_act = mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, p + r.gripper_actuator) if r.is_gripper else -1
        self.grip_qadr = m.jnt_qposadr[jid("left_driver_joint")] if r.is_gripper else -1
        root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, p + r.root_body)
        self.robot_bodies = {b for b in range(m.nbody) if m.body_rootid[b] == root}
        self.free_qadr = {}
        for b in range(m.nbody):
            name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or ""
            if name.startswith(p) and m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == mj.mjtJoint.mjJNT_FREE:
                self.free_qadr[name[len(p):]] = int(m.jnt_qposadr[m.body_jntadr[b]])

    # spaces.sim.scene's control and state, for this cell
    def state(self) -> np.ndarray:
        from .robots import opening_from_driver

        d = self.lu.data
        arm = d.qpos[self.arm_qadr]
        if self.robot.is_gripper:
            return np.r_[arm, opening_from_driver(float(d.qpos[self.grip_qadr]))]
        return np.r_[arm, d.qpos[self.hand_qadr]]

    def apply(self, target) -> None:
        d, n = self.lu.data, len(self.joint_act)
        d.ctrl[self.joint_act] = target[:n]
        if self.robot.is_gripper:
            d.ctrl[self.grip_act] = float(np.clip(target[n], 0.0, 1.0)) * 255.0

    def place(self, seed: int, q0, home_noise: float = 0.0) -> None:
        """Objects at the seed's layout (shifted into the cell), the robot at q0 (or home + the seed's noise)."""
        d = self.lu.data
        rng = np.random.default_rng(int(seed))
        for body, (pos, quat) in self.task.sample_layout(rng).items():
            a = self.free_qadr[body]
            d.qpos[a:a + 3] = np.asarray(pos) + self.offset
            d.qpos[a + 3:a + 7] = quat
        if q0 is None:
            q0 = np.r_[np.asarray(self.robot.home, dtype=float), np.zeros(1 if self.robot.is_gripper else len(self.robot.hand_joints))]
            if home_noise > 0:
                q0[: len(self.arm_qadr)] += rng.normal(0.0, home_noise, len(self.arm_qadr))
        q0 = np.asarray(q0, dtype=float)
        d.qpos[self.arm_qadr] = q0[: len(self.arm_qadr)]
        if len(self.hand_qadr):
            d.qpos[self.hand_qadr] = q0[len(self.arm_qadr):]
        self.apply(q0)
        self.prev = q0.copy()

    # the queries spaces.sim.tasks' checks make of a scene
    def body_pose(self, name: str):
        b = self.mj.mj_name2id(self.lu.model, self.mj.mjtObj.mjOBJ_BODY, self.prefix + name)
        return self.lu.data.xpos[b].copy() - self.offset, self.lu.data.xmat[b].reshape(3, 3).copy()

    def body_velocity(self, name: str):
        v = np.zeros(6)
        b = self.mj.mj_name2id(self.lu.model, self.mj.mjtObj.mjOBJ_BODY, self.prefix + name)
        self.mj.mj_objectVelocity(self.lu.model, self.lu.data, self.mj.mjtObj.mjOBJ_BODY, b, v, 0)
        return np.r_[v[3:], v[:3]]

    def robot_touches(self, name: str) -> bool:
        m, d = self.lu.model, self.lu.data
        b = self.mj.mj_name2id(m, self.mj.mjtObj.mjOBJ_BODY, self.prefix + name)
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 == b and b2 in self.robot_bodies) or (b2 == b and b1 in self.robot_bodies):
                return True
        return False


class Lineup:
    control_hz, substeps = CONTROL_HZ, SUBSTEPS

    def __init__(self, robots: list[str], tasks, *, width: int = 3840, height: int = 1600, walls: bool = False,
                 theme: str = "light", row_x=None, col_y=None, boxes=None):
        """``tasks``: one task (a row of ``robots``) or a list (a grid: one row per task, row by row). ``row_x`` /
        ``col_y``: the rows' x and the columns' y (default: the fixed spacing); ``boxes``: each cell's content in
        the world frame, for framing (default CELL_BOX)."""
        import mujoco as mj

        from .appearance import reference_appearance_hook
        from .robots import get_robot, prepare_robot_tree
        from .tasks import get_task

        self.mj = mj
        tasks = [tasks] if isinstance(tasks, str) else list(tasks)
        n_rows, n_cols = len(tasks), len(robots)
        self.grid = (n_rows, n_cols)
        places = cell_places(n_rows, n_cols, row_x, col_y)
        self.cams: dict = {}
        spec = mj.MjSpec.from_string(base_xml(n_rows, n_cols, width, height, walls=walls, theme=theme,
                                              places=places, boxes=boxes, cams_out=self.cams))
        self.cells = []
        self.double_sided = False
        for i, (x, y) in enumerate(places):
            r, task = robots[i % n_cols], tasks[i // n_cols]
            cell = Cell(self, i, r, task, (x, y))
            cell.row, cell.col = i // n_cols, i % n_cols
            tree = prepare_robot_tree(get_robot(r), wrist_camera=False)
            _absolute_files(tree)
            wb = tree.find("worldbody")
            for light in wb.findall("light"):          # the scene's own light instead (base_xml)
                wb.remove(light)
            child = mj.MjSpec.from_string(ET.tostring(tree, encoding="unicode"))
            hook = reference_appearance_hook(r) if get_robot(r).appearance else None
            if hook is not None:
                self.double_sided |= bool(hook(child))
            spec.attach(child, prefix=cell.prefix, frame=spec.worldbody.add_frame(pos=[x, y, 0.0]))
            oroot = ET.Element("mujoco")
            ET.SubElement(oroot, "compiler", angle="radian", autolimits="true")
            asset, world = ET.SubElement(oroot, "asset"), ET.SubElement(oroot, "worldbody")
            get_task(task).build(asset, world)
            spec.attach(mj.MjSpec.from_string(ET.tostring(oroot, encoding="unicode")), prefix=cell.prefix,
                        frame=spec.worldbody.add_frame(pos=[x, y, 0.0]))
            self.cells.append(cell)
        self.model = spec.compile()
        m = self.model
        m.light_castshadow[:] = 0                   # no shadows, as the data
        m.light_mode[m.light_bodyid == 0] = int(mj.mjtCamLight.mjCAMLIGHT_FIXED)
        self.data = mj.MjData(m)
        for c in self.cells:
            c.index(m)
        # robot geoms collide with the world and the objects, never with each other (spaces.sim.scene)
        robot = np.zeros(m.ngeom, dtype=bool)
        for c in self.cells:
            robot |= np.isin(m.geom_bodyid, list(c.robot_bodies))
        live = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        m.geom_contype[live & robot] = 2
        m.geom_conaffinity[live & robot] = 1
        m.geom_conaffinity[live & ~robot] = m.geom_conaffinity[live & ~robot] | 2
        self.size = (width, height)
        self._renderer = None

    def settle(self, seconds: float = 0.3) -> None:
        self.mj.mj_forward(self.model, self.data)
        for _ in range(int(round(seconds * CONTROL_HZ * SUBSTEPS))):
            self.mj.mj_step(self.model, self.data)

    def step(self, targets, on_substep=None) -> None:
        """One control period: every cell's servos move from its previous target to its new one."""
        for k in range(1, SUBSTEPS + 1):
            for c, t in zip(self.cells, targets):
                c.apply(c.prev + (t - c.prev) * (k / SUBSTEPS))
            self.mj.mj_step(self.model, self.data)
            if on_substep is not None:
                on_substep(k)
        for c, t in zip(self.cells, targets):
            c.prev = np.asarray(t, dtype=float).copy()

    def render(self, camera: str) -> np.ndarray:
        mj = self.mj
        if self._renderer is None:
            self._renderer = mj.Renderer(self.model, height=self.size[1], width=self.size[0])
            if self.double_sided:
                self._renderer.scene.flags[mj.mjtRndFlag.mjRND_CULL_FACE] = False
        self._renderer.update_scene(self.data, camera=mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, camera))
        return self._renderer.render().copy()


class Envelopes:
    """Per cell, the box (in the cell's frame) that its robot -- visual meshes, every ``stride``-th vertex; other
    visual geoms by bounding sphere -- and its objects (bounding spheres) have occupied; ``update`` after a step."""

    def __init__(self, lu: Lineup, stride: int = 4):
        import mujoco as mj

        m = lu.model
        self.lu, self.items = lu, []
        for c in lu.cells:
            mesh, sph = [], []
            objb = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, c.prefix + k) for k in c.free_qadr}
            for g in range(m.ngeom):
                b = int(m.geom_bodyid[g])
                if b in c.robot_bodies and m.geom_group[g] == 2:
                    if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
                        mid = m.geom_dataid[g]
                        mesh.append((g, m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                                     [::stride].copy()))
                    else:
                        sph.append(g)
                elif b in objb:
                    sph.append(g)
            self.items.append((mesh, sph))
        self.lo = np.full((len(lu.cells), 3), np.inf)
        self.hi = np.full((len(lu.cells), 3), -np.inf)

    def update(self) -> None:
        m, d = self.lu.model, self.lu.data
        for i, (c, (mesh, sph)) in enumerate(zip(self.lu.cells, self.items)):
            pts = [d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T for g, v in mesh]
            pts += [np.stack([d.geom_xpos[g] - m.geom_rbound[g], d.geom_xpos[g] + m.geom_rbound[g]]) for g in sph]
            P = np.concatenate(pts) - c.offset
            self.lo[i] = np.minimum(self.lo[i], P.min(axis=0))
            self.hi[i] = np.maximum(self.hi[i], P.max(axis=0))


def pack(lo, hi, n_rows: int, n_cols: int, gap: float, row_gap: float | None = None):
    """Rows' x and columns' y (centred on the origin) putting neighbouring cells' envelopes (``lo`` / ``hi``: per
    cell, row by row, in the cell's frame) ``gap`` apart: columns side by side in y, rows one behind the other in x
    (the first at the back); a column's width and a row's depth are the largest of their cells'."""
    row_gap = gap if row_gap is None else row_gap
    lo, hi = np.asarray(lo).reshape(n_rows, n_cols, 3), np.asarray(hi).reshape(n_rows, n_cols, 3)
    ylo, yhi = lo[:, :, 1].min(axis=0), hi[:, :, 1].max(axis=0)
    xlo, xhi = lo[:, :, 0].min(axis=1), hi[:, :, 0].max(axis=1)
    col_y, row_x = [0.0], [0.0]
    for c in range(1, n_cols):
        col_y.append(col_y[-1] + yhi[c - 1] - ylo[c] + gap)
    for r in range(1, n_rows):
        row_x.append(row_x[-1] + xhi[r - 1] - xlo[r] + row_gap)
    ym = 0.5 * (col_y[0] + ylo[0] + col_y[-1] + yhi[-1])
    xm = 0.5 * (row_x[0] + xlo[0] + row_x[-1] + xhi[-1])
    return [float(x - xm) for x in row_x], [float(y - ym) for y in col_y]


def load_demo(cei_root: Path, ep: str):
    """A recorded demonstration: its seed, home noise and per-step commands (7 arm targets + gripper)."""
    blob = json.loads((cei_root / ep / ep / f"{ep}.json").read_text())
    cmds = [np.r_[f["action_joint_targets"], f["action_gripper_command"]] for f in blob["frames"]
            if "action_joint_targets" in f]
    return blob["sim"], np.array(cmds)


def load_traj(final_root: Path, robot: str, ep: str):
    """A deliverable's retargeted trajectory, in the simulator's state joint order."""
    from .eval import JointMap, gripper_state
    from .robots import get_robot

    blob = json.loads((final_root / robot / ep / ep / f"{ep}.json").read_text())
    q = np.asarray([f["qpos"] for f in blob["frames"]], dtype=float)
    joints, q = gripper_state(robot, list(blob["qpos_joints"]), q)
    return blob["sim"], JointMap(joints, get_robot(robot).state_joints).to_scene(q)


def parse_rows(a) -> list[tuple[str, str]]:
    """(task, episode) per row, from --row [task:]episode (the task defaults to the episode name's prefix) or
    --task / --episode."""
    if a.row and (a.task or a.episode):
        raise SystemExit("give --row (a grid) or --task and --episode (one row), not both")
    if a.row:
        rows = []
        for s in a.row:
            task, _, ep = s.rpartition(":")
            rows.append((task or ep.rsplit("_", 1)[0], ep))
        return rows
    if a.task and a.episode:
        return [(a.task, a.episode)]
    raise SystemExit("give --task and --episode (one row) or --row per task (a grid)")


def _setup(lu: Lineup, specs, rows) -> list[np.ndarray]:
    """Place every cell's objects and robot for its row's episode; the per-step targets each cell replays."""
    plans = []
    for c in lu.cells:
        robot, kind, root = specs[c.col]
        ep = rows[c.row][1]
        if kind == "demo":
            sim, cmds = load_demo(root, ep)
            c.place(int(sim["seed"]), None, home_noise=float(sim.get("home_noise", 0.0)))
            plans.append(cmds)
        else:
            sim, q = load_traj(root, robot, ep)
            c.place(int(sim["seed"]), q[0])
            plans.append(q[1:])
    lu.settle()
    return plans


def run(a) -> dict:
    from .eval import film_rate, parse_size
    from .recorder import VideoWriter

    rows = parse_rows(a)
    grid = len(rows) > 1
    size = parse_size(a.size or ("3840x2160" if grid else "3840x1600"))
    specs = []
    for s in a.cell:
        robot, kind, root = s.split(":", 2)
        if kind not in ("demo", "traj"):
            raise SystemExit(f"--cell {s}: expected robot:demo:<dir> or robot:traj:<dir>")
        specs.append((robot, kind, Path(root)))
    robots, tasks = [r for r, _, _ in specs], [t for t, _ in rows]
    R, C = len(rows), len(robots)
    hold = int(round(a.hold_s * CONTROL_HZ))
    t0 = time.time()
    row_x = col_y = boxes = None
    packing = None
    if a.gap >= 0:
        # envelope pass: the cells far apart, physics only
        M = Lineup(robots, tasks, width=64, height=48, theme=a.theme,
                   row_x=[MEASURE_SPACING[0] * (r - (R - 1) / 2) for r in range(R)],
                   col_y=[MEASURE_SPACING[1] * (c - (C - 1) / 2) for c in range(C)])
        plans = _setup(M, specs, rows)
        env = Envelopes(M)
        env.update()
        for t in range(max(len(p) for p in plans) + hold):
            M.step([p[min(t, len(p) - 1)] for p in plans])
            env.update()
        row_x, col_y = pack(env.lo, env.hi, R, C, a.gap, a.row_gap)
        places = cell_places(R, C, row_x, col_y)
        boxes = [(lo + [x, y, 0.0], hi + [x, y, 0.0]) for (x, y), lo, hi in zip(places, env.lo, env.hi)]
        packing = {"gap": a.gap, "row_gap": a.gap if a.row_gap is None else a.row_gap,
                   "row_x": [round(v, 4) for v in row_x], "col_y": [round(v, 4) for v in col_y],
                   "envelopes": [{"lo": [round(float(v), 3) for v in lo], "hi": [round(float(v), 3) for v in hi]}
                                 for lo, hi in zip(env.lo, env.hi)], "seconds": round(time.time() - t0, 1)}
        print(f"[lineup] packed in {packing['seconds']} s: rows at x {packing['row_x']}, columns at y {packing['col_y']}",
              flush=True)
        del M, env
    lu = Lineup(robots, tasks, width=size[0], height=size[1], walls=a.walls, theme=a.theme, row_x=row_x,
                col_y=col_y, boxes=boxes)
    plans = _setup(lu, specs, rows)
    name = a.name or (("grid_" + "_".join(ep.rsplit("_", 1)[1] for _, ep in rows)) if grid else f"lineup_{rows[0][1]}")
    out = Path(a.out) / ("grid" if grid else rows[0][0])
    out.mkdir(parents=True, exist_ok=True)
    every, fps = film_rate(lu, a.fps)
    stills = sorted({max(0, int(round(s * CONTROL_HZ))) for s in (a.stills or [])})
    film = not (a.no_film or stills)
    writers = {cam: VideoWriter(out / f"{name}_{cam}.mp4", size[0], size[1], fps) for cam in a.cameras} if film else {}
    saved = []

    def frame():
        for cam, w in writers.items():
            w.write(lu.render(cam))

    def on_substep(k):
        if k % every == 0:
            frame()

    def still(t):
        if t in stills:
            import cv2

            for cam in a.cameras:
                p = out / f"{name}_{cam}_t{t / CONTROL_HZ:05.2f}.png"
                cv2.imwrite(str(p), cv2.cvtColor(lu.render(cam), cv2.COLOR_RGB2BGR))
                saved.append(str(p.relative_to(Path(a.out))))

    T = max(len(p) for p in plans) + hold
    first = [None] * len(lu.cells)
    try:
        frame()
        still(0)
        for t in range(T):
            lu.step([p[min(t, len(p) - 1)] for p in plans], on_substep=on_substep if film else None)
            still(t + 1)
            for i, c in enumerate(lu.cells):
                if first[i] is None and c.task.success(c)["success"]:
                    first[i] = t + 1
    finally:
        for w in writers.values():
            w.close()
    cells = []
    for c, p, f in zip(lu.cells, plans, first):
        robot, kind, _ = specs[c.col]
        task, ep = rows[c.row]
        info, clean = c.task.success(c), c.task.clean(c)
        cells.append({"row": c.row, "col": c.col, "task": task, "episode": ep, "robot": robot, "replay": kind,
                      "place": [round(float(v), 4) for v in c.offset[:2]], "steps": len(p),
                      "success": bool(info["success"]), "clean": bool(clean["success"]),
                      "first_success_s": None if f is None else round(f / CONTROL_HZ, 2)})
        print(f"[lineup] {ep} {robot:24s} ({kind}): {'success' if info['success'] else 'FAILED'}"
              f"{', clean' if clean['success'] else ', not clean'}", flush=True)
    res = {"name": name, "rows": [{"task": t, "episode": e} for t, e in rows], "columns": robots,
           "size": list(size), "fps": fps, "cameras": list(a.cameras), "camera_poses": lu.cams, "theme": a.theme,
           "walls": bool(a.walls), "packing": packing, "seconds": round(time.time() - t0, 1), "cells": cells,
           "stills": saved,
           "films": [str((out / f"{name}_{cam}.mp4").relative_to(Path(a.out))) for cam in a.cameras] if film else []}
    if not grid:
        res.update(task=rows[0][0], episode=rows[0][1])
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default=None, help="one row: the task")
    ap.add_argument("--episode", default=None, help="one row: the episode, e.g. cube_in_bowl_0000000 (its seed = the layout)")
    ap.add_argument("--row", action="append", default=[],
                    help="a grid: [task:]episode per row (rows = tasks, the first at the back); the task defaults to "
                         "the episode name's prefix")
    ap.add_argument("--cell", action="append", required=True,
                    help="robot:demo:<name>_cei (its recorded commands) or robot:traj:<name>_cei_final (a retargeted "
                         "trajectory); one per column, the first on the front camera's left")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None, help="output file stem (default lineup_<episode>, or grid_<layout ids>)")
    ap.add_argument("--size", default=None, help="default 3840x1600 for a row, 3840x2160 for a grid")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--cameras", nargs="+", default=["front", "oblique"])
    ap.add_argument("--hold_s", type=float, default=1.0)
    ap.add_argument("--gap", type=float, default=PACK_GAP,
                    help="m between neighbouring robots' motion envelopes (measured by a physics pass); negative: the "
                         "fixed spacing instead")
    ap.add_argument("--row_gap", type=float, default=None, help="the same between rows (default: --gap)")
    ap.add_argument("--theme", default="light", choices=sorted(THEMES), help="floor and sky colours")
    ap.add_argument("--stills", nargs="+", type=float, default=None,
                    help="instead of films: PNG stills at these times (s), from every camera")
    ap.add_argument("--no_film", action="store_true", help="physics and checks only (no renderer needed)")
    ap.add_argument("--walls", action="store_true", help="walls around the floor (default: none, the floor under the sky)")
    a = ap.parse_args(argv)
    res = run(a)
    bad = [f"{c['robot']} ({c['episode']})" for c in res["cells"] if not c["success"]]
    print(f"[lineup] -> {res['films'] or res['stills']}; failed: {bad or 'none'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
