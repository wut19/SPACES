"""Three tabletop pick-and-place tasks.

=================  ==========================================  ==========================
task               prompt                                      success
=================  ==========================================  ==========================
``cube_in_bowl``   put the red cube in the blue bowl           cube resting inside bowl
``stack_cubes``    stack the red cube on the green cube        red cube resting on green
``can_on_plate``   put the yellow can on the white plate       can upright on the plate
=================  ==========================================  ==========================

Every object is built from primitives (boxes and cylinders), so contacts are exact and
cheap and the scene needs no extra mesh assets. Each task owns its objects; a layout is
sampled per episode from a seed, so an episode is reproducible from ``(task, seed)``
alone -- which is what lets a retargeted trajectory be replayed later in the very scene
it was recorded in.

The success tests require the object to be at rest, released (no contact with the robot)
and in the goal configuration. They are evaluated on the simulator state, never on the
images.
"""
from __future__ import annotations

import dataclasses
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

# Reachable by both robots and fully inside both exterior views (see scene.py).
WORKSPACE_X = (0.38, 0.64)
WORKSPACE_Y = (-0.24, 0.24)

_OBJ_FRICTION = "1.0 0.01 0.0005"
_OBJ_SOLREF = "0.004 1"
_OBJ_SOLIMP = "0.95 0.99 0.001"


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.atleast_1d(v))


def _rgba_material(asset: ET.Element, name: str, rgba, *, specular=0.3, shininess=0.3) -> str:
    ET.SubElement(asset, "material", {"name": name, "rgba": _fmt(rgba),
                                      "specular": f"{specular}", "shininess": f"{shininess}"})
    return name


def _free_body(world: ET.Element, name: str) -> ET.Element:
    body = ET.SubElement(world, "body", {"name": name, "pos": "0 0 0.5"})
    ET.SubElement(body, "freejoint", {"name": f"{name}_joint"})
    return body


def obj_friction() -> str:
    """The task objects' MuJoCo friction (sliding torsional rolling): SPACES_SIM_OBJ_FRICTION
    if set (read when a scene is built), else the default. A contact uses the larger of its
    two geoms' coefficients, so this sets object-finger and object-table friction."""
    v = os.environ.get("SPACES_SIM_OBJ_FRICTION", "").strip()
    if not v:
        return _OBJ_FRICTION
    if len(v.split()) != 3 or any(float(x) < 0 for x in v.split()):
        raise ValueError(f"SPACES_SIM_OBJ_FRICTION={v!r}: expected 'sliding torsional rolling'")
    return v


def _geom(body: ET.Element, **attrs) -> ET.Element:
    base = {"friction": obj_friction(), "condim": "4", "solref": _OBJ_SOLREF,
            "solimp": _OBJ_SOLIMP, "group": "0"}
    base.update({k: (v if isinstance(v, str) else _fmt(v)) for k, v in attrs.items()})
    return ET.SubElement(body, "geom", base)


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


@dataclasses.dataclass
class GraspSpec:
    """Where and how the expert grasps the pick object, from the CURRENT sim state."""

    center: np.ndarray           # object centre, world
    yaws: tuple[float, ...]      # admissible gripper closing-axis yaws (world, radians)
    tcp_z: float                 # TCP height to grasp at
    bottom_z: float              # object's lowest point, world


@dataclasses.dataclass
class PlaceSpec:
    """Where the expert releases the object."""

    xy: np.ndarray
    surface_z: float             # height the object's bottom should come to rest on
    clearance: float = 0.012     # release this far above the surface


class Task:
    name: str = ""
    prompt: str = ""
    pick: str = ""               # body name of the object that is moved
    max_seconds: float = 20.0    # evaluation time limit

    def build(self, asset: ET.Element, world: ET.Element) -> None:
        raise NotImplementedError

    def sample_layout(self, rng: np.random.Generator) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """{body: (pos, quat_wxyz)} for every free object."""
        raise NotImplementedError

    def grasp(self, scene) -> GraspSpec:
        raise NotImplementedError

    def place(self, scene) -> PlaceSpec:
        raise NotImplementedError

    def success(self, scene) -> dict:
        raise NotImplementedError

    def clean(self, scene) -> dict:
        """A stricter check than ``success``, for picking clean examples (eval films): by
        default the success check with the object settled (slower than 1 cm/s)."""
        res = dict(self.success(scene))
        settled = float(np.linalg.norm(scene.body_velocity(self.pick)[:3])) < 0.01
        return {**res, "success": bool(res["success"] and settled), "settled": settled}

    # helpers shared by the tasks ------------------------------------------------
    @staticmethod
    def _separated(rng, radii: list[float], gap: float = 0.03, tries: int = 2000):
        lo = np.array([WORKSPACE_X[0], WORKSPACE_Y[0]])
        hi = np.array([WORKSPACE_X[1], WORKSPACE_Y[1]])
        for _ in range(tries):
            pts = [rng.uniform(lo + r * 0.5, hi - r * 0.5) for r in radii]
            ok = all(np.linalg.norm(pts[i] - pts[j]) > radii[i] + radii[j] + gap
                     for i in range(len(pts)) for j in range(i + 1, len(pts)))
            if ok:
                return pts
        raise RuntimeError("could not sample a collision-free layout")

    @staticmethod
    def _released_and_still(scene, body: str, *, vmax: float = 0.05) -> tuple[bool, bool]:
        released = not scene.robot_touches(body)
        still = float(np.linalg.norm(scene.body_velocity(body)[:3])) < vmax
        return released, still


class CubeInBowl(Task):
    name = "cube_in_bowl"
    prompt = "put the red cube in the blue bowl"
    pick = "obj_red_cube"
    CUBE = 0.0225                # half edge
    BOWL_R = 0.075               # inner radius
    BOWL_H = 0.045               # wall height
    WALL = 0.007                 # wall thickness
    BOTTOM = 0.008               # bottom thickness

    def build(self, asset, world):
        red = _rgba_material(asset, "mat_red_cube", (0.80, 0.10, 0.08, 1))
        blue = _rgba_material(asset, "mat_blue_bowl", (0.12, 0.30, 0.75, 1), specular=0.5)
        cube = _free_body(world, self.pick)
        _geom(cube, type="box", size=[self.CUBE] * 3, mass="0.05", material=red)
        bowl = _free_body(world, "obj_blue_bowl")
        _geom(bowl, type="cylinder", size=[self.BOWL_R + self.WALL, self.BOTTOM / 2],
              pos=[0, 0, self.BOTTOM / 2], mass="0.15", material=blue)
        n = 24
        r = self.BOWL_R + self.WALL / 2
        half_t = r * math.tan(math.pi / n) + 0.002
        for k in range(n):
            a = 2 * math.pi * k / n
            _geom(bowl, type="box", size=[self.WALL / 2, half_t, self.BOWL_H / 2],
                  pos=[r * math.cos(a), r * math.sin(a), self.BOWL_H / 2],
                  quat=yaw_quat(a), mass="0.01", material=blue)

    def sample_layout(self, rng):
        cube_xy, bowl_xy = self._separated(rng, [0.04, self.BOWL_R + self.WALL])
        return {
            self.pick: (np.r_[cube_xy, self.CUBE], yaw_quat(rng.uniform(-math.pi, math.pi))),
            "obj_blue_bowl": (np.r_[bowl_xy, 0.0], yaw_quat(rng.uniform(-math.pi, math.pi))),
        }

    def grasp(self, scene):
        pos, R = scene.body_pose(self.pick)
        yaw = math.atan2(R[1, 0], R[0, 0])
        return GraspSpec(center=pos, yaws=tuple(yaw + k * math.pi / 2 for k in range(4)),
                         tcp_z=max(pos[2], 0.028), bottom_z=pos[2] - self.CUBE)

    def place(self, scene):
        pos, _ = scene.body_pose("obj_blue_bowl")
        return PlaceSpec(xy=pos[:2].copy(), surface_z=pos[2] + self.BOTTOM, clearance=0.02)

    def success(self, scene):
        c, _ = scene.body_pose(self.pick)
        b, _ = scene.body_pose("obj_blue_bowl")
        inside = (np.linalg.norm(c[:2] - b[:2]) < self.BOWL_R - 0.01
                  and c[2] < b[2] + self.BOWL_H + 0.01)
        released, still = self._released_and_still(scene, self.pick)
        return {"success": bool(inside and released and still), "inside": bool(inside),
                "released": released, "still": still}


class StackCubes(Task):
    name = "stack_cubes"
    prompt = "stack the red cube on the green cube"
    pick = "obj_red_cube"
    RED = 0.0225
    GREEN = 0.0275

    def build(self, asset, world):
        red = _rgba_material(asset, "mat_red_cube", (0.80, 0.10, 0.08, 1))
        green = _rgba_material(asset, "mat_green_cube", (0.12, 0.58, 0.20, 1))
        cube = _free_body(world, self.pick)
        _geom(cube, type="box", size=[self.RED] * 3, mass="0.05", material=red)
        base = _free_body(world, "obj_green_cube")
        _geom(base, type="box", size=[self.GREEN] * 3, mass="0.12", material=green)

    def sample_layout(self, rng):
        red_xy, green_xy = self._separated(rng, [0.04, 0.05], gap=0.06)
        return {
            self.pick: (np.r_[red_xy, self.RED], yaw_quat(rng.uniform(-math.pi, math.pi))),
            "obj_green_cube": (np.r_[green_xy, self.GREEN],
                               yaw_quat(rng.uniform(-math.pi, math.pi))),
        }

    def grasp(self, scene):
        pos, R = scene.body_pose(self.pick)
        yaw = math.atan2(R[1, 0], R[0, 0])
        return GraspSpec(center=pos, yaws=tuple(yaw + k * math.pi / 2 for k in range(4)),
                         tcp_z=max(pos[2], 0.028), bottom_z=pos[2] - self.RED)

    def place(self, scene):
        pos, _ = scene.body_pose("obj_green_cube")
        return PlaceSpec(xy=pos[:2].copy(), surface_z=pos[2] + self.GREEN, clearance=0.008)

    def success(self, scene):
        r, _ = scene.body_pose(self.pick)
        g, _ = scene.body_pose("obj_green_cube")
        on_top = (np.linalg.norm(r[:2] - g[:2]) < 0.025
                  and abs(r[2] - (g[2] + self.GREEN + self.RED)) < 0.01)
        base_down = abs(g[2] - self.GREEN) < 0.005
        released, still = self._released_and_still(scene, self.pick)
        return {"success": bool(on_top and base_down and released and still),
                "on_top": bool(on_top), "base_on_table": bool(base_down),
                "released": released, "still": still}

    def clean(self, scene):
        """The success check passes with tolerances that also let a red cube count that is
        tilted on an edge or leaning on a finger; a clean stack also has the red cube lying
        flat (a face within 10 deg of level) on the green one (height within 4 mm)."""
        res = super().clean(scene)
        r, R = scene.body_pose(self.pick)
        g, _ = scene.body_pose("obj_green_cube")
        flat = float(np.max(np.abs(R[2, :]))) > math.cos(math.radians(10))
        level = abs(r[2] - (g[2] + self.GREEN + self.RED)) < 0.004
        return {**res, "success": bool(res["success"] and flat and level), "flat": bool(flat),
                "level": bool(level)}


class CanOnPlate(Task):
    name = "can_on_plate"
    prompt = "put the yellow can on the white plate"
    pick = "obj_yellow_can"
    CAN_R = 0.028
    CAN_H = 0.10
    PLATE_R = 0.09
    PLATE_H = 0.012

    def build(self, asset, world):
        yellow = _rgba_material(asset, "mat_yellow_can", (0.92, 0.75, 0.10, 1), specular=0.6,
                                shininess=0.6)
        white = _rgba_material(asset, "mat_white_plate", (0.92, 0.92, 0.90, 1))
        can = _free_body(world, self.pick)
        _geom(can, type="cylinder", size=[self.CAN_R, self.CAN_H / 2], mass="0.08",
              material=yellow)
        plate = _free_body(world, "obj_white_plate")
        _geom(plate, type="cylinder", size=[self.PLATE_R, self.PLATE_H / 2],
              pos=[0, 0, self.PLATE_H / 2], mass="0.3", material=white)

    def sample_layout(self, rng):
        can_xy, plate_xy = self._separated(rng, [self.CAN_R + 0.01, self.PLATE_R])
        return {
            self.pick: (np.r_[can_xy, self.CAN_H / 2], yaw_quat(0.0)),
            "obj_white_plate": (np.r_[plate_xy, 0.0], yaw_quat(0.0)),
        }

    def grasp(self, scene):
        pos, _ = scene.body_pose(self.pick)
        # A cylinder admits every yaw: offer a fan, the expert keeps the one closest to
        # the gripper's current yaw, so the wrist does not spin for nothing.
        return GraspSpec(center=pos, yaws=tuple(k * math.pi / 8 for k in range(16)),
                         tcp_z=pos[2] + 0.015, bottom_z=pos[2] - self.CAN_H / 2)

    def place(self, scene):
        pos, _ = scene.body_pose("obj_white_plate")
        return PlaceSpec(xy=pos[:2].copy(), surface_z=pos[2] + self.PLATE_H, clearance=0.012)

    def success(self, scene):
        c, R = scene.body_pose(self.pick)
        p, _ = scene.body_pose("obj_white_plate")
        upright = float(R[2, 2]) > 0.95
        on_plate = (np.linalg.norm(c[:2] - p[:2]) < self.PLATE_R - 0.015
                    and abs(c[2] - (p[2] + self.PLATE_H + self.CAN_H / 2)) < 0.01)
        released, still = self._released_and_still(scene, self.pick)
        return {"success": bool(upright and on_plate and released and still),
                "upright": upright, "on_plate": bool(on_plate),
                "released": released, "still": still}

    def clean(self, scene):
        """Also upright within 10 deg (the success check allows 18) and standing on the plate
        (height within 4 mm)."""
        res = super().clean(scene)
        c, R = scene.body_pose(self.pick)
        p, _ = scene.body_pose("obj_white_plate")
        up10 = float(R[2, 2]) > math.cos(math.radians(10))
        level = abs(c[2] - (p[2] + self.PLATE_H + self.CAN_H / 2)) < 0.004
        return {**res, "success": bool(res["success"] and up10 and level), "upright_10deg": up10,
                "level": bool(level)}


TASKS: dict[str, type[Task]] = {t.name: t for t in (CubeInBowl, StackCubes, CanOnPlate)}


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise KeyError(f"unknown sim task {name!r}; known: {sorted(TASKS)}")
    return TASKS[name]()
