"""The UR7e-XHand's reference appearance, for every MuJoCo render of it in the test bed.

The look uses the manufacturers' own materials, built by
``assets/ur7e_xhand/sim_appearance/prepare_appearance.py``:

* UR7e: Universal Robots' official per-material colours (JointGrey, Black, URBlue,
  LinkGrey). Each single-colour link mesh is replaced by the official parts, split by
  material, at the original geom's pose.
* XHand: the official XHAND1 v1.3 meshes (dark body parts, white back covers), each
  attached to the body of our model that carries that link, at the offset the
  preparation script verified to stay fixed over hand poses. So the meshes follow our
  kinematics and the retargeted joint angles.
* Materials capped: RGB scaled so no channel exceeds 0.90 (hue kept), specular at most
  0.30. The XHand meshes are open surfaces, so face culling is turned off for them.

The assets are in ``assets/ur7e_xhand/sim_appearance/`` (``appearance.json``, ``ur7e_parts/``,
``xhand1_v1.3/``); ``SPACES_SIM_APPEARANCE`` (the path of an ``appearance.json``) overrides it.
For the UR7e-XHand a missing file is an error: a silent fallback would render the robot
the policy is trained and evaluated on in a different look.

The cap covers every material the robot's geoms use, so the robot looks the same in every
scene while the scene's own materials stay untouched.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_APPEARANCE = REPO_ROOT / "assets" / "ur7e_xhand" / "sim_appearance" / "appearance.json"

# The UR7e's single-colour visual geoms and the official part they become.
UR_VISUAL = {"base_link_inertia_visual_0": "base", "shoulder_link_visual_0": "shoulder",
             "upper_arm_link_visual_0": "upperarm", "forearm_link_visual_0": "forearm",
             "wrist_1_link_visual_0": "wrist1", "wrist_2_link_visual_0": "wrist2",
             "wrist_3_link_visual_0": "wrist3"}
ROBOT_RGB_MAX, ROBOT_SPECULAR_MAX = 0.90, 0.30      # keeps white panels from clipping
ROBOT_ROOT = "base_link"
TARGETS = ("ur7e_xhand",)


def appearance_path() -> Path:
    v = os.environ.get("SPACES_SIM_APPEARANCE", "").strip()
    return Path(v).expanduser() if v else DEFAULT_APPEARANCE


def load_reference_appearance(path: Path | None = None) -> tuple[dict, Path]:
    """(appearance.json, the directory its mesh paths are relative to)."""
    p = Path(path) if path else appearance_path()
    if not p.is_file():
        raise SystemExit(
            f"FATAL: the UR7e-XHand reference appearance is missing: {p}\n"
            f"  It ships in assets/ur7e_xhand/sim_appearance (appearance.json, ur7e_parts/, "
            f"xhand1_v1.3/); point SPACES_SIM_APPEARANCE at its appearance.json.")
    return json.loads(p.read_text()), p.parent


def _hexrgb(rgb) -> str:
    return "#" + "".join(f"{round(float(c) * 255):02X}" for c in rgb[:3])


def apply_reference_appearance(spec, app: dict, base: Path) -> bool:
    """The reference appearance on an MjSpec holding the UR7e-XHand. Returns whether the
    hand has open meshes (then face culling must be off when rendering)."""
    import mujoco

    ur, xh = app["ur7e"], app["xhand"]
    shell = getattr(getattr(mujoco, "mjtMeshInertia", None), "mjMESH_INERTIA_SHELL", None)
    for name, mt in ur["materials"].items():
        spec.add_material(name=f"ur7e_{name}", rgba=mt["rgba"], specular=mt["specular"], shininess=0.3)
    for gname, part in UR_VISUAL.items():
        g = spec.geom(gname)
        if g is None:
            raise SystemExit(f"FATAL: UR7e visual geom {gname!r} not found; is this the "
                             f"assets/ur7e_xhand MJCF without another appearance applied?")
        body, pos, quat, group = g.parent, list(g.pos), list(g.quat), int(g.group)
        for p in ur["parts"][part]:
            mesh = spec.add_mesh(name=f"ur7e_{part}_{p['material']}", file=str(base / p["file"]))
            if shell is not None:
                mesh.inertia = shell          # parts are open surfaces
            body.add_geom(name=f"ur7e_{part}_{p['material']}_visual", type=mujoco.mjtGeom.mjGEOM_MESH,
                          meshname=mesh.name, pos=pos, quat=quat, group=group, contype=0, conaffinity=0,
                          material=f"ur7e_{p['material']}")
        spec.delete(g)
    for g in list(spec.geoms):                          # our single-colour hand meshes
        mn = g.meshname or ""
        if g.group == 2 and mn.startswith("xhand_") and mn.endswith("_visual_0"):
            spec.delete(g)
    made = {}
    for link, info in xh["links"].items():              # official XHAND1 v1.3 meshes
        key = _hexrgb(info["rgba"])[1:]
        if key not in made:
            made[key] = f"xhand_v13_{key}"
            spec.add_material(name=made[key], rgba=info["rgba"], specular=0.25, shininess=0.4)
        mesh = spec.add_mesh(name=f"xhand_v13_{link}", file=str(base / info["file"]))
        if shell is not None:
            mesh.inertia = shell                          # official meshes are open surfaces
        body = spec.body(info["body"])
        if body is None:
            raise SystemExit(f"FATAL: body {info['body']!r} not found for {link}")
        body.add_geom(name=f"xhand_v13_{link}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name,
                      pos=info["pos"], quat=info["quat"], group=2, contype=0, conaffinity=0, material=made[key])
    _cap_materials(spec)
    return xh.get("open_meshes", 0) > 0


def _cap_materials(spec) -> None:
    """The reference render's cap, on every material the robot's geoms use (the reference
    model holds only the robot, so it caps all of them; in a scene the other materials are
    left alone)."""
    import mujoco
    import numpy as np

    root = spec.body(ROBOT_ROOT)
    if root is None:
        raise SystemExit(f"FATAL: robot root body {ROBOT_ROOT!r} not found")
    used = {g.material for g in root.find_all(mujoco.mjtObj.mjOBJ_GEOM) if g.material}
    for mat in spec.materials:
        if mat.name not in used:
            continue
        rgba = np.asarray(mat.rgba, float)
        scale = min(1.0, ROBOT_RGB_MAX / max(float(rgba[:3].max()), 1e-6))   # keeps the hue
        mat.rgba = [*(rgba[:3] * scale), rgba[3]]
        mat.specular = min(float(mat.specular), ROBOT_SPECULAR_MAX)


def reference_appearance_hook(target: str):
    """``spec -> double_sided`` applying the reference appearance, or None for a target
    that has none (it then keeps spaces.rendering.render_sim's appearance)."""
    if not has_reference_appearance(target):
        return None
    app, base = load_reference_appearance()

    def hook(spec) -> bool:
        return apply_reference_appearance(spec, app, base)

    return hook


def _keep_materials(spec) -> bool:
    """The MJCF's own materials, untouched (closed meshes: face culling stays on)."""
    return False


def render_hook(target: str):
    """The target render's appearance, by the rule SimScene uses for the same robot, so a
    composite shows the robot the policy is later evaluated with: the reference look
    (ur7e_xhand); else, when the robot's sim spec keeps the MJCF's own materials
    (``RobotSpec.appearance`` False: xarm7_dex3-1, Menagerie's white xArm), a hook that
    changes nothing; else None, i.e. spaces.rendering.render_sim's palette (franka_robotiq,
    and every target outside the simulation test bed)."""
    hook = reference_appearance_hook(target)
    if hook is not None:
        return hook
    from .robots import ROBOTS

    spec = ROBOTS.get(target)
    if spec is not None and not spec.appearance:
        return _keep_materials
    return None


def has_reference_appearance(target: str) -> bool:
    return target in TARGETS
