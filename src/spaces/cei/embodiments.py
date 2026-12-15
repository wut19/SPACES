"""
Adapter wiring the Cross-Embodiment Interface to **this repo's** assets and data.

* Embodiment registry → MJCF/URDF files under ``assets/<robot>/`` plus
  optional per-link contact/penetration-point JSONs under ``configs/cei/``.
* ``load_cei_episode_actions`` reads a source action sequence (``qpos`` /
  ``gripper_position`` / ``joint_positions``) from a CEI-DROID episode JSON
  (``spaces.dataset.droid2cei`` output).
* ``build_cei`` / ``align`` build a :class:`SliceCEI` / :class:`SequentialCEI`
  from two registered embodiments and align a source pose sequence to the target.

NOTE — to actually *run* alignment you need (none auto-installed here):
``pytorch_kinematics`` + ``torchsdf`` (+ ``pytorch3d`` if sampling surface
points) + a CUDA GPU, and **per-link contact-point JSONs** for each embodiment
(`{link_name: [[x,y,z], ...]}`) placed at
``configs/cei/<embodiment>/contact_points.json`` (these define the functional
representation and must be authored per embodiment — they are not shipped).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .cross_embodiment_interface import SequentialCEI, SliceCEI
from .similarities import chamfer_distance, directional_chamfer_distance

_REPO_ROOT = Path(__file__).resolve().parents[3]
# Everything belonging to one embodiment lives under assets/<robot>/, split by what
# consumes it:
#
#   assets/<robot>/mjcf/     robot description + meshes  (MuJoCo / this package)
#   assets/<robot>/data/     semantics config + bind pose (RoboGS inputs)
#   assets/<robot>/robogs/   trained Gaussians            (RoboGS render inputs)
#
# The RoboGS halves used to sit in thirdparty/robogs/{data,results}/<robot>/, i.e. an
# embodiment was split across the vendored third-party checkout and this repo. Keeping it
# in one place per robot means adding or removing an embodiment is one directory.
ASSET_ROOT = _REPO_ROOT / "assets"
MJCF_ROOT = ASSET_ROOT
CONTACT_ROOT = _REPO_ROOT / "configs" / "cei"


def asset_dir(name: str) -> Path:
    """The one directory holding everything for this embodiment."""
    return ASSET_ROOT / name


def _model(name: str, filename: str) -> Path:
    """Robot description for ``name``, preferring ``mjcf/`` over the old flat layout.

    The fallback is deliberate rather than tidy-up debt: a checkout that has not been
    migrated yet -- the cluster mount is updated by a separate job, so it lags the repo --
    would otherwise fail to find any model at all, and the failure would surface as an
    unrelated MuJoCo error deep inside a render. Resolving both shapes means the two can be
    migrated independently.
    """
    d = ASSET_ROOT / name
    nested = d / "mjcf" / filename
    return nested if nested.exists() else d / filename


def _urdf(name: str, *parts: str) -> Path:
    d = ASSET_ROOT / name
    nested = d.joinpath("mjcf", *parts)
    return nested if nested.exists() else d.joinpath(*parts)

# Registered embodiments -> robot description (MJCF .xml or URDF .urdf) under
# this repo. The format is auto-detected from the file extension.
# ``ee_link`` names the body/link whose SE(3) world pose is used by the CEI
# end-effector-pose regularizer (``ee_wts`` in SliceCEI / --ee_weight in
# align_dataset). It should be at the "end of arm" flange or hand base —
# somewhere naturally comparable across the two robots.
EMBODIMENTS: dict[str, dict] = {
    # MJCF (mujoco) embodiments.
    "robotiq_2f85": {"model": _model("franka_robotiq", "2f85.xml"), "ee_link": "base"},
    "franka_robotiq": {"model": _model("franka_robotiq", "panda_2f85.xml"), "ee_link": "attachment"},
    "franka_leap": {"model": _model("franka_leap", "panda_leap.xml"), "ee_link": "attachment"},
    "franka_allegro": {"model": _model("franka_allegro", "panda_allegro.xml"), "ee_link": "attachment"},
    "linkerhand_l10_right": {"model": _model("linkerhand_l10_right", "linkerhand_l10_right.xml")},
    "ur_xhand": {"model": _model("ur_xhand", "ur_xhand.xml"), "ee_link": "xhand_right_hand_link"},
    "ur5e_xhand": {"model": _model("ur5e_xhand", "ur5e_xhand.xml"), "ee_link": "xhand_right_hand_link"},
    "fr3v2_leaphand": {
        "model": _model("fr3v2_leaphand", "fr3v2_leaphand.xml"),
        "ee_link": "leaphand_palm_lower",
    },
    "fr3v2_ruihand": {
        "model": _model("fr3v2_ruihand", "fr3v2_ruihand.xml"),
        "ee_link": "ruihand_basez_link",
    },
    "fr3v2_xhand": {
        "model": _model("fr3v2_xhand", "fr3v2_xhand.xml"),
        "ee_link": "xhand_right_hand_link",
    },
    "ur7e_leaphand": {
        "model": _model("ur7e_leaphand", "ur7e_leaphand.xml"),
        "ee_link": "leaphand_palm_lower",
    },
    "ur7e_ruihand": {
        "model": _model("ur7e_ruihand", "ur7e_ruihand.xml"),
        "ee_link": "ruihand_basez_link",
    },
    "ur7e_xhand": {
        "model": _model("ur7e_xhand", "ur7e_xhand.xml"),
        "ee_link": "xhand_right_hand_link",
    },
    # ee_link is the body the finger chains actually hang off, read from each model rather
    # than guessed from the naming convention: all five inspirehand fingers parent to
    # inspirehand_hand_base_link, and all five wujihand fingers to wujihand_r_wrist (whose
    # own parent is the arm flange via wujihand_r_mount).
    #
    # These four still need contact points authored at
    # configs/cei/<name>/contact_points.json before they can be ALIGNED or filtered --
    # registration only makes them selectable. See configs/cei/README.md and
    # `python -m spaces.cei.functional_calibration --embodiment <name>`.
    "fr3v2_inspirehand": {
        "model": _model("fr3v2_inspirehand", "fr3v2_inspirehand.xml"),
        "ee_link": "inspirehand_hand_base_link",
    },
    "fr3v2_wujihand": {
        "model": _model("fr3v2_wujihand", "fr3v2_wujihand.xml"),
        "ee_link": "wujihand_r_wrist",
    },
    "ur7e_inspirehand": {
        "model": _model("ur7e_inspirehand", "ur7e_inspirehand.xml"),
        "ee_link": "inspirehand_hand_base_link",
    },
    "ur7e_wujihand": {
        "model": _model("ur7e_wujihand", "ur7e_wujihand.xml"),
        "ee_link": "wujihand_r_wrist",
    },
    # UFACTORY xArm7 + Unitree Dex3-1 right hand (3 fingers, 7 DoF), built from MuJoCo
    # Menagerie by scripts/build_xarm7_dex3_1.py; configs by build_xarm7_dex3_1_configs.py.
    "xarm7_dex3-1": {
        "model": _model("xarm7_dex3-1", "xarm7_dex3-1.xml"),
        "ee_link": "dex3_right_hand_palm_link",
    },
    # Unitree H1-2 upper body (fixed at the table, waist and left arm locked) + right Inspire hand,
    # built from unitree_ros by scripts/build_h1_2_inspire.py. The fingers hang off the wrist-yaw link.
    "h1_2_inspire": {
        "model": _model("h1_2_inspire", "h1_2_inspire.xml"),
        "ee_link": "right_wrist_yaw_link",
    },
    # Stanford TidyBot (holonomic base parked on the floor + Kinova Gen3) with a LEAP Hand in place of
    # its Robotiq, for the simulation's table-less scene; built from MuJoCo Menagerie by
    # scripts/build_tidybot_leaphand.py. The LEAP palm subtree is ur7e_leaphand's.
    "tidybot_leaphand": {
        "model": _model("tidybot_leaphand", "tidybot_leaphand.xml"),
        "ee_link": "leaphand_palm_lower",
    },
    # The same with the base movable (planar x, y, yaw joints; joint_config.json declares base_joints, which
    # align_dataset optimises with the arm under --base_weight / --posture_weight).
    "tidybot_leaphand_mobile": {
        "model": _model("tidybot_leaphand_mobile", "tidybot_leaphand_mobile.xml"),
        "ee_link": "leaphand_palm_lower",
    },
    # URDF embodiments.
    "robotiq_2f85_urdf": {"model": _urdf("robotiq_2f_85", "urdf", "robotiq2F85_local.urdf")},
    "franka_robotiq_urdf": {"model": _urdf("franka_robotiq", "urdf", "franka_robotiq.urdf")},
}

SIMILARITIES = {
    "chamfer": chamfer_distance,
    "directional_chamfer": directional_chamfer_distance,
}


# Optional per-embodiment DISPLAY rotation (applied in the robot's root frame)
# used ONLY by the web viewers (functional_visualizer / functional_calibration)
# to show a robot in a natural orientation. It is purely cosmetic:
#   * it does NOT affect alignment / rendering (those use the raw model), and
#   * it does NOT change saved calibration points — the viewers convert picked
#     world points to link-local with the *same* rotated per-link transforms, so
#     a global rotation cancels out (link-local is invariant to it).
# franka_allegro's Allegro hand is mounted 180 deg about Z from the natural view.
_RZ180 = np.array([[-1.0, 0.0, 0.0, 0.0],
                   [0.0, -1.0, 0.0, 0.0],
                   [0.0, 0.0, 1.0, 0.0],
                   [0.0, 0.0, 0.0, 1.0]], dtype=float)
VIEW_ROTATIONS: dict[str, np.ndarray] = {
    "franka_allegro": _RZ180,
}


def view_rotation(name: str) -> np.ndarray:
    """Root-frame 4x4 display rotation for a web viewer (identity if none)."""
    return VIEW_ROTATIONS.get(name, np.eye(4, dtype=float))


def _model_path(name: str) -> Path:
    """Resolve a registered embodiment's description file (URDF or MJCF)."""
    if name not in EMBODIMENTS:
        raise KeyError(f"Unknown embodiment {name!r}. Known: {sorted(EMBODIMENTS)}")
    entry = EMBODIMENTS[name]
    # Back-compat: accept the old "mjcf" key as well as the new "model" key.
    model = Path(entry.get("model") or entry["mjcf"])
    if not model.is_file():
        raise FileNotFoundError(f"Model file for {name!r} not found: {model}")
    return model


def embodiment_dir(name: str) -> Path:
    """Per-embodiment config directory: ``configs/cei/<name>/``.

    The new (preferred) layout stores an embodiment's hand-authored JSONs as
    ``configs/cei/<name>/{contact_points,penetration_points}.json``. The legacy
    flat names ``configs/cei/<name>_{contact,penetration}_points.json`` are
    still read as a fallback so older configs keep working.
    """
    return CONTACT_ROOT / name


def contact_points_path(name: str) -> Path | None:
    """Resolve an embodiment's contact-points JSON (new layout, else legacy)."""
    new = embodiment_dir(name) / "contact_points.json"
    if new.is_file():
        return new
    legacy = CONTACT_ROOT / f"{name}_contact_points.json"
    return legacy if legacy.is_file() else None


def penetration_points_path(name: str) -> Path | None:
    """Resolve an embodiment's penetration-points JSON (new layout, else legacy)."""
    new = embodiment_dir(name) / "penetration_points.json"
    if new.is_file():
        return new
    legacy = CONTACT_ROOT / f"{name}_penetration_points.json"
    return legacy if legacy.is_file() else None


def ee_frame_path(name: str) -> Path | None:
    """An embodiment's optional grasp-frame override, ``configs/cei/<name>/ee_frame.json``, or
    ``None``: ``{"link": <ee_link>, "pos": [x, y, z], "quat": [w, x, y, z]}``, the canonical
    end-effector frame (TCP origin, +z approach, +x the closing axis) in the ee_link frame. It
    replaces the frame MujocoRobotModel.ee_canonical_frame derives from the contact points at
    the neutral pose, for a hand whose natural grasp is not along its own axis (h1_2_inspire:
    the H1-2's wrist cannot point the hand down, it grasps palm-down)."""
    p = embodiment_dir(name) / "ee_frame.json"
    return p if p.is_file() else None


def contact_groups_path(name: str, variant: str | None = None) -> Path | None:
    """Resolve an embodiment's optional contact-GROUPS JSON, or ``None``.

    ``configs/cei/<name>/contact_groups.json`` partitions the embodiment's
    contact links into named functional regions::

        {"groups": {"thumb":   ["leaphand_thumb_fingertip"],
                    "fingers": ["leaphand_fingertip", "leaphand_fingertip_2",
                                "leaphand_fingertip_3"]}}

    When BOTH embodiments of a pair declare the same number of groups, the
    alignment matches them as a bijection instead of pooling every contact point
    into one cloud (see ``grouped_directional_chamfer_distance``). Absent for an
    embodiment, matching stays pooled -- so this is opt-in per embodiment and
    changes nothing for the ones that do not declare it.

    ``variant`` (align_dataset ``--contact_groups_variant``): use
    ``contact_groups.<variant>.json`` where it exists, else the plain file. The
    simulation test bed passes ``sim``: ``ur7e_xhand/contact_groups.sim.json``
    groups the XHand for the simulation only, so production keeps pooled matching
    for it.
    """
    if variant:
        p = embodiment_dir(name) / f"contact_groups.{variant}.json"
        if p.is_file():
            return p
    p = embodiment_dir(name) / "contact_groups.json"
    return p if p.is_file() else None


def load_contact_groups(name: str, variant: str | None = None) -> dict | None:
    """Load ``{group: [link, ...]}`` for an embodiment, or ``None`` if undeclared."""
    p = contact_groups_path(name, variant)
    if p is None:
        return None
    blob = json.loads(p.read_text())
    groups = blob.get("groups", blob)
    if not isinstance(groups, dict) or not groups:
        raise ValueError(f"{p}: expected a non-empty {{'groups': {{name: [link, ...]}}}} map")
    return {g: list(links) for g, links in groups.items()}


def pair_correspondence_path(source: str, target: str) -> Path | None:
    """Resolve the optional FIXED region correspondence of one (source, target) pair.

    ``configs/cei/pairs/<source>__<target>.json``. Where ``contact_groups.json`` names one
    embodiment's regions and leaves the optimiser to choose which source region each
    target region takes, a pair file states the pairing: entry k matches its ``source``
    links with its ``target`` links, nothing is searched, and it replaces both
    embodiments' ``contact_groups.json`` for this pair only::

        {"correspondence": [
            {"name": "thumb", "source": ["<source thumb link>"],
                              "target": ["<target thumb link>"]},
            {"name": "index_middle", "source": ["<source index link>"],
                                     "target": ["<target index link>", "<target middle link>"]}]}

    For a correspondence between two hands (thumb to thumb), the cheapest pairing the
    search would pick is not necessarily the intended one.
    """
    p = CONTACT_ROOT / "pairs" / f"{source}__{target}.json"
    return p if p.is_file() else None


def load_pair_correspondence(source: str, target: str) -> list | None:
    """``[(name, source_links, target_links), ...]`` in file order, or ``None``."""
    p = pair_correspondence_path(source, target)
    if p is None:
        return None
    rows = json.loads(p.read_text()).get("correspondence")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{p}: expected a non-empty 'correspondence' list")
    out, seen = [], set()
    for r in rows:
        name, src, tar = r.get("name"), r.get("source"), r.get("target")
        if not name or name in seen or not src or not tar:
            raise ValueError(f"{p}: each entry needs a unique 'name' and non-empty 'source' "
                             f"and 'target' link lists, got {r}")
        seen.add(name)
        out.append((str(name), [str(x) for x in src], [str(x) for x in tar]))
    return out



def embodiment_params(name: str, *, n_surface_points: int = 0, is_visual: bool = False) -> dict:
    """Build the ``MujocoRobotModel`` kwargs for a registered embodiment.

    Supports both URDF (``.urdf``) and MJCF (``.xml``) descriptions; the format
    is auto-detected from the file extension. ``is_visual`` defaults to
    ``False``: this repo's MJCFs do not follow the DiffuCE ``'vis'`` mesh-name
    convention, so all (collision) meshes are loaded. Resolves
    contact/penetration JSONs if present at
    ``configs/cei/<name>/{contact,penetration}_points.json``
    (or the legacy ``configs/cei/<name>_{contact,penetration}_points.json``).
    """
    model = _model_path(name)
    contact = contact_points_path(name)
    penetration = penetration_points_path(name)
    return {
        "model_path": str(model),
        "model_format": "urdf" if model.suffix.lower() == ".urdf" else "mjcf",
        "contact_points_path": str(contact) if contact else None,
        "penetration_points_path": str(penetration) if penetration else None,
        "n_surface_points": n_surface_points,
        "is_visual": is_visual,
        "ee_link": EMBODIMENTS[name].get("ee_link"),
        "ee_frame_path": str(ee_frame_path(name)) if ee_frame_path(name) else None,
    }


def build_cei(source: str, target: str, *, sequential: bool = True,
              similarity="directional_chamfer", device: str = "cuda",
              sim_wts: float = 1.0, pen_wts: float = 10.0, joint_wts: float = 1.0,
              n_surface_points: int = 0, is_visual: bool = False):
    """Construct a (Sequential|Slice)CEI for source→target embodiment alignment."""
    sim_fn = SIMILARITIES[similarity] if isinstance(similarity, str) else similarity
    org_params = embodiment_params(source, n_surface_points=n_surface_points, is_visual=is_visual)
    tar_params = embodiment_params(target, n_surface_points=n_surface_points, is_visual=is_visual)
    cls = SequentialCEI if sequential else SliceCEI
    return cls(org_params, tar_params, sim_fn, sim_wts=sim_wts, pen_wts=pen_wts,
               joint_wts=joint_wts, device=device)


def load_cei_episode_actions(episode_json: str, field: str = "qpos") -> np.ndarray:
    """Read the source action sequence from a CEI-DROID episode JSON.

    Returns an ``(T, D)`` float32 array of per-frame ``field`` values
    (``qpos`` = [7 arm joints, gripper], ``gripper_position``, or
    ``joint_positions``).
    """
    data = json.loads(Path(episode_json).read_text())
    frames = data.get("frames", [])
    rows = []
    for fr in frames:
        v = fr[field]
        rows.append([float(v)] if np.isscalar(v) else [float(x) for x in v])
    return np.asarray(rows, dtype=np.float32)


def align(source: str, target: str, source_poses, init_target_pose=None, *,
          sequential: bool = True, device: str = "cuda", verbose: bool = False, **cei_kwargs):
    """Convenience: build a CEI and align ``source_poses`` to the target embodiment.

    ``source_poses`` : (L, N) or (B, L, N) source robot_ctrl sequence (sequential),
    or (N,) / (B, N) for a single slice. ``init_target_pose`` defaults to the
    target's mid-range joint pose. Returns the aligned target ``robot_ctrl``.
    """
    import torch

    cei = build_cei(source, target, sequential=sequential, device=device, **cei_kwargs)
    src = torch.as_tensor(source_poses, dtype=torch.float32, device=device)
    if init_target_pose is None:
        init_target_pose = 0.5 * (cei.tar_robot.joints_lower + cei.tar_robot.joints_upper)
    else:
        init_target_pose = torch.as_tensor(init_target_pose, dtype=torch.float32, device=device)
    return cei.functional_alignment(src, init_target_pose, verbose=verbose)
