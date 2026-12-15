#!/usr/bin/env python3
"""Render the target robot with MuJoCo instead of RoboGS, for the same episode.

WHY
    The SPACES deliverables are Gaussian-splat renders of a real, captured robot
    (RoboGS) composited into the real scene. A natural question is how much that
    photorealism is worth: would a plain SIMULATION render of the same robot, over the
    same background, driven by the same retargeted motion and seen through the same fitted
    camera, train a policy as well? This module renders that variant.

WHAT IS AND IS NOT SHARED
    Everything upstream is reused byte-for-byte -- SAM 3 masks, the ProPainter background,
    the fitted extrinsics and the retargeted qpos. Only step 6 changes. And it writes the
    SAME staging contract RoboGS writes::

        <out_dir>/<view>/sim_robot_step%03d.png        robot on black
        <out_dir>/<view>/sim_robot_step%03d_alpha.png  its mask

    so ``_composite_over_inpainted`` -- including the photometric relighting that matches
    the inserted robot to the real one it replaces -- runs unchanged. That is deliberate:
    if the comparison is to be about the RENDERER, the compositing must not also differ.

THE TWO THINGS THAT ARE EASY TO GET WRONG
    1. Camera convention. The fitter stores ``T_cam_in_urdf_root`` in OpenCV axes
       (x right, y down, z forward), while a MuJoCo camera looks down its own -z with +y
       up. So the rotation needs ``R_mj = R_cv @ diag(1, -1, -1)``; forgetting it yields a
       view that is upside down and backwards, which can look plausible on a symmetric
       robot and is then very hard to notice.
    2. Non-square pixels. DROID's re-encode to 640x480 leaves fx != fy (measured
       fx=337.2, fy=433.0 on this rig), but a MuJoCo camera has a single ``fovy`` and
       square pixels, so no fovy can satisfy both. Rendering at the fy-consistent width
       ``W * fy / fx`` and then scaling horizontally back to W is exact, because the
       pinhole map is linear in pixel coordinates: the horizontal squeeze takes
       fx_render = fy to fy * (W / W_render) = fx, and the principal point
       W_render/2 to W/2. Ignoring this instead stretches the robot ~28% horizontally.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# MuJoCo needs a headless GL backend on a render node. egl is the one that works on the
# training/render images here; set it before mujoco is imported anywhere.
os.environ.setdefault("MUJOCO_GL", "egl")

CAMERA_NAME = "cei_sim_cam"


# ── appearance ───────────────────────────────────────────────────────────────
# WHY THIS EXISTS, AND WHAT IT IS NOT
#
# The MJCF ships exactly two materials for ur7e_xhand -- ur7e_material (0.70 grey, 7
# geoms) and xhand_material (0.79 0.82 0.93, 19 geoms) -- under a single tracking light.
# Rendered that way the robot is a uniform pale blob: no joint/shell distinction, no
# highlights, nothing for a policy's vision encoder to latch onto that a real arm would
# show. The one texture shipped with the meshes (ur7e/visual/material_0.png) is an 8x32
# trimesh palette, 95% black, so using it would paint the arm black rather than help.
#
# These values are therefore AUTHORED, not measured: a two-tone scheme in the spirit of
# the real hardware (light shells, dark joint housings and fingertips) applied by link
# name. That is a deliberate choice about what "a simulation render" should mean here --
# a fair sim render rather than a strawman -- and it is the one part of this pipeline not
# derived from the data. Override with SPACES_SIM_PALETTE=off to render the MJCF's own
# materials unchanged.
# Calibrated, not guessed: the target is the REAL robot's own photometry, measured inside
# the SAM 3 masks of this rig -- luma mean 126.9, std 79.9, p5 13. The first attempt at
# this palette rendered at mean 186/std 63, so the compositor's relight had to apply
# offset -111, which its own warning flagged as clipping everything below 93/255 to black.
# These values render at mean 139.7/std 75.6/p5 9.0, leaving relight a gentle gain 1.06 and
# offset -21. Low ambient with a strong headlight is what buys the contrast: ambient fill
# flattens shading, and flat shading was the whole problem.
_LIGHT_SHELL = "0.82 0.83 0.84 1"
_DARK_JOINT  = "0.04 0.05 0.05 1"
# The hand's colours are MEASURED, not authored: no public XHand description ships
# materials or textures, but the RoboGS Gaussians are a capture of this very robot, so the
# real hand's pixels were sampled through MuJoCo's own per-geom segmentation masks (eroded,
# and restricted to where RoboGS actually drew). Aggregated over the episode the real hand
# is luma 80, saturation 15, 48% near-black, with a light cream cluster at 26% and an olive
# mid-tone at 25% -- i.e. a dark hand with light housings, not the pale hand rendered
# before. k-means centres below, in MJCF order. Which LINK gets which of the three is
# authored (per-link medians were too noisy to trust at IoU 0.79 against RoboGS), but the
# colours themselves come from the capture.
_HAND_SHELL  = "0.737 0.698 0.639 1"   # cream housings, 26% of the real hand
_HAND_MID    = "0.412 0.392 0.318 1"   # olive mid-tone, 25%
_HAND_DARK   = "0.02 0.02 0.025 1"     # near-black, 48%
_FINGER_TIP  = _HAND_DARK
_ACCENT      = "0.20 0.22 0.24 1"
_HEADLIGHT   = {"ambient": "0.10 0.10 0.10", "diffuse": "0.85 0.85 0.85",
                "specular": "0.40 0.40 0.40"}
# Higher shininess than the arm: the real hand's bright pixels are highlights on black
# plastic, so without a strong specular the hand renders as a flat silhouette.
_MAT_FINISH  = {"specular": "0.7", "shininess": "0.8", "reflectance": "0.08"}

# Matched by substring against the geom's link name, FIRST match wins, so the specific
# patterns (tips, wrists) must precede the general ones (hand, link).
_PALETTE: tuple[tuple[str, str], ...] = (
    ("_tip",              _FINGER_TIP),
    ("wrist_1_link",      _DARK_JOINT),
    ("wrist_2_link",      _DARK_JOINT),
    ("wrist_3_link",      _ACCENT),
    ("shoulder_link",     _DARK_JOINT),
    ("base_link",         _ACCENT),
    ("upper_arm_link",    _LIGHT_SHELL),
    ("forearm_link",      _LIGHT_SHELL),
    ("ee_link",           _ACCENT),
    # Measured per link against the RoboGS capture: the palm (hand_link, 65k sampled px)
    # and every finger segment come out near-black, and ONLY the thumb housings
    # (thumb_rota_link1/2, 20.7k and 9.4k px) come out light -- 185,199,207 and
    # 165,172,176. So the real hand is black plastic with light thumb housings, and the
    # light 26% of its pixels is largely specular highlight on that black, which is why
    # the hand materials carry a higher shininess below.
    ("thumb_rota",        _HAND_SHELL),
    ("thumb_bend",        _HAND_DARK),
    ("_bend_link",        _HAND_MID),
    ("hand_link",         _HAND_MID),
    ("_rota_link",        _HAND_DARK),
    ("_link1",            _HAND_DARK),
    ("_link2",            _HAND_DARK),
)



# The vendor colours ARE in the assets, just never referenced by the MJCF. trimesh baked
# them into a tiny palette image (ur7e/visual/material_0.png, 32x8) addressed by the OBJs'
# own UVs, which is why the file looks 95% black -- nearly all of it is unused padding.
# Sampling the UVs shows the four colours it actually holds, and they are the real UR
# scheme: black, dark grey (50), mid grey (144) and RGB(186,215,231), the UR light blue.
# Per link, the mix comes out as base 100% black, shoulder 50/40/10 dark-grey/grey/blue,
# wrist1 56% blue. Declaring the texture therefore recovers the manufacturer's appearance
# instead of an authored guess -- strictly better than the flat palette, which is kept
# only for meshes that carry no UVs (the STL hand, wrist3).
_TEXTURES: dict[str, str] = {
    "ur7e": "ur7e/visual/material_0.png",
}
_TEXTURED_PREFIX: dict[str, tuple[str, ...]] = {
    # link-name prefixes whose visual mesh is a UV-mapped OBJ from that texture set
    "ur7e": ("base_link", "shoulder_link", "upper_arm_link", "forearm_link",
             "wrist_1_link", "wrist_2_link"),
}


def build_filled_palette(src: Path, dst: Path) -> dict:
    """Rewrite the vendor palette so every cell is solid, and report its colours.

    The shipped palette (32x8) carries each colour on only 2 of the ~6 columns that make up
    a cell, the rest left black -- which is why the image reads as "95% black" and why
    sampling it directly lands in the gaps and paints the arm black. The OBJs address it
    with DISCRETE u values (0.0801, 0.2737, 0.4672, 0.6608 and, on base.obj, 0.1646 /
    0.5646), i.e. it is a lookup table, not a surface texture.

    So each cell is filled edge to edge with the colour found inside it and every row is
    made identical. Then any u within a cell -- and any v at all -- returns that cell's
    colour, which also makes MuJoCo's texture filtering harmless. Nothing is invented:
    the colours are the vendor's own (dark grey 50, UR light blue 186/215/231, grey 144,
    and black).
    """
    import cv2
    import numpy as np

    tex = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if tex is None:
        raise FileNotFoundError(src)
    if tex.ndim == 3 and tex.shape[2] == 4:
        tex = tex[..., :3]
    h, w = tex.shape[:2]
    # cell width from the spacing of the discrete u values: ~0.1935 of the width
    cell = max(1, int(round(w * 0.1935)))
    n_cells = int(np.ceil(w / cell))
    out = np.zeros((h, w, 3), np.uint8)
    raw: dict[int, np.ndarray] = {}
    for c in range(n_cells):
        x0, x1 = c * cell, min(w, (c + 1) * cell)
        block = tex[:, x0:x1].reshape(-1, 3)
        lit = block[block.max(axis=1) > 0]
        raw[c] = (np.median(lit, axis=0) if len(lit) else np.zeros(3)).astype(np.uint8)

    # The palette's blue: the cell whose channels are furthest apart, i.e. the only one
    # that is not a neutral grey. Taken from the asset so the fill below is the vendor's
    # own blue rather than a number chosen here.
    blue = None
    spread = -1
    for c, col in raw.items():
        if col.max() == 0:
            continue
        d = int(col.max()) - int(col.min())
        if d > spread:
            spread, blue = d, col

    # One of the four cells the OBJs address carries NO colour in the vendor file, and the
    # upper arm maps 53% of its vertices to it -- so read literally, half the arm renders
    # black (measured luma 74, 38% near-black). That is a lost material in the trimesh
    # export, not the manufacturer's intent: a UR e-Series arm's large shell areas are the
    # light blue, which is also what the neighbouring cells show on the wrist (56% blue).
    # So an empty cell inherits the palette's blue. SPACES_SIM_DARK_CELL=keep renders it
    # black as shipped, =linkgray uses Menagerie's published UR linkgray (0.82).
    fill = os.environ.get("SPACES_SIM_DARK_CELL", "blue").strip().lower()
    colours = {}
    for c in range(n_cells):
        x0, x1 = c * cell, min(w, (c + 1) * cell)
        colour = raw[c]
        if colour.max() == 0:
            if fill == "blue" and blue is not None:
                colour = blue
            elif fill == "linkgray":
                colour = np.asarray([209, 209, 209], np.uint8)
        out[:, x0:x1] = colour
        colours[c] = tuple(int(v) for v in colour)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Atomic: several render processes may derive the same palette at once, and a reader
    # must never load a half-written file.
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}{dst.suffix}")
    cv2.imwrite(str(tmp), out)
    os.replace(tmp, dst)
    return colours


def _measured_colours(mjcf_dir: Path) -> dict:
    """{link name: rgba} from the MANUFACTURER's published model, if the asset is present.

    Written by scripts/extract_glb_link_colours.py from the vendor's glTF parts. It is
    deliberately NOT read from the RoboGS capture: the simulation render exists to be an
    alternative to the RoboGS render, so taking its appearance from RoboGS would smuggle
    the thing under test into the thing testing it -- and a splat's degree-0 SH median has
    the capture's lighting baked in, which reported the XHand's black palm as mid-grey.
    """
    for cfg in sorted((mjcf_dir.parent / "data" / "config").glob("*_web_colours.json")):
        try:
            blob = json.loads(cfg.read_text())
        except Exception:                                            # noqa: BLE001
            continue
        links = blob.get("links") or {}
        return {k: v["rgba"] if isinstance(v, dict) else v for k, v in links.items()}
    return {}


def _apply_measured(root: ET.Element, mjcf_dir: Path) -> int:
    """Give each visual geom the colour measured for its link. Returns how many."""
    colours = _measured_colours(mjcf_dir)
    if not colours:
        return 0
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    made: dict[str, str] = {}
    for i, (link, rgba) in enumerate(sorted(colours.items())):
        name = f"cei_meas_{i}"
        made[link] = name
        ET.SubElement(asset, "material", {"name": name, "rgba": rgba, **_MAT_FINISH})
    touched = 0
    for geom in root.iter("geom"):
        if geom.get("class") != "visual":
            continue
        gname = geom.get("name") or ""
        link = gname.replace("_visual_0", "")
        # exact link first; else the longest measured name that prefixes it, so a tip
        # inherits its own finger segment rather than an unrelated link
        pick = link if link in made else max(
            (k for k in made if link.startswith(k)), key=len, default=None)
        if pick:
            geom.set("material", made[pick])
            touched += 1
    return touched


def _apply_published_parts(root: ET.Element, mjcf_dir: Path) -> int:
    """Swap the hand's visual meshes for the MANUFACTURER's own body+cover parts.

    This repo's hand meshes are one mesh per link, so a flat colour per link is the best a
    renderer can do with them -- and the published model splits every segment into a BLACK
    structural body and a WHITE back cover, which is most of what the real hand looks like.
    scripts/import_xhand_back_covers.py pre-transforms both published parts into this
    repo's link frames (solved per link, 1.9-4.5 mm nearest-neighbour residual), and they
    are welded here because the published joints holding the covers are type="fixed" with
    rpy="0 0 0" -- a pure translation, so nothing is approximated kinematically.

    The repo's own meshes stay in the model for collision, which rendering never reads.
    """
    # DEFAULT OFF. Grafting the published meshes cannot be made exact here: they are a
    # different revision of this repo's hand -- best rigid fits are 1.3-2.4 mm RMSE with
    # 4-7 mm worst case, the palm alone landing ~7 mm (4.7 px) out -- so swapped parts sit
    # visibly proud of the hand. Our own geometry with the published COLOURS cannot offset
    # by construction, so that is the default; SPACES_SIM_PUBLISHED_PARTS=on opts in.
    if os.environ.get("SPACES_SIM_PUBLISHED_PARTS", "off").strip().lower() not in ("on", "1", "true"):
        return 0
    cfg = next((mjcf_dir.parent / "data" / "config").glob("*_back_covers.json"), None)
    if cfg is None:
        return 0
    try:
        blob = json.loads(cfg.read_text())
    except Exception:                                                # noqa: BLE001
        return 0
    covers = blob.get("covers") or {}
    if not covers:
        return 0

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    mats: dict[str, str] = {}
    meshes: dict[str, str] = {}
    for link, spec in covers.items():
        for part in spec["parts"]:
            rgba = part["rgba"]
            if rgba not in mats:
                name = f"cei_pub_mat_{len(mats)}"
                mats[rgba] = name
                ET.SubElement(asset, "material", {"name": name, "rgba": rgba, **_MAT_FINISH})
            if part["mesh"] not in meshes:
                mname = f"cei_pub_{Path(part['mesh']).stem}"
                meshes[part["mesh"]] = mname
                ET.SubElement(asset, "mesh",
                              {"name": mname, "file": f"xhand_back/{part['mesh']}"})

    # Validation aid: with SPACES_SIM_COVERS=off only the published BODIES are swapped in,
    # so their silhouette can be compared against this repo's own meshes. Placement is
    # correct when those two agree; the covers then legitimately ADD area on top.
    want_covers = os.environ.get("SPACES_SIM_COVERS", "on").strip().lower() not in ("off", "0", "false")
    swapped = 0
    for parent in root.iter():
        for geom in list(parent.findall("geom")):
            if geom.get("class") != "visual":
                continue
            link = (geom.get("name") or "").replace("_visual_0", "")
            spec = covers.get(link)
            if not spec:
                continue
            idx = list(parent).index(geom)
            parent.remove(geom)
            use = [p for p in spec["parts"] if want_covers or p.get("role") != "cover"]
            for off, part in enumerate(use):
                parent.insert(idx + off, ET.Element("geom", {
                    "name": f"{link}_pub_{off}",
                    "type": "mesh",
                    "mesh": meshes[part["mesh"]],
                    "class": "visual",
                    "material": mats[part["rgba"]],
                }))
            swapped += 1
    return swapped


def _graft_published_hand(root: ET.Element, mjcf_dir: Path) -> int:
    """Replace the hand subtree with the manufacturer's own model.

    WHY THIS AND NOT A PER-PART SWAP
        Dropping the published meshes onto this repo's hand links was tried four ways and
        cannot be made exact -- the published model is a different REVISION of this
        geometry, so the best rigid registration settles at 1.3-2.4 mm RMSE with 4-7 mm
        worst case and parts sit visibly proud of the hand. Rebuilding the subtree moves
        the problem instead of fitting it: geometry, link frames and materials then all
        come from one source and are consistent with each other, leaving exactly ONE
        transform to establish -- where the hand mounts.

        That transform turned out to be exact. Fitting the palm body recovered an axis
        permutation with zero translation (0.1 mm) to within 0.6%, which is what one
        expects if both models descend from the same official URDF, so it is applied as the
        exact permutation. The 2.43 mm that remains is the revision difference, and it is
        now ONE uniform offset for the whole hand rather than eleven independent ones.

        The published joint names differ (thumb_joint1 where this repo says
        thumb_bend_joint, middle where this repo says mid), so they are renamed on the way
        in. That matters: the retargeted qpos addresses joints BY NAME.

    This repo's hand body is kept as the mount point, with its own pos/quat untouched, and
    the published root is inserted beneath it -- so nothing about the arm or the wrist
    changes, and the only new transform is the permutation.

    UNFINISHED, AND OFF BY DEFAULT. The mount is solid: the palm lands within 1.8 mm of
    this repo's palm. What is not solved is the JOINT correspondence. Driving the published
    chain with this repo's qpos leaves the fingers in different poses -- hand silhouette
    IoU 0.42 against our own hand, centroids up to 43 px out -- because the two revisions
    do not share a zero pose: measured per finger link, the published zero sits 54-234 mm
    from ours. Reconciling that needs a per-joint zero offset and axis check, and until it
    is done this path would render a hand in a different pose than the recorded action
    describes, which is worse than rendering it in the wrong colour.
    """
    cfg = mjcf_dir.parent / "data" / "config"
    spec_path = next(cfg.glob("*_published_hand.json"), None)
    if spec_path is None:
        return 0
    spec = json.loads(spec_path.read_text())
    pub_path = mjcf_dir / spec["published_mjcf"]
    if not pub_path.is_file():
        return 0

    pub = ET.parse(pub_path).getroot()
    pub_body = pub.find("worldbody/body")
    if pub_body is None:
        return 0

    # merge assets, rewriting mesh paths to this model's meshdir
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    sub = spec.get("mesh_subdir", "")
    for mesh in pub.findall("asset/mesh"):
        el = ET.SubElement(asset, "mesh", dict(mesh.attrib))
        el.set("file", f"{sub}/{Path(mesh.get('file')).name}" if sub else mesh.get("file"))
    for mat in pub.findall("asset/material"):
        ET.SubElement(asset, "material", dict(mat.attrib))

    jmap = spec.get("joint_map") or {}
    for joint in pub_body.iter("joint"):
        name = joint.get("name")
        if name in jmap:
            joint.set("name", jmap[name])
    R = np.asarray(spec["R"], dtype=float)
    pub_body.set("quat", " ".join(f"{v:.9g}" for v in matrix_to_quat_wxyz(R)))
    pub_body.set("pos", " ".join(f"{v:.9g}" for v in np.asarray(spec["t"], dtype=float)))

    target = spec["graft_root"]
    grafted = 0
    for parent in root.iter("body"):
        if parent.get("name") != target:
            continue
        # strip what this repo had: its visual/collision geoms and the finger subtree
        for child in list(parent):
            if child.tag in ("geom", "body"):
                parent.remove(child)
        parent.append(pub_body)
        grafted = 1
        break
    return grafted


def _apply_textures(root: ET.Element, mjcf_dir: Path) -> int:
    """Point UV-mapped visual geoms at the vendor palette texture. Returns how many."""
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    # MuJoCo resolves <texture file> against texturedir, NOT meshdir, and this MJCF only
    # sets meshdir -- so an undeclared texturedir makes the file silently unfindable.
    compiler = root.find("compiler")
    if compiler is not None and not compiler.get("texturedir"):
        compiler.set("texturedir", compiler.get("meshdir", "assets"))

    made = 0
    for key, rel in _TEXTURES.items():
        raw = mjcf_dir / "assets" / rel
        if not raw.is_file():
            continue
        filled_rel = f"cei_sim/{Path(rel).stem}_filled.png"
        filled = mjcf_dir / "assets" / filled_rel
        if not filled.is_file():
            build_filled_palette(raw, filled)
        rel = filled_rel
        tname, mname = f"cei_tex_{key}", f"cei_texmat_{key}"
        if asset.find(f"texture[@name='{tname}']") is None:
            ET.SubElement(asset, "texture", {"name": tname, "type": "2d", "file": rel})
            ET.SubElement(asset, "material", {
                "name": mname, "texture": tname,
                "specular": "0.5", "shininess": "0.25", "reflectance": "0.05",
            })
        prefixes = _TEXTURED_PREFIX.get(key, ())
        for geom in root.iter("geom"):
            if geom.get("class") != "visual":
                continue
            name = geom.get("name") or ""
            if any(name.startswith(pre) for pre in prefixes):
                geom.set("material", mname)
                made += 1
    return made


def _palette_enabled() -> bool:
    return os.environ.get("SPACES_SIM_PALETTE", "on").strip().lower() not in ("off", "0", "false")


def _apply_appearance(root: ET.Element) -> int:
    """Give visual geoms per-link materials and the scene usable light. Returns how many
    geoms were recoloured."""
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    made: dict[str, str] = {}
    for i, (_, rgba) in enumerate(_PALETTE):
        if rgba in made:
            continue
        name = f"cei_sim_mat_{i}"
        made[rgba] = name
        ET.SubElement(asset, "material", {
            "name": name, "rgba": rgba,  # noqa: E501
            # a little specular so curved shells read as curved rather than as flat fill
            **_MAT_FINISH,
        })

    touched = 0
    for geom in root.iter("geom"):
        if geom.get("class") != "visual":
            continue
        name = geom.get("name") or ""
        for pattern, rgba in _PALETTE:
            if pattern in name:
                geom.set("material", made[rgba])
                touched += 1
                break

    apply_sim_lighting(root)
    return touched


def apply_sim_lighting(root: ET.Element) -> None:
    """The headlight and fill light every simulation render is lit by.

    A single trackcom light leaves whole links in flat shade. The headlight guarantees
    the robot is lit from wherever the fitted camera happens to be, and one fill light
    keeps the shadowed side from going to black. Public so that the simulation test bed
    (``spaces.sim``) lights its scenes exactly like the renders composited into training data.
    """
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    head = visual.find("headlight")
    if head is None:
        head = ET.SubElement(visual, "headlight")
    for k, v in _HEADLIGHT.items():
        head.set(k, v)
    world = root.find("worldbody")
    if world is not None and not world.findall("light[@name='cei_sim_fill']"):
        ET.SubElement(world, "light", {
            "name": "cei_sim_fill", "mode": "fixed", "directional": "true",
            "pos": "1.2 -1.0 1.6", "dir": "-0.5 0.45 -0.75",
            "diffuse": "0.35 0.35 0.35", "specular": "0.1 0.1 0.1",
        })


def no_cast_shadows(model) -> int:
    """The compiled-model twin of disable_shadows: no light casts shadows. Returns how many."""
    n = int(model.nlight)
    model.light_castshadow[:] = 0
    return n


def disable_shadows(root: ET.Element) -> int:
    """Stop every light in the tree from casting shadows. Returns how many were changed.

    Used by the simulation test bed, where the robot is rendered alone and composited: a
    composite cannot carry the inserted robot's shadow onto the background, so the only
    consistent choice is no shadows in the source scene, the composite and the evaluation
    scene alike.
    """
    n = 0
    for light in root.iter("light"):
        light.set("castshadow", "false")
        n += 1
    return n


# ── camera math ──────────────────────────────────────────────────────────────
def opencv_R_to_mujoco(R_cv: np.ndarray) -> np.ndarray:
    """OpenCV camera rotation -> MuJoCo camera rotation.

    OpenCV's camera basis is (right, down, forward); MuJoCo's (and OpenGL's) is
    (right, up, backward). Both are right-handed, so the change of basis is a flip of
    the last two axes: ``R_mj = R_cv @ diag(1, -1, -1)``.
    """
    R_cv = np.asarray(R_cv, dtype=float).reshape(3, 3)
    return R_cv @ np.diag([1.0, -1.0, -1.0])


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> (w, x, y, z), the order MJCF's ``quat`` attribute uses."""
    R = np.asarray(R, dtype=float).reshape(3, 3)
    t = R.trace()
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] >= R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.asarray([w, x, y, z], dtype=float)
    return q / np.linalg.norm(q)


def fovy_degrees(fy: float, height: int) -> float:
    """Vertical FOV for a pinhole with focal ``fy`` over ``height`` pixels."""
    return math.degrees(2.0 * math.atan((height / 2.0) / float(fy)))


def render_width(width: int, fx: float, fy: float) -> int:
    """Width to rasterise at so that a horizontal squeeze back to ``width`` yields fx.

    See the module docstring: rendering square-pixel at fy and then scaling x by
    ``width / render_width`` reproduces fx exactly.
    """
    return max(1, int(round(float(width) * float(fy) / float(fx))))


def project_opencv(K: np.ndarray, T_cam_in_world: np.ndarray, P_world: np.ndarray) -> np.ndarray:
    """Pixel of a world point under the fitted camera -- the reference the MuJoCo
    camera has to agree with. ``T_cam_in_world`` is camera-in-world (OpenCV axes)."""
    P_world = np.asarray(P_world, dtype=float).reshape(-1, 3)
    R = np.asarray(T_cam_in_world, dtype=float)[:3, :3]
    c = np.asarray(T_cam_in_world, dtype=float)[:3, 3]
    # world -> camera is the inverse of camera-in-world
    P_cam = (P_world - c) @ R
    uv = (np.asarray(K, dtype=float) @ P_cam.T).T
    return uv[:, :2] / uv[:, 2:3]


def apply_sim_appearance(root: ET.Element, mjcf_dir: Path) -> None:
    """Recolour a robot MJCF tree in place: the appearance every simulation render uses.

    Shared by :func:`mjcf_with_camera` and the simulation test bed (``spaces.sim``), so a
    robot drawn into training data and the same robot simulated at evaluation time cannot
    drift apart in appearance.
    """
    mjcf_dir = Path(mjcf_dir)
    if _palette_enabled():
        _apply_appearance(root)
    # Order matters: authored palette first as the fallback, then colours measured from
    # the robot's own capture, then the vendor texture, which is the only source that
    # varies WITHIN a link and so should win where it applies (the UR arm).
    _apply_measured(root, mjcf_dir)
    _apply_textures(root, mjcf_dir)
    # Last: the published parts replace the hand's geometry outright, so they must win over
    # any per-link colour assigned above.
    _apply_published_parts(root, mjcf_dir)
    # Last of all: the whole hand subtree may be replaced by the manufacturer's own model,
    # which supersedes every per-link colour or part swap above.
    # DEFAULT OFF, and for a correctness reason rather than an aesthetic one -- see
    # _graft_published_hand: our retargeted qpos is only meaningful in THIS model, and the
    # published chain's zero pose differs from ours by 54-234 mm per finger link, so
    # driving it with our joint values would put the rendered hand in a different pose than
    # the action label says. That silently corrupts the training pairs.
    if os.environ.get("SPACES_SIM_PUBLISHED_HAND", "off").strip().lower() in ("on", "1", "true"):
        _graft_published_hand(root, mjcf_dir)


# ── MJCF with a camera welded into the world ─────────────────────────────────
def mjcf_with_camera(mjcf_path: Path, pos: np.ndarray, quat_wxyz: np.ndarray,
                     fovy_deg: float, *, offwidth: int = 0, offheight: int = 0,
                     sim_appearance: bool = True) -> Path:
    """Write a copy of the MJCF carrying a fixed camera at the fitted pose.

    A fixed camera is used rather than driving ``MjvCamera``, whose azimuth / elevation /
    distance parametrisation cannot express an arbitrary pose without a conversion that
    is itself easy to get wrong. The copy is written NEXT TO the original so that
    ``meshdir`` and every relative asset path still resolve. ``sim_appearance=False``
    leaves the robot as authored, for a caller that applies its own appearance.
    """
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    world = root.find("worldbody")
    if world is None:
        world = ET.SubElement(root, "worldbody")
    for cam in world.findall(f"camera[@name='{CAMERA_NAME}']"):
        world.remove(cam)
    if sim_appearance:
        apply_sim_appearance(root, Path(mjcf_path).parent)
    elif _palette_enabled():
        apply_sim_lighting(root)            # the light apply_sim_appearance would have set
    # MuJoCo's offscreen framebuffer defaults to 640x480, and the anisotropy fix above
    # rasterises WIDER than the output (822 for this rig), which the renderer refuses
    # rather than silently cropping. Declare a buffer big enough for the raster size.
    if offwidth or offheight:
        visual = root.find("visual")
        if visual is None:
            visual = ET.SubElement(root, "visual")
        glob = visual.find("global")
        if glob is None:
            glob = ET.SubElement(visual, "global")
        if offwidth:
            glob.set("offwidth", str(int(offwidth)))
        if offheight:
            glob.set("offheight", str(int(offheight)))
    ET.SubElement(world, "camera", {
        "name": CAMERA_NAME,
        "mode": "fixed",
        "pos": " ".join(f"{v:.9g}" for v in np.asarray(pos, dtype=float).reshape(3)),
        "quat": " ".join(f"{v:.9g}" for v in np.asarray(quat_wxyz, dtype=float).reshape(4)),
        "fovy": f"{float(fovy_deg):.9g}",
    })
    fd, tmp = tempfile.mkstemp(suffix=".xml", prefix=f".{mjcf_path.stem}_simcam_",
                               dir=str(mjcf_path.parent))
    os.close(fd)
    out = Path(tmp)
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


class SimRobotRenderer:
    """Renders one target robot through one fitted camera.

    Built once per (target, camera) and reused across frames: loading the MJCF and
    creating a GL context are the expensive parts, and an episode is hundreds of frames.
    """

    def __init__(self, mjcf_path: Path, T_cam_in_root: np.ndarray, K: np.ndarray,
                 width: int, height: int, *, joint_names: list[str] | None = None,
                 appearance=None, shadows: bool = True):
        """``appearance``: optional ``MjSpec -> bool`` replacing this module's appearance
        (it returns whether the robot has open meshes, which need face culling off).
        ``shadows=False``: no light casts shadows (no self-shadowing on the robot), for a
        source scene rendered without shadows, so the composited robot is lit like the
        robot in that scene."""
        import mujoco

        self.mujoco = mujoco
        self.width, self.height = int(width), int(height)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        self.render_w = render_width(self.width, fx, fy)
        self.fovy = fovy_degrees(fy, self.height)

        T = np.asarray(T_cam_in_root, dtype=float).reshape(4, 4)
        quat = matrix_to_quat_wxyz(opencv_R_to_mujoco(T[:3, :3]))
        self._tmp_mjcf = mjcf_with_camera(Path(mjcf_path), T[:3, 3], quat, self.fovy,
                                          offwidth=self.render_w, offheight=self.height,
                                          sim_appearance=appearance is None)
        double_sided = False
        try:
            if appearance is None:
                self.model = mujoco.MjModel.from_xml_path(str(self._tmp_mjcf))
            else:
                spec = mujoco.MjSpec.from_file(str(self._tmp_mjcf))
                double_sided = bool(appearance(spec))
                self.model = spec.compile()
        finally:
            self._tmp_mjcf.unlink(missing_ok=True)
        if not shadows:
            no_cast_shadows(self.model)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.render_w)
        if double_sided:
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = False
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA_NAME)
        if self.cam_id < 0:
            raise RuntimeError("the injected simulation camera is missing from the model")
        self._qpos_adr = self._resolve_joints(joint_names) if joint_names else None

    def _resolve_joints(self, joint_names: list[str]) -> np.ndarray:
        """qpos addresses for the aligned trajectory's joints, looked up BY NAME.

        The aligned json ships ``qpos_joints``, so there is no need to assume that its
        column order matches the MJCF's joint order -- and no silent mis-assignment if a
        hand is re-declared. A missing joint is fatal rather than skipped: a robot
        rendered with one finger stuck at zero is still a plausible-looking image.
        """
        mujoco = self.mujoco
        adr = []
        missing = []
        for name in joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                missing.append(name)
                continue
            adr.append(int(self.model.jnt_qposadr[jid]))
        if missing:
            raise KeyError(f"joints absent from {Path(self.model.names[:0] or b'').name or 'the MJCF'}: "
                           f"{missing}")
        return np.asarray(adr, dtype=int)

    def set_qpos(self, qpos: np.ndarray) -> None:
        q = np.asarray(qpos, dtype=float).reshape(-1)
        if self._qpos_adr is None:
            n = min(q.size, self.model.nq)
            self.data.qpos[:n] = q[:n]
        else:
            if q.size != self._qpos_adr.size:
                raise ValueError(f"expected {self._qpos_adr.size} joint values, got {q.size}")
            self.data.qpos[self._qpos_adr] = q
        self.mujoco.mj_forward(self.model, self.data)

    def render(self) -> tuple[np.ndarray, np.ndarray]:
        """(bgr, alpha) at the episode's resolution.

        Two passes: colour, then segmentation for the mask. The mask comes from
        segmentation rather than a luminance threshold because a dark robot part against
        a dark background is exactly where thresholding silently eats the arm.
        """
        import cv2

        self.renderer.disable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=self.cam_id)
        rgb = self.renderer.render()

        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=self.cam_id)
        seg = self.renderer.render()
        self.renderer.disable_segmentation_rendering()

        alpha = (np.asarray(seg)[..., 0] >= 0).astype(np.uint8) * 255
        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        bgr = bgr * (alpha[..., None] > 0)          # background must be black, not grey
        if self.render_w != self.width:
            bgr = cv2.resize(bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
            alpha = cv2.resize(alpha, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return bgr.astype(np.uint8), alpha.astype(np.uint8)

    def close(self) -> None:
        try:
            self.renderer.close()
        except Exception:                                            # noqa: BLE001
            pass


def render_episode_frames(*, mjcf_path: Path, T_cam_in_root: np.ndarray, K: np.ndarray,
                          width: int, height: int, qpos: np.ndarray,
                          joint_names: list[str] | None, out_dir: Path,
                          phase: str = "sim_robot", limit: int = 0, appearance=None, shadows: bool = True) -> int:
    """Write the RoboGS-shaped staging frames for one view. Returns the frame count."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    qpos = np.asarray(qpos, dtype=float)
    n = qpos.shape[0] if limit <= 0 else min(limit, qpos.shape[0])
    r = SimRobotRenderer(mjcf_path, T_cam_in_root, K, width, height, joint_names=joint_names,
                         appearance=appearance, shadows=shadows)
    try:
        for i in range(n):
            r.set_qpos(qpos[i])
            bgr, alpha = r.render()
            cv2.imwrite(str(out_dir / f"{phase}_step{i:03d}.png"), bgr)
            cv2.imwrite(str(out_dir / f"{phase}_step{i:03d}_alpha.png"), alpha)
    finally:
        r.close()
    return n
