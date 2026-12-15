#!/usr/bin/env python3
"""Build assets/xarm7_dex3-1: a UFACTORY xArm7 with a Unitree Dex3-1 right hand on its flange.

Sources (MuJoCo Menagerie, pinned): ``ufactory_xarm7/xarm7_nohand.xml`` (BSD-3, UFACTORY)
and the right hand of ``unitree_g1/g1_with_hands.xml`` (BSD-3, Unitree). The hand's bodies,
joints, inertias and meshes are taken unchanged from the G1 model; only the mount is new:
the palm frame (hand axis +x, the palm mesh's back face at x = 0) is placed at the xArm7
flange (link7 origin, tool axis +z) with hand +x along tool +z and no adapter.

The output follows this repo's target conventions (see assets/ur7e_xhand): ``visual``
(group 2, no contacts) and ``collision`` (group 3) geom classes, ``<body>_visual_0`` /
``<body>_collision_0`` names, no actuators (spaces.sim adds them), the robot root at the world
origin on the table top. Names are prefixed ``xarm7_`` (arm) and ``dex3_`` (hand).

    python scripts/build_xarm7_dex3_1.py            # fetches the pinned Menagerie commit
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NAME = "xarm7_dex3-1"
MENAGERIE = "https://github.com/google-deepmind/mujoco_menagerie.git"
COMMIT = "370c43965323c0944b433b202aac5058b5f907a9"
OUT = REPO / "assets" / NAME / "mjcf"
# Palm mesh frame relative to the G1 right_wrist_yaw_link (the palm geom's pose there).
PALM_IN_WRIST = (0.0415, -0.003, 0.0)
MOUNT_QUAT = "0.7071068 0 -0.7071068 0"        # hand +x -> flange +z (rotation -90 deg about y)
ARM_JOINT_CLASS = {1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3}   # xarm7 size classes
ARM_DAMPING = {1: "10", 2: "5", 3: "2"}
HAND_LINKS = ("palm", "thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
TIPS = {"thumb_2": "0 0.052 0", "index_1": "0.052 0 0", "middle_1": "0.052 0 0"}


def fetch(dst: Path) -> Path:
    if not (dst / "ufactory_xarm7").is_dir():
        subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", MENAGERIE, str(dst)], check=True)
        subprocess.run(["git", "-C", str(dst), "sparse-checkout", "set", "ufactory_xarm7", "unitree_g1"], check=True)
        subprocess.run(["git", "-C", str(dst), "checkout", COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(dst), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        raise SystemExit(f"FATAL: {dst} is at {head}, expected {COMMIT}")
    return dst


def sub(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items() if v is not None})


def visual_collision(body, name, mesh, material, collision=None):
    """The repo's geom pair: a visual mesh, and a collision geom (the same mesh unless the
    source declares a primitive)."""
    sub(body, "geom", name=f"{name}_visual_0", type="mesh", mesh=mesh, **{"class": "visual"}, material=material)
    if collision is None:
        sub(body, "geom", name=f"{name}_collision_0", type="mesh", mesh=mesh, **{"class": "collision"})
    else:
        sub(body, "geom", name=f"{name}_collision_0", **{"class": "collision"}, **collision)


def build_arm(src: ET.Element, world: ET.Element, asset: ET.Element) -> ET.Element:
    """The xArm7 chain under world, renamed xarm7_*; returns link7."""
    used = sorted({g.get("mesh") for g in src.iter("geom") if g.get("mesh")})
    for m in used:
        sub(asset, "mesh", name=f"xarm7_{m}_visual_0", file=f"xarm7/{m}.stl")
    parent, link7 = world, None
    for b in src.iter("body"):
        n = b.get("name")
        nb = sub(parent, "body", name=f"xarm7_{n}", pos="0 0 0" if n == "link_base" else b.get("pos"),
                 quat=b.get("quat"))
        inertial = b.find("inertial")
        if inertial is not None:
            sub(nb, "inertial", **inertial.attrib)
        j = b.find("joint")
        if j is not None:
            k = int(j.get("name")[-1])
            sub(nb, "joint", name=f"xarm7_joint{k}", type="hinge", axis="0 0 1",
                range=j.get("range") or "-6.28319 6.28319", damping=ARM_DAMPING[ARM_JOINT_CLASS[k]],
                armature="0.1", frictionloss="1")
        for gm in b.findall("geom"):
            mesh = gm.get("mesh")
            visual_collision(nb, f"xarm7_{n}" if mesh != "end_tool" else "xarm7_end_tool",
                             f"xarm7_{mesh}_visual_0", "xarm7_" + (gm.get("material") or "white"))
        parent = nb
        if n == "link7":
            link7 = nb
    return link7


def build_hand(g1: ET.Element, link7: ET.Element, asset: ET.Element) -> None:
    """The G1's right Dex3-1, re-rooted at its palm and mounted on the flange."""
    wr = next(b for b in g1.iter("body") if b.get("name") == "right_wrist_yaw_link")
    for n in HAND_LINKS:
        sub(asset, "mesh", name=f"dex3_right_hand_{n}_link_visual_0", file=f"dex3_1/right_hand_{n}_link.STL")
    off = [float(v) for v in PALM_IN_WRIST]
    shift = lambda s: " ".join(f"{float(a) - b:.6g}" for a, b in zip(s.split(), off))    # noqa: E731
    palm = sub(link7, "body", name="dex3_right_hand_palm_link", pos="0 0 0", quat=MOUNT_QUAT)
    wi = wr.find("inertial").attrib                  # G1 wrist-yaw link: mostly the palm
    sub(palm, "inertial", pos=shift(wi["pos"]), quat=wi["quat"], mass=wi["mass"], diaginertia=wi["diaginertia"])
    visual_collision(palm, "dex3_right_hand_palm_link", "dex3_right_hand_palm_link_visual_0", "dex3_metal")

    def copy(src_body, parent, top):
        n = src_body.get("name")                      # right_hand_<finger>_<k>_link
        nb = sub(parent, "body", name=f"dex3_{n}", pos=shift(src_body.get("pos")) if top else src_body.get("pos"),
                 quat=src_body.get("quat"))
        sub(nb, "inertial", **src_body.find("inertial").attrib)
        j = src_body.find("joint")
        sub(nb, "joint", name=f"dex3_{j.get('name')}", type="hinge", axis=j.get("axis"), range=j.get("range"),
            armature="0.01", frictionloss="0.3")
        geoms = src_body.findall("geom")
        col = next((x for x in geoms if x.get("class") == "collision"), None)
        prim = None if col is None or col.get("mesh") else {k: col.get(k) for k in ("type", "size", "pos") if col.get(k)}
        visual_collision(nb, f"dex3_{n}", f"dex3_{n}_visual_0", "dex3_metal", collision=prim)
        key = n.replace("right_hand_", "").replace("_link", "")
        if key in TIPS:
            sub(nb, "body", name=f"dex3_right_hand_{key.split('_')[0]}_tip", pos=TIPS[key])
        for c in src_body.findall("body"):
            copy(c, nb, False)

    for c in wr.findall("body"):
        copy(c, palm, True)


def build(menagerie: Path) -> ET.Element:
    x = ET.parse(menagerie / "ufactory_xarm7" / "xarm7_nohand.xml").getroot()
    g = ET.parse(menagerie / "unitree_g1" / "g1_with_hands.xml").getroot()
    root = ET.Element("mujoco", {"model": NAME})
    sub(root, "compiler", angle="radian", meshdir="assets", autolimits="true", balanceinertia="true")
    d = sub(root, "default")
    sub(sub(d, "default", **{"class": "visual"}), "geom", contype="0", conaffinity="0", group="2")
    sub(sub(d, "default", **{"class": "collision"}), "geom", group="3", rgba="0.15 0.55 0.85 0.0")
    asset = sub(root, "asset")
    for m in x.find("asset").findall("material"):              # xArm white / gray
        sub(asset, "material", name=f"xarm7_{m.get('name')}", rgba=m.get("rgba"))
    for m in g.find("asset").findall("material"):              # G1 metal / black
        sub(asset, "material", name=f"dex3_{m.get('name')}", rgba=m.get("rgba"))
    world = sub(root, "worldbody")
    # The light every other robot MJCF of this repo carries (ur7e_xhand.xml, panda_2f85.xml):
    # the simulation scenes and the SPACES target renders take their lighting from it plus
    # render_sim's headlight and fill light. Without it the xArm7's scene rendered the table
    # at about half the brightness of the UR7e-XHand's.
    sub(world, "light", name="top", pos="0 0 2", mode="trackcom")
    link7 = build_arm(x.find("worldbody").find("body"), world, asset)
    build_hand(g, link7, asset)
    return root


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--menagerie", default=None, help="an existing checkout (default: fetch the pinned commit)")
    a = ap.parse_args()
    tmp = None
    if a.menagerie:
        men = Path(a.menagerie)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="menagerie_"))
        men = fetch(tmp / "mujoco_menagerie")
    try:
        (OUT / "assets" / "xarm7").mkdir(parents=True, exist_ok=True)
        (OUT / "assets" / "dex3_1").mkdir(parents=True, exist_ok=True)
        x_src = ET.parse(men / "ufactory_xarm7" / "xarm7_nohand.xml").getroot()
        for m in sorted({gm.get("mesh") for gm in x_src.iter("geom") if gm.get("mesh")}):
            shutil.copy2(men / "ufactory_xarm7" / "assets" / f"{m}.stl", OUT / "assets" / "xarm7" / f"{m}.stl")
        for n in HAND_LINKS:
            shutil.copy2(men / "unitree_g1" / "assets" / f"right_hand_{n}_link.STL", OUT / "assets" / "dex3_1")
        shutil.copy2(men / "ufactory_xarm7" / "LICENSE", OUT / "assets" / "xarm7" / "LICENSE")
        shutil.copy2(men / "unitree_g1" / "LICENSE", OUT / "assets" / "dex3_1" / "LICENSE")
        root = build(men)
        ET.indent(root)
        path = OUT / f"{NAME}.xml"
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=False)
        (OUT / "PROVENANCE.md").write_text(
            f"# {NAME} MJCF provenance\n\nBuilt by `scripts/build_xarm7_dex3_1.py` from MuJoCo Menagerie "
            f"commit `{COMMIT}`:\n\n* arm: `ufactory_xarm7/xarm7_nohand.xml` and its meshes (BSD-3, UFACTORY; "
            f"`assets/xarm7/LICENSE`)\n* hand: the right Dex3-1 of `unitree_g1/g1_with_hands.xml` and its meshes "
            f"(BSD-3, Unitree; `assets/dex3_1/LICENSE`)\n\nMount: the palm frame (hand axis +x, palm back face at "
            f"x = 0) at the xArm7 flange (link7 origin, tool axis +z), hand +x along tool +z (quat "
            f"`{MOUNT_QUAT}`), no adapter. Change MOUNT_QUAT / add an offset in the builder for a real mount.\n")
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(path))
        print(f"[build] {path.relative_to(REPO)}: {m.nbody} bodies, {m.njnt} joints, {m.ngeom} geoms, "
              f"{m.nmesh} meshes, mass {m.body_mass.sum():.3f} kg")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
