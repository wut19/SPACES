#!/usr/bin/env python3
"""Build assets/tidybot_leaphand: the Stanford TidyBot (holonomic mobile base + Kinova Gen3 arm) with a
LEAP Hand in place of its Robotiq 2F-85, the base parked on the floor, as a SPACES target for the
simulation test bed's table-less scene (SPACES_SIM_SCENE=floor: the objects on the floor, z = 0).

Sources (pinned):
* google-deepmind/mujoco_menagerie commit COMMIT, ``stanford_tidybot/tidybot.xml`` and its meshes: the
  base (MIT, Stanford IPRL) and the Kinova Gen3 (BSD-3, Kinova; Menagerie's kinova_gen3). Bodies,
  inertias, joint axes and meshes are taken unchanged.
* The LEAP Hand of this repo's ``assets/ur7e_leaphand`` (the SPACES model, also on fr3v2_leaphand): the
  palm subtree unchanged, so the hand's SPACES contact points and contact groups
  (configs/cei/ur7e_leaphand) apply as they are. It sits on the Gen3's tool flange as it sits on the
  UR7e's ``tool0`` (the same offset and orientation); the frame the Robotiq had on the flange (z out
  of the flange) stands in for tool0.

What is new:
* Parked base. The base's planar joints (x, y, heading) are fixed: the base is a static body under a
  static ``tidybot_mount`` at the world origin (the CEI root, like every robot of the repo), standing
  on the floor (FLOOR_Z = 0, the floor scene's ground) at PARK, behind the objects where the source
  Franka stands (the mobile robot's scene has no table). Its geometry is
  massless: it never moves, and a mass would only pull the robot's trackcom top light down to it.
* RISER: an optional column between the base and the arm (0 = the TidyBot as built).
* Gen3 joints named gen3_joint_1..7. The continuous ones (1, 3, 5, 7) are limited to +-2 pi, since the
  position actuators spaces.sim adds inherit the joint range; armature 0.1 as Menagerie's kinova_gen3
  (the TidyBot file has none). The Robotiq, the base camera and the wrist camera are dropped.
* The repo's conventions (see assets/xarm7_dex3-1): ``visual`` (group 2, no contacts) and
  ``collision`` (group 3) geom classes, ``<body>_visual_k`` / ``<body>_collision_k`` names, no
  actuators (spaces.sim adds them), the top light every robot MJCF of the repo carries.

Movable variant (``tidybot_leaphand_mobile``, base motion is part of the retargeting): the same robot with the
TidyBot's planar base joints (``tidybot_base_x`` /
``tidybot_base_y`` slides, ``tidybot_base_yaw`` hinge, as Menagerie's joint_x / joint_y / joint_th) under the
mount, the base's 60 kg (Menagerie's body mesh mass, here as a box inertial), and the top light fixed in place
(a trackcom light would follow the moving base and change the floor's lighting). BASE_RANGE keeps the base
behind the region the objects can occupy at every heading in range: x <= 0 (the base's front edge, rotated by
up to 20 deg, at most 0.31 m ahead of its centre), y +-0.35 m, yaw +-20 deg.

    python scripts/build_tidybot_leaphand.py                        # fetches the pinned Menagerie commit
    python scripts/build_tidybot_leaphand.py --src /tmp/menagerie   # a Menagerie checkout at COMMIT
"""
from __future__ import annotations

import argparse
import copy
import math
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NAME = "tidybot_leaphand"
MENAGERIE = "https://github.com/google-deepmind/mujoco_menagerie.git"
COMMIT = "eea4c7431b63da8278b0ff31638e0b0e941cec0e"
SUBDIR = "stanford_tidybot"
LEAP_MJCF = REPO / "assets" / "ur7e_leaphand" / "mjcf" / "ur7e_leaphand.xml"
OUT = REPO / "assets" / NAME / "mjcf"
NAME_MOBILE = "tidybot_leaphand_mobile"
OUT_MOBILE = REPO / "assets" / NAME_MOBILE / "mjcf"
BASE_JOINTS = ("tidybot_base_x", "tidybot_base_y", "tidybot_base_yaw")
BASE_RANGE = {"tidybot_base_x": (-0.40, 0.0), "tidybot_base_y": (-0.35, 0.35),
              "tidybot_base_yaw": (-math.radians(20.0), math.radians(20.0))}
BASE_MASS = 60.0          # Menagerie's base body mesh mass
BASE_BOX = (0.482, 0.482, 0.308)   # the base meshes' extent (m), for the box inertia

FLOOR_Z = 0.0             # the floor scene's ground (spaces.sim.scene, SPACES_SIM_SCENE=floor) is the CEI root plane
PARK = (0.0, 0.0, 0.0)    # base centre x, y (m) and heading (deg), chosen with scripts/tidybot_reach.py
RISER = 0.0               # column between the base's arm plate and the Gen3 base (m); 0 = as built
RISER_RADIUS = 0.055
ARM_MOUNT_Z = 0.335       # the Gen3 base above the base's origin (tidybot.xml)
GEN3_ARMATURE = 0.1       # Menagerie's kinova_gen3
CONTINUOUS = f"{-2 * math.pi:.9g} {2 * math.pi:.9g}"
# Menagerie body -> this model's body; the arm joints are joint_1..7 -> gen3_joint_1..7
GEN3_BODIES = {"gen3/base_link": "gen3_base_link", "shoulder_link": "gen3_shoulder_link",
               "half_arm_1_link": "gen3_half_arm_1_link", "half_arm_2_link": "gen3_half_arm_2_link",
               "forearm_link": "gen3_forearm_link", "spherical_wrist_1_link": "gen3_spherical_wrist_1_link",
               "spherical_wrist_2_link": "gen3_spherical_wrist_2_link", "bracelet_link": "gen3_bracelet_link"}
ARM_JOINTS = tuple(f"gen3_joint_{i}" for i in range(1, 8))
BASE_MATERIALS = {"black": "tidybot_black", "gray": "tidybot_gray", "dark_gray": "tidybot_dark_gray"}
GEN3_RGBA = "0.75294 0.75294 0.75294 1"   # tidybot.xml's gen3/visual default


def fetch(dst: Path) -> Path:
    if not (dst / SUBDIR).is_dir():
        subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", MENAGERIE, str(dst)], check=True)
        subprocess.run(["git", "-C", str(dst), "sparse-checkout", "set", SUBDIR, "kinova_gen3"], check=True)
        subprocess.run(["git", "-C", str(dst), "checkout", COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(dst), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        raise SystemExit(f"FATAL: {dst} is at {head}, expected {COMMIT}")
    return dst


def fmt(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in v)


def yaw_quat(deg: float) -> tuple[float, float, float, float]:
    h = math.radians(deg) / 2
    return (math.cos(h), 0.0, 0.0, math.sin(h))


def sub(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items() if v is not None})


class Builder:
    """One build: ``build(park, riser)`` returns the MJCF tree; ``meshes`` lists (name, source file,
    file under assets/) of every mesh it uses."""

    def __init__(self, menagerie: Path):
        self.src = Path(menagerie) / SUBDIR
        self.tb = ET.parse(self.src / "tidybot.xml").getroot()
        self.leap = ET.parse(LEAP_MJCF).getroot()
        self.meshes: dict[str, tuple[Path, str]] = {}
        self.tb_mesh = {}
        for m in self.tb.find("asset").findall("mesh"):
            f = m.get("file")
            self.tb_mesh[m.get("name") or Path(f).stem] = f
        self.leap_mesh = {m.get("name"): m.get("file") for m in self.leap.find("asset").findall("mesh")}

    def _mesh(self, name: str, src_file: Path, rel: str) -> str:
        self.meshes[name] = (src_file, rel)
        return name

    def _tb_geoms(self, src_body: ET.Element, dst: ET.Element, *, base: bool) -> None:
        k = {"visual": 0, "collision": 0}
        for g in src_body.findall("geom"):
            kind = "visual" if g.get("class", "").endswith("visual") else "collision"
            f = self.tb_mesh[g.get("mesh")]
            stem = Path(f).stem
            mesh = self._mesh(("tidybot_" if base else "gen3_") + stem, self.src / "assets" / f,
                              ("tidybot/" if base else "gen3/") + Path(f).name)
            attrs = {"name": f"{dst.get('name')}_{kind}_{k[kind]}", "type": "mesh", "mesh": mesh, "class": kind}
            if kind == "visual":
                attrs["material"] = BASE_MATERIALS[g.get("material")] if base else "gen3_material"
            if base:
                attrs["mass"] = "0"
            sub(dst, "geom", **attrs)
            k[kind] += 1

    def _gen3(self, src_body: ET.Element, dst_parent: ET.Element, pos_override=None) -> ET.Element:
        """The Gen3 chain from ``src_body`` down to the bracelet, renamed; returns the bracelet."""
        name = GEN3_BODIES[src_body.get("name")]
        b = sub(dst_parent, "body", name=name, pos=pos_override or src_body.get("pos"), quat=src_body.get("quat"))
        inertial = src_body.find("inertial")
        if inertial is not None:
            b.append(copy.deepcopy(inertial))
        for j in src_body.findall("joint"):
            jn = "gen3_" + j.get("name")
            sub(b, "joint", name=jn, type="hinge", axis=j.get("axis", "0 0 1"), range=j.get("range") or CONTINUOUS,
                armature=f"{GEN3_ARMATURE:g}")
        self._tb_geoms(src_body, b, base=False)
        if name == "gen3_bracelet_link":
            return b
        child = [c for c in src_body.findall("body") if c.get("name") in GEN3_BODIES]
        if len(child) != 1:
            raise SystemExit(f"FATAL: expected one Gen3 child of {src_body.get('name')}, got {len(child)}")
        return self._gen3(child[0], b)

    def build(self, park=PARK, riser: float = RISER, mobile: bool = False) -> ET.Element:
        x, y, yaw = park
        root = ET.Element("mujoco", model=NAME_MOBILE if mobile else NAME)
        sub(root, "compiler", angle="radian", meshdir="assets", autolimits="true", balanceinertia="true")
        sub(root, "option", integrator="implicitfast", impratio="10")
        default = sub(root, "default")
        sub(sub(default, "default", **{"class": "visual"}), "geom", contype="0", conaffinity="0", group="2")
        sub(sub(default, "default", **{"class": "collision"}), "geom", group="3", rgba="0.15 0.55 0.85 0.0")
        asset = sub(root, "asset")
        world = sub(root, "worldbody")
        sub(world, "light", name="top", pos="0 0 2", mode="fixed" if mobile else "trackcom")

        mount = sub(world, "body", name="tidybot_mount")
        parent = mount
        if mobile:
            # one joint per body (the SPACES kinematics, pytorch_kinematics, takes no multi-joint bodies): the x
            # slide, then the y slide, each in a small body of its own, then the base with the yaw hinge
            for jn, axis in zip(BASE_JOINTS[:2], ("1 0 0", "0 1 0")):
                parent = sub(parent, "body", name=f"{jn}_link")
                sub(parent, "inertial", pos="0 0 0", mass="0.01", diaginertia="1e-05 1e-05 1e-05")
                lo, hi = BASE_RANGE[jn]
                sub(parent, "joint", name=jn, type="slide", axis=axis, range=f"{lo:.9g} {hi:.9g}")
        base = sub(parent, "body", name="tidybot_base", pos=fmt((x, y, FLOOR_Z)), quat=fmt(yaw_quat(yaw)))
        if mobile:
            bx, by, bz = BASE_BOX
            sub(base, "inertial", pos=fmt((0, 0, 0.027 + bz / 2)), mass=f"{BASE_MASS:g}",
                diaginertia=fmt((BASE_MASS / 12 * (by ** 2 + bz ** 2), BASE_MASS / 12 * (bx ** 2 + bz ** 2),
                                 BASE_MASS / 12 * (bx ** 2 + by ** 2))))
            lo, hi = BASE_RANGE[BASE_JOINTS[2]]
            sub(base, "joint", name=BASE_JOINTS[2], type="hinge", axis="0 0 1", range=f"{lo:.9g} {hi:.9g}")
        tb_base = next(b for b in self.tb.iter("body") if b.get("name") == "base_link")
        self._tb_geoms(tb_base, base, base=True)
        if riser > 0:
            for kind in ("visual", "collision"):
                extra = {"material": "tidybot_dark_gray"} if kind == "visual" else {}
                sub(base, "geom", name=f"tidybot_base_riser_{kind}", type="cylinder",
                    size=fmt((RISER_RADIUS, riser / 2)), pos=fmt((0, 0, ARM_MOUNT_Z + riser / 2)),
                    mass="0", **{"class": kind}, **extra)
        gen3_src = next(b for b in tb_base.findall("body") if b.get("name") == "gen3/base_link")
        bracelet = self._gen3(gen3_src, base, pos_override=fmt((0, 0, ARM_MOUNT_Z + riser)))

        # The Robotiq's frame on the flange (z out of the flange) is the LEAP's tool0.
        rq = next(b for b in self.tb.iter("body") if b.get("name") == "base" and b.get("childclass") == "2f85")
        tool0 = sub(bracelet, "body", name="gen3_tool0", pos=rq.get("pos"), quat=rq.get("quat"))
        palm = copy.deepcopy(next(b for b in self.leap.iter("body") if b.get("name") == "leaphand_palm_lower"))
        for g in palm.iter("geom"):
            m = g.get("mesh")
            if m:
                self._mesh(m, LEAP_MJCF.parent / "assets" / self.leap_mesh[m], self.leap_mesh[m])
        tool0.append(palm)

        for src, dst in (("black", "tidybot_black"), ("gray", "tidybot_gray"), ("dark_gray", "tidybot_dark_gray")):
            rgba = next(m for m in self.tb.find("asset").findall("material") if m.get("name") == src).get("rgba")
            sub(asset, "material", name=dst, rgba=rgba)
        sub(asset, "material", name="gen3_material", rgba=GEN3_RGBA)
        leap_mat = next(m for m in self.leap.find("asset").findall("material") if m.get("name") == "leaphand_material")
        sub(asset, "material", name="leaphand_material", rgba=leap_mat.get("rgba"))
        for name, (_, rel) in sorted(self.meshes.items()):
            sub(asset, "mesh", name=name, file=rel)
        return root


def xml_string(root: ET.Element, b: Builder) -> str:
    """The tree as an MJCF string with absolute mesh paths (compiles without writing anything; for
    scripts/tidybot_reach.py)."""
    r = copy.deepcopy(root)
    for m in r.find("asset").findall("mesh"):
        m.set("file", str(b.meshes[m.get("name")][0].resolve()))
    return ET.tostring(r, encoding="unicode")


def write(root: ET.Element, b: Builder, out: Path = OUT, park=PARK, riser: float = RISER,
          mobile: bool = False) -> Path:
    name = NAME_MOBILE if mobile else NAME
    dst = out / "assets"
    if dst.is_dir():
        shutil.rmtree(dst)
    for _, (src, rel) in b.meshes.items():
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / rel)
    shutil.copy2(b.src / "LICENSE", dst / "tidybot" / "LICENSE")
    gen3_lic = b.src.parent / "kinova_gen3" / "LICENSE"
    if gen3_lic.is_file():
        shutil.copy2(gen3_lic, dst / "gen3" / "LICENSE")
    ET.indent(root)
    path = out / f"{name}.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=False)
    base_txt = (f"* movable base: planar joints {', '.join(BASE_JOINTS)} under `tidybot_mount` (the world origin; the two "
                f"slides in bodies of their own, `<joint>_link`), "
                f"ranges {', '.join(f'{j} {lo:+.3f}..{hi:+.3f}' for j, (lo, hi) in BASE_RANGE.items())} (m, rad), "
                f"starting at x {park[0]:+.3f} m, y {park[1]:+.3f} m on the floor of the table-less scene "
                f"(z = {FLOOR_Z}), heading {park[2]:.0f} deg; base mass {BASE_MASS:g} kg (Menagerie's), as a box "
                f"inertial; top light fixed\n" if mobile else
                f"* parked base: centre at x {park[0]:+.3f} m, y {park[1]:+.3f} m on the floor of the table-less scene "
                f"(z = {FLOOR_Z}), heading {park[2]:.0f} deg; a static body under `tidybot_mount` at the world origin; "
                f"geometry massless\n")
    (out / "PROVENANCE.md").write_text(
        f"# {name} MJCF provenance\n\nBuilt by `scripts/build_tidybot_leaphand.py` from google-deepmind/mujoco_menagerie "
        f"commit `{COMMIT}`, `{SUBDIR}/tidybot.xml` and its meshes: the TidyBot base (MIT, Stanford IPRL; "
        f"`assets/tidybot/LICENSE`) and the Kinova Gen3 (BSD-3, Kinova; `assets/gen3/LICENSE`, from Menagerie's "
        f"kinova_gen3), with the LEAP Hand of `assets/ur7e_leaphand` (the SPACES model; palm subtree and meshes "
        f"unchanged) in place of the Robotiq 2F-85.\n\n"
        f"{base_txt}"
        f"* arm riser column: {riser * 100:.0f} cm\n"
        f"* Gen3 joints `gen3_joint_1..7`; continuous joints limited to +-2 pi; armature {GEN3_ARMATURE} "
        f"(Menagerie's kinova_gen3)\n"
        f"* LEAP palm on the flange with the UR7e-LEAP's tool0 offset; Robotiq, base and wrist cameras dropped\n")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=None, help="a mujoco_menagerie checkout at COMMIT (default: fetch it)")
    ap.add_argument("--variant", default="both", choices=("parked", "mobile", "both"))
    a = ap.parse_args()
    tmp = None
    if a.src:
        src = Path(a.src)
        head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head != COMMIT:
            raise SystemExit(f"FATAL: {src} is at {head}, expected {COMMIT}")
    else:
        tmp = Path(tempfile.mkdtemp(prefix="menagerie_"))
        src = fetch(tmp / "mujoco_menagerie")
    try:
        import mujoco

        for mobile in {"parked": (False,), "mobile": (True,), "both": (False, True)}[a.variant]:
            b = Builder(src)
            out = OUT_MOBILE if mobile else OUT
            path = write(b.build(mobile=mobile), b, out, mobile=mobile)
            m = mujoco.MjModel.from_xml_path(str(path))
            size = sum(f.stat().st_size for f in (out / "assets").rglob("*") if f.is_file())
            print(f"[build] {path.relative_to(REPO)}: {m.nbody} bodies, {m.njnt} joints, {m.ngeom} geoms, "
                  f"{m.nmesh} meshes, mass {m.body_mass.sum():.2f} kg, {size / 1e6:.1f} MB of meshes")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
