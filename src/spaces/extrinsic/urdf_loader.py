"""
Minimal URDF parser → kinematic tree + sampled surface points per link.

Supported URDF subset:

* ``<link><visual><geometry>`` with:
    - ``<mesh filename=...>`` (STL / OBJ / DAE / GLB) — loaded via trimesh
    - ``<box size="x y z"/>``                       — primitive
    - ``<cylinder radius="r" length="l"/>``         — primitive
    - ``<sphere radius="r"/>``                       — primitive
* ``<joint type="revolute|continuous|prismatic|fixed">`` with ``<origin>``,
  ``<axis>``, ``<parent>``, ``<child>``, ``<limit>``, optional ``<mimic>``.

For each link with a visual geometry we sample a uniform point cloud (via
``trimesh.sample.sample_surface``). The kinematic tree is exposed as a
list of joints in topological order, plus per-link parent indices and
``T_link_in_parent`` static transforms (the joint origin) — actuated
joints contribute an additional rotation/translation parameterised by
the joint value at FK time.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import trimesh


# ------------------------------------------------------------------
# Data classes
# ------------------------------------------------------------------

@dataclass
class JointSpec:
    name: str
    type: str                   # "revolute" | "continuous" | "prismatic" | "fixed"
    parent_link: str
    child_link: str
    origin_xyz: np.ndarray      # (3,) translation
    origin_rpy: np.ndarray      # (3,) RPY rotation (radians)
    axis: np.ndarray            # (3,) axis in joint frame (unit)
    lower: Optional[float] = None
    upper: Optional[float] = None

    # URDF <mimic> tag — joint's value follows
    #   q_self = multiplier * q[mimic_joint] + offset
    # If mimic_joint is set, the joint should NOT consume its own column
    # in the user-supplied joint vector.
    mimic_joint: Optional[str] = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0

    @property
    def is_fixed(self) -> bool:
        return self.type == "fixed"

    @property
    def is_mimicked(self) -> bool:
        return self.mimic_joint is not None


@dataclass
class LinkSpec:
    name: str
    # One of:
    #   geom_kind = "mesh"     → mesh_file populated
    #   geom_kind = "box"      → primitive_size = (sx, sy, sz)
    #   geom_kind = "cylinder" → primitive_size = (radius, length, 0)
    #   geom_kind = "sphere"   → primitive_size = (radius, 0, 0)
    #   geom_kind = None       → no visual (link is invisible / inertia-only)
    geom_kind: Optional[str] = None
    mesh_file: Optional[str] = None            # absolute path (mesh only)
    mesh_scale: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float32))
    mesh_origin_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    mesh_origin_rpy: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    primitive_size: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))


@dataclass
class URDFModel:
    name: str
    root_link: str
    links: dict[str, LinkSpec]
    joints: list[JointSpec]            # in tree order, root → leaves

    # Sampled per-link surface points in *link-local* frame.
    # ``link_points[link_name] = (P, 3)`` float32.
    link_points: dict[str, np.ndarray] = field(default_factory=dict)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _parse_vec3(s: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if s is None:
        return np.asarray(default, dtype=np.float32)
    return np.asarray([float(x) for x in s.split()], dtype=np.float32)


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """URDF RPY = roll(x) → pitch(y) → yaw(z), intrinsic, applied as Rz @ Ry @ Rx."""
    r, p, y = (float(rpy[0]), float(rpy[1]), float(rpy[2]))
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float32)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float32)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def origin_to_matrix(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    """4×4 SE(3) from a URDF ``<origin xyz='..' rpy='..'/>``."""
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = _rpy_to_matrix(rpy)
    T[:3, 3] = xyz
    return T


def _resolve_mesh_path(filename: str, urdf_dir: str,
                       extra_search_dirs: list[str] | None = None) -> Optional[str]:
    """Resolve a URDF ``mesh filename`` (often relative or ``package://``)."""
    if filename.startswith("package://"):
        # Strip 'package://<name>/' and search relative to urdf_dir and parents.
        stripped = filename[len("package://"):].split("/", 1)[1]
        candidates = [
            os.path.join(urdf_dir, stripped),
            os.path.join(os.path.dirname(urdf_dir), stripped),
        ]
    elif filename.startswith("file://"):
        candidates = [filename[len("file://"):]]
    elif os.path.isabs(filename):
        candidates = [filename]
    else:
        candidates = [os.path.join(urdf_dir, filename)]

    if extra_search_dirs:
        candidates.extend(os.path.join(d, filename) for d in extra_search_dirs)

    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


# ------------------------------------------------------------------
# Parsing
# ------------------------------------------------------------------

def parse_urdf(urdf_path: str,
               mesh_search_dirs: list[str] | None = None) -> URDFModel:
    """Parse a URDF XML into a :class:`URDFModel` (no mesh loading yet)."""
    urdf_dir = os.path.dirname(os.path.abspath(urdf_path))

    tree = ET.parse(urdf_path)
    root = tree.getroot()
    if root.tag != "robot":
        raise ValueError(f"URDF root tag must be 'robot', got {root.tag!r}")

    robot_name = root.attrib.get("name", "robot")

    # ── Links ──
    links: dict[str, LinkSpec] = {}
    for link in root.findall("link"):
        name = link.attrib["name"]
        spec = LinkSpec(name=name)
        # Pick the *first* visual; multi-visual links share the same origin.
        visual = link.find("visual")
        if visual is not None:
            geom = visual.find("geometry")
            origin = visual.find("origin")
            if origin is not None:
                spec.mesh_origin_xyz = _parse_vec3(
                    origin.attrib.get("xyz"), (0.0, 0.0, 0.0),
                )
                spec.mesh_origin_rpy = _parse_vec3(
                    origin.attrib.get("rpy"), (0.0, 0.0, 0.0),
                )
            if geom is not None:
                mesh = geom.find("mesh")
                box = geom.find("box")
                cyl = geom.find("cylinder")
                sph = geom.find("sphere")

                if mesh is not None and "filename" in mesh.attrib:
                    resolved = _resolve_mesh_path(
                        mesh.attrib["filename"], urdf_dir, mesh_search_dirs,
                    )
                    if resolved is not None:
                        spec.geom_kind = "mesh"
                        spec.mesh_file = resolved
                        spec.mesh_scale = _parse_vec3(
                            mesh.attrib.get("scale"), (1.0, 1.0, 1.0),
                        )
                elif box is not None and "size" in box.attrib:
                    spec.geom_kind = "box"
                    spec.primitive_size = _parse_vec3(
                        box.attrib["size"], (0.0, 0.0, 0.0),
                    )
                elif cyl is not None:
                    spec.geom_kind = "cylinder"
                    spec.primitive_size = np.asarray([
                        float(cyl.attrib.get("radius", 0.0)),
                        float(cyl.attrib.get("length", 0.0)),
                        0.0,
                    ], dtype=np.float32)
                elif sph is not None:
                    spec.geom_kind = "sphere"
                    spec.primitive_size = np.asarray([
                        float(sph.attrib.get("radius", 0.0)), 0.0, 0.0,
                    ], dtype=np.float32)
        links[name] = spec

    # ── Joints ──
    joints_raw: list[JointSpec] = []
    for joint in root.findall("joint"):
        name = joint.attrib["name"]
        jtype = joint.attrib["type"]
        parent = joint.find("parent").attrib["link"]
        child = joint.find("child").attrib["link"]
        origin = joint.find("origin")
        if origin is not None:
            xyz = _parse_vec3(origin.attrib.get("xyz"), (0.0, 0.0, 0.0))
            rpy = _parse_vec3(origin.attrib.get("rpy"), (0.0, 0.0, 0.0))
        else:
            xyz = np.zeros(3, dtype=np.float32)
            rpy = np.zeros(3, dtype=np.float32)
        axis_elt = joint.find("axis")
        if axis_elt is not None:
            axis = _parse_vec3(axis_elt.attrib.get("xyz"), (1.0, 0.0, 0.0))
            n = float(np.linalg.norm(axis))
            if n > 0:
                axis = axis / n
        else:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        limit = joint.find("limit")
        lower = float(limit.attrib["lower"]) if limit is not None and "lower" in limit.attrib else None
        upper = float(limit.attrib["upper"]) if limit is not None and "upper" in limit.attrib else None

        # <mimic joint="..." multiplier="..." offset="..."/> — captures
        # passive joints (e.g. Robotiq 2F-85 parallelogram linkage).
        mimic = joint.find("mimic")
        if mimic is not None:
            mim_joint = mimic.attrib["joint"]
            mim_mult = float(mimic.attrib.get("multiplier", 1.0))
            mim_off = float(mimic.attrib.get("offset", 0.0))
        else:
            mim_joint, mim_mult, mim_off = None, 1.0, 0.0

        joints_raw.append(JointSpec(
            name=name, type=jtype, parent_link=parent, child_link=child,
            origin_xyz=xyz, origin_rpy=rpy, axis=axis, lower=lower, upper=upper,
            mimic_joint=mim_joint, mimic_multiplier=mim_mult, mimic_offset=mim_off,
        ))

    # ── Identify root link & topological-sort joints ──
    child_links = {j.child_link for j in joints_raw}
    root_links = [name for name in links if name not in child_links]
    if not root_links:
        raise ValueError("URDF has no root link (cycle?)")
    if len(root_links) > 1:
        print(f"[urdf_loader] WARNING: multiple root links {root_links}; using {root_links[0]!r}")
    root_link = root_links[0]

    ordered: list[JointSpec] = []
    visited_links = {root_link}
    remaining = list(joints_raw)
    while remaining:
        progress = False
        leftovers = []
        for j in remaining:
            if j.parent_link in visited_links:
                ordered.append(j)
                visited_links.add(j.child_link)
                progress = True
            else:
                leftovers.append(j)
        if not progress:
            raise ValueError(
                f"URDF disconnected: cannot reach links "
                f"{[j.child_link for j in leftovers]} from root {root_link!r}"
            )
        remaining = leftovers

    return URDFModel(
        name=robot_name,
        root_link=root_link,
        links=links,
        joints=ordered,
    )


# ------------------------------------------------------------------
# Mesh point sampling
# ------------------------------------------------------------------

def _build_primitive_mesh(kind: str, size: np.ndarray) -> trimesh.Trimesh | None:
    """Construct a trimesh primitive matching a URDF visual."""
    if kind == "box":
        sx, sy, sz = (float(v) for v in size)
        if sx <= 0 or sy <= 0 or sz <= 0:
            return None
        return trimesh.creation.box(extents=(sx, sy, sz))
    if kind == "cylinder":
        r, h = float(size[0]), float(size[1])
        if r <= 0 or h <= 0:
            return None
        return trimesh.creation.cylinder(radius=r, height=h)
    if kind == "sphere":
        r = float(size[0])
        if r <= 0:
            return None
        return trimesh.creation.icosphere(subdivisions=2, radius=r)
    return None


def sample_link_points(model: URDFModel, *,
                       n_points_per_link: int = 2000,
                       seed: int = 0,
                       verbose: bool = True) -> URDFModel:
    """Populate ``model.link_points`` with uniform surface samples.

    Handles ``<mesh>``, ``<box>``, ``<cylinder>``, and ``<sphere>``
    geometries. Points are stored in the link's **own** frame (with the
    ``<visual><origin>`` transform already baked in), so downstream FK
    only needs the link's world transform.
    """
    rng = np.random.default_rng(seed)
    for name, link in model.links.items():
        mesh: trimesh.Trimesh | None = None
        src_label = ""

        if link.geom_kind == "mesh" and link.mesh_file is not None:
            try:
                mesh = trimesh.load(link.mesh_file, force="mesh", process=False)
                src_label = os.path.basename(link.mesh_file)
            except Exception as e:
                print(f"[urdf_loader] WARNING: failed to load mesh "
                      f"{link.mesh_file}: {e}")
                continue
        elif link.geom_kind in ("box", "cylinder", "sphere"):
            mesh = _build_primitive_mesh(link.geom_kind, link.primitive_size)
            src_label = f"<{link.geom_kind} {link.primitive_size.tolist()}>"
        else:
            continue

        if mesh is None or mesh.is_empty or mesh.area <= 0.0:
            continue

        local_seed = int(rng.integers(0, 2**31 - 1))
        try:
            pts, _ = trimesh.sample.sample_surface(
                mesh, count=n_points_per_link, seed=local_seed,
            )
        except TypeError:
            np.random.seed(local_seed)
            pts, _ = trimesh.sample.sample_surface(mesh, count=n_points_per_link)
        pts = np.asarray(pts, dtype=np.float32)
        if link.geom_kind == "mesh":
            pts = pts * link.mesh_scale[None]
        # Apply <visual><origin> so points end up in the *link* frame.
        T_visual = origin_to_matrix(link.mesh_origin_xyz, link.mesh_origin_rpy)
        pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float32)], axis=1)
        pts = (pts_h @ T_visual.T)[:, :3].astype(np.float32)
        model.link_points[name] = pts
        if verbose:
            print(f"  · {name:40s}  ({pts.shape[0]} pts)  ← {src_label}")

    return model


def summarize(model: URDFModel) -> str:
    n_actuated = sum(1 for j in model.joints if not j.is_fixed)
    n_with_geom = sum(1 for L in model.links.values() if L.geom_kind is not None)
    n_pts = sum(p.shape[0] for p in model.link_points.values())
    return (
        f"URDF '{model.name}'\n"
        f"  links            : {len(model.links)} (with visual geom: {n_with_geom})\n"
        f"  joints           : {len(model.joints)} (actuated: {n_actuated})\n"
        f"  root link        : {model.root_link}\n"
        f"  sampled points   : {n_pts} total (point mode only)"
    )
