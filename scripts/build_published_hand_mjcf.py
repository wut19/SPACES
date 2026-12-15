#!/usr/bin/env python3
"""Build the official XHand1 hand as an MJCF subtree, from the manufacturer's own model.

WHY A REBUILD RATHER THAN A GRAFT
    Dropping the published meshes onto this repo's hand links was tried four ways and
    cannot be made exact: the published model is a different REVISION of this geometry, so
    the best rigid registration available (full ICP with Kabsch, a mirror branch for the
    left/right flip, untrimmed scoring, seeded from the best axis permutations) settles at
    1.3-2.4 mm RMSE with 4-7 mm worst case, the palm landing ~7 mm out. Parts placed that
    way sit visibly proud of the hand.

    Rebuilding removes the mismatch instead of fitting it. The published geometry, the
    published link frames and the published materials all come from one source and are
    consistent with each other by construction, so there is nothing left to align per part.
    Exactly ONE transform remains to be determined -- where the hand mounts on the wrist --
    and that is a single well-conditioned fit over the whole hand rather than eleven
    ill-conditioned fits over near-symmetric segments.

WHAT THIS DOES
    1. Expands the vendor xacro. ``xacro`` is not installed here and pulling in ROS for one
       file is not worth it, and the file needs very little: one macro, one ``if``, twelve
       ``unless``, two properties and arithmetic of the form ``${direction*0.0123}``. So a
       focused expander evaluates those and nothing else -- it will raise on any construct
       it does not recognise rather than quietly emit a wrong model.
    2. Converts each published glTF part to OBJ, which MuJoCo can read (it cannot read
       glb), recording the part's baseColorFactor so the material survives the conversion.
    3. Emits an MJCF subtree: body hierarchy from the URDF joints, hinge joints with the
       published axes and limits, and one visual geom per part carrying its own material.

    The hand's joint NAMES are preserved, which is what lets the retargeted qpos drive it:
    this repo's aligned trajectories address joints by name, and they are the vendor's
    names with a prefix.
"""
from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

XACRO_NS = "{http://www.ros.org/wiki/xacro}"


# ── a very small xacro expander ──────────────────────────────────────────────
def _evaluate(expr: str, env: dict):
    """Evaluate one ${...} body. Only names from env and arithmetic are allowed."""
    return eval(expr, {"__builtins__": {}}, dict(env))                 # noqa: S307


def substitute(text: str, env: dict) -> str:
    """Replace every ${...} in a string."""
    def repl(m):
        val = _evaluate(m.group(1), env)
        if isinstance(val, float):
            return f"{val:.12g}"
        return str(val)
    return re.sub(r"\$\{([^{}]*)\}", repl, text)


def expand(node: ET.Element, env: dict, out: list) -> None:
    """Expand one element into ``out``, resolving xacro constructs."""
    tag = node.tag
    if tag.startswith(XACRO_NS):
        kind = tag[len(XACRO_NS):]
        if kind == "property":
            name = node.get("name")
            value = node.get("value")
            env[name] = _evaluate(value[2:-1], env) if value.startswith("${") \
                else substitute(value, env)
            return
        if kind in ("if", "unless"):
            cond = bool(_evaluate(node.get("value")[2:-1], env))
            if (kind == "if") == cond:
                for child in node:
                    expand(child, env, out)
            return
        if kind == "macro":
            return                      # defined, not instantiated, by this script
        raise SystemExit(f"FATAL: unsupported xacro construct <xacro:{kind}>; "
                         f"this expander is deliberately narrow")
    el = ET.Element(tag, {k: substitute(v, env) for k, v in node.attrib.items()})
    if node.text and node.text.strip():
        el.text = substitute(node.text, env)
    for child in node:
        sub: list = []
        expand(child, env, sub)
        el.extend(sub)
    out.append(el)


def expand_macro(xacro_path: Path, params: dict) -> list:
    """Expand the single XHand1 macro body with the given parameters."""
    root = ET.parse(xacro_path).getroot()
    macro = root.find(f"{XACRO_NS}macro")
    if macro is None:
        raise SystemExit(f"FATAL: no <xacro:macro> in {xacro_path}")
    env = dict(params)
    for spec in (macro.get("params") or "").split():
        name, _, default = spec.partition(":=")
        if name not in env:
            if not default:
                raise SystemExit(f"FATAL: macro parameter {name!r} has no value")
            env[name] = {"true": True, "false": False}.get(default, default)
    out: list = []
    for child in macro:
        expand(child, env, out)
    return out


# ── URDF pieces ──────────────────────────────────────────────────────────────
def rpy_to_quat(rpy) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = (np.cos(r / 2), np.sin(r / 2), np.cos(p / 2),
                              np.sin(p / 2), np.cos(y / 2), np.sin(y / 2))
    return np.array([cr * cp * cy + sr * sp * sy,
                     sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy])


def parse_origin(el) -> tuple:
    if el is None:
        return np.zeros(3), np.array([1.0, 0, 0, 0])
    xyz = np.array([float(v) for v in (el.get("xyz") or "0 0 0").split()])
    rpy = [float(v) for v in (el.get("rpy") or "0 0 0").split()]
    return xyz, rpy_to_quat(rpy)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xacro", required=True)
    ap.add_argument("--glb_dir", required=True)
    ap.add_argument("--out_mesh_dir", required=True)
    ap.add_argument("--out_mjcf", required=True)
    ap.add_argument("--name", default="xhand_right_hand",
                    help="link/joint prefix; must match the names the aligned qpos uses")
    ap.add_argument("--direction", type=float, default=-1.0,
                    help="-1 builds the right hand from the published left one")
    a = ap.parse_args()

    import trimesh

    elements = expand_macro(Path(a.xacro), {
        "name": a.name, "direction": a.direction,
        "use_flange": False, "fixed_joints": False,
    })
    links = {e.get("name"): e for e in elements if e.tag == "link"}
    joints = [e for e in elements if e.tag == "joint"]
    print(f"expanded: {len(links)} links, {len(joints)} joints")

    # meshes: glb -> obj, keeping each part's published colour
    out_mesh = Path(a.out_mesh_dir)
    out_mesh.mkdir(parents=True, exist_ok=True)
    mesh_colour: dict[str, str] = {}
    mesh_file: dict[str, str] = {}
    for link_name, link in links.items():
        for vis in link.findall("visual"):
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is None:
                continue
            src = Path(mesh_el.get("filename")).name
            scale = [float(v) for v in (mesh_el.get("scale") or "1 1 1").split()]
            key = f"{Path(src).stem}_{'m' if np.prod(scale) < 0 else 'p'}"
            if key not in mesh_file:
                scene = trimesh.load(Path(a.glb_dir) / src, process=False)
                geoms = list(scene.geometry.values()) if hasattr(scene, "geometry") else [scene]
                cols, weights = [], []
                for g in geoms:
                    mat = getattr(getattr(g, "visual", None), "material", None)
                    base = getattr(mat, "baseColorFactor", None) if mat is not None else None
                    if base is None:
                        continue
                    arr = np.asarray(base)
                    # uint8 RGBA: a black body is [1,1,1,255], so scale on the dtype
                    c = arr[:3].astype(float) / 255.0 \
                        if np.issubdtype(arr.dtype, np.integer) or arr.max() > 1.5 \
                        else arr[:3].astype(float)
                    cols.append(c)
                    weights.append(max(1, len(getattr(g, "faces", []))))
                mesh = trimesh.util.concatenate(geoms)
                mesh.apply_scale(scale)
                if np.prod(scale) < 0:
                    mesh.invert()                     # a mirror flips winding
                dst = out_mesh / f"{key}.obj"
                mesh.export(dst)
                mesh_file[key] = dst.name
                if cols:
                    w = np.asarray(weights, float)
                    c = (np.asarray(cols) * w[:, None]).sum(0) / w.sum()
                    mesh_colour[key] = f"{c[0]:.4f} {c[1]:.4f} {c[2]:.4f} 1"
                else:
                    mesh_colour[key] = "0.5 0.5 0.5 1"
            vis.set("_mesh_key", key)

    # build the MJCF body tree
    children: dict[str, list] = {}
    parent_of: dict[str, str] = {}
    for j in joints:
        p = j.find("parent").get("link")
        c = j.find("child").get("link")
        children.setdefault(p, []).append((c, j))
        parent_of[c] = p
    roots = [n for n in links if n not in parent_of]
    if len(roots) != 1:
        raise SystemExit(f"FATAL: expected one root link, found {roots}")

    asset = ET.Element("asset")
    for key, fn in sorted(mesh_file.items()):
        ET.SubElement(asset, "mesh", {"name": f"xh_{key}", "file": fn})
    mats: dict[str, str] = {}
    for key, rgba in sorted(mesh_colour.items()):
        if rgba not in mats:
            name = f"xh_mat_{len(mats)}"
            mats[rgba] = name
            ET.SubElement(asset, "material", {"name": name, "rgba": rgba,
                                              "specular": "0.4", "shininess": "0.5"})

    def build(link_name: str, joint) -> ET.Element:
        attrs = {"name": link_name}
        if joint is not None:
            xyz, quat = parse_origin(joint.find("origin"))
            attrs["pos"] = " ".join(f"{v:.9g}" for v in xyz)
            if not np.allclose(quat, [1, 0, 0, 0]):
                attrs["quat"] = " ".join(f"{v:.9g}" for v in quat)
        body = ET.Element("body", attrs)
        if joint is not None and joint.get("type") in ("revolute", "continuous"):
            axis_el = joint.find("axis")
            axis = axis_el.get("xyz") if axis_el is not None else "0 0 1"
            jattrs = {"name": joint.get("name"), "type": "hinge", "axis": axis}
            # No range. This subtree exists only to be rendered, and the values driving it
            # are this repo's qpos mapped through a solved offset, which can legitimately
            # fall outside the published limits -- MuJoCo would clamp them silently and
            # render a pose that is not the one the action describes.
            jattrs["limited"] = "false"
            ET.SubElement(body, "joint", jattrs)
        for vis in links[link_name].findall("visual"):
            key = vis.get("_mesh_key")
            if key is None:
                continue
            xyz, quat = parse_origin(vis.find("origin"))
            g = {"type": "mesh", "mesh": f"xh_{key}",
                 "material": mats[mesh_colour[key]], "contype": "0", "conaffinity": "0",
                 "group": "2", "name": f"{link_name}_pubvis"}
            if not np.allclose(xyz, 0):
                g["pos"] = " ".join(f"{v:.9g}" for v in xyz)
            if not np.allclose(quat, [1, 0, 0, 0]):
                g["quat"] = " ".join(f"{v:.9g}" for v in quat)
            ET.SubElement(body, "geom", g)
        for child_name, cj in children.get(link_name, []):
            body.append(build(child_name, cj))
        return body

    root_body = build(roots[0], None)
    out = ET.Element("mujoco", {"model": f"{a.name}_published"})
    # meshdir, or MuJoCo resolves the mesh files against the process cwd and fails
    ET.SubElement(out, "compiler", {"angle": "radian",
                                    "meshdir": Path(a.out_mesh_dir).name,
                                    "autolimits": "true"})
    out.append(asset)
    wb = ET.SubElement(out, "worldbody")
    wb.append(root_body)
    ET.ElementTree(out).write(a.out_mjcf, encoding="utf-8", xml_declaration=True)
    print(f"wrote {a.out_mjcf}")
    print(f"  root link : {roots[0]}")
    print(f"  meshes    : {len(mesh_file)} -> {out_mesh}")
    print(f"  materials : {len(mats)} ({', '.join(sorted(mats))})")
    hinges = [j.get('name') for j in joints if j.get('type') in ('revolute', 'continuous')]
    print(f"  hinges    : {len(hinges)}")
    print(f"              {', '.join(hinges[:6])}{' ...' if len(hinges) > 6 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
