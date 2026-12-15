#!/usr/bin/env python3
"""Derive each link's colour from the MANUFACTURER's own published model.

WHY NOT FROM THE CAPTURE
    An earlier version of this read the colours out of the RoboGS semantic Gaussian cloud.
    That is methodologically wrong for this purpose: the whole point of the simulation
    render is to be an ALTERNATIVE to the RoboGS render, so borrowing RoboGS's measured
    appearance would smuggle the thing under test into the thing testing it. It was also
    simply inaccurate -- a splat's degree-0 SH median has the capture's lighting baked in
    and washes out, reporting the XHand's black palm as mid-grey 0.504.

SOURCE
    XHand1: fiveages-sim/robot-descriptions-common, dexhands/xhand1_description/meshes,
    Apache-2.0, stated by its README to be derived from the official
    ``XHAND1_URDF_ver 1.3``. Its meshes are glTF binaries, so each part carries its own
    PBR material, and the parts are named exactly like the links
    (index_rota1, thumb_bend, hand_link, ...).

    Read out, the manufacturer's scheme is unambiguous: every structural body is black
    (baseColorFactor 0.004) and every back cover is white (0.871) --
    hand_link/index_bend/index_rota1/index_rota2/mid_link1/thumb_bend/thumb_rota1/thumb_rota2
    black, hand_back/index_rotaback1/index_rotaback2/thumb_rotaback1/thumb_rotaback2 white.

    Note for anyone comparing against product photography: the white covers are separate
    links in the official model and are NOT present in this repo's hand meshes -- measured
    by face count, ours match the black bodies alone (e.g. index_rota_link2 7,910 faces
    against the body's 6,372, not body+back's 11,704). So a faithful render of the geometry
    we have is a black hand, and it will read darker than a photo of the real product.

USAGE
    python scripts/extract_glb_link_colours.py --glb_dir /tmp/xh_glb \\
        --out assets/ur7e_xhand/data/config/ur7e_xhand_web_colours.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SOURCE = {
    "repo": "https://github.com/fiveages-sim/robot-descriptions-common",
    "path": "dexhands/xhand1_description/meshes",
    "license": "Apache-2.0",
    "upstream": "official XHAND1_URDF_ver 1.3 (per package README)",
}

# Which published part each of this repo's links corresponds to. The fingers are the same
# moulding in the official model -- it ships index_rota1/2 and mid_link1 only, and the
# xacro reuses them for middle, ring and little -- so those links take the index part's
# colour. Tips are the distal end of the same black body. The white *_rotaback covers have
# no counterpart here (see the module docstring) and so appear in no mapping.
LINK_TO_PART = {
    "xhand_right_hand_link":              "hand_link.glb",
    "xhand_right_hand_thumb_bend_link":   "thumb_bend.glb",
    "xhand_right_hand_thumb_rota_link1":  "thumb_rota1.glb",
    "xhand_right_hand_thumb_rota_link2":  "thumb_rota2.glb",
    "xhand_right_hand_thumb_rota_tip":    "thumb_rota2.glb",
    "xhand_right_hand_index_bend_link":   "index_bend.glb",
    "xhand_right_hand_index_rota_link1":  "index_rota1.glb",
    "xhand_right_hand_index_rota_link2":  "index_rota2.glb",
    "xhand_right_hand_index_rota_tip":    "index_rota2.glb",
    "xhand_right_hand_mid_link1":         "mid_link1.glb",
    "xhand_right_hand_mid_link2":         "index_rota2.glb",
    "xhand_right_hand_mid_tip":           "index_rota2.glb",
    "xhand_right_hand_ring_link1":        "mid_link1.glb",
    "xhand_right_hand_ring_link2":        "index_rota2.glb",
    "xhand_right_hand_ring_tip":          "index_rota2.glb",
    "xhand_right_hand_pinky_link1":       "mid_link1.glb",
    "xhand_right_hand_pinky_link2":       "index_rota2.glb",
    "xhand_right_hand_pinky_tip":         "index_rota2.glb",
    "xhand_right_hand_ee_link":           "hand_back.glb",
}


def part_colour(path: Path) -> np.ndarray | None:
    """Face-weighted baseColorFactor of a glTF part, in linear 0-1 RGB."""
    import trimesh

    scene = trimesh.load(path, process=False)
    geoms = scene.geometry.values() if hasattr(scene, "geometry") else [scene]
    cols, weights = [], []
    for g in geoms:
        mat = getattr(getattr(g, "visual", None), "material", None)
        if mat is None:
            continue
        base = getattr(mat, "baseColorFactor", None)
        if base is None:
            base = getattr(mat, "main_color", None)
        if base is None:
            continue
        arr = np.asarray(base)
        # glTF baseColorFactor comes back from trimesh as uint8 RGBA, so a black body is
        # [1, 1, 1, 255] -- which looks like WHITE if the alpha is sliced off before the
        # 0-255 test. Decide on the dtype (and on the full vector), not on RGB alone.
        if np.issubdtype(arr.dtype, np.integer) or float(arr.max()) > 1.5:
            c = arr[:3].astype(float) / 255.0
        else:
            c = arr[:3].astype(float)
        cols.append(c)
        weights.append(max(1, len(getattr(g, "faces", []))))
    if not cols:
        return None
    w = np.asarray(weights, dtype=float)
    return (np.asarray(cols) * w[:, None]).sum(0) / w.sum()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glb_dir", required=True, help="directory holding the published .glb parts")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    glb_dir = Path(a.glb_dir)
    cache: dict[str, np.ndarray] = {}
    links: dict[str, dict] = {}
    missing: list[str] = []
    print(f"{'link':<38} {'part':<22} rgb")
    for link, part in LINK_TO_PART.items():
        if part not in cache:
            p = glb_dir / part
            if not p.is_file():
                missing.append(part)
                continue
            col = part_colour(p)
            if col is None:
                missing.append(part)
                continue
            cache[part] = col
        c = cache[part]
        links[link] = {"rgba": f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} 1", "part": part}
        print(f"{link:<38} {part:<22} {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}")

    if missing:
        raise SystemExit(f"FATAL: parts not readable in {glb_dir}: {sorted(set(missing))}")
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({
        "source": SOURCE,
        "note": ("face-weighted glTF baseColorFactor per published part; the official white "
                 "*_rotaback covers are separate links absent from this repo's meshes, so a "
                 "faithful render of our geometry is darker than product photography"),
        "links": links,
    }, indent=2) + "\n")
    print(f"\nwrote {dst} ({len(links)} links)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
