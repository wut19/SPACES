#!/usr/bin/env python3
"""Split this repo's hand meshes into the published body and back-cover regions.

WHY NOT GRAFT THE PUBLISHED MESHES IN
    The manufacturer's model (fiveages-sim/robot-descriptions-common,
    dexhands/xhand1_description, Apache-2.0, from the official XHAND1_URDF_ver 1.3) splits
    every finger segment into a BLACK structural body and a WHITE back cover. Importing
    those parts directly was tried and abandoned: they are a different revision of the
    geometry here -- a different tessellation and a slightly different shape, best-fit
    residuals 1.8-2.5 mm RMSE with worst-case 5-10 mm -- so welded onto our link frames they
    sit visibly proud of the hand. Rendered, the grafted parts disagreed with our own hand
    silhouette at IoU 0.59-0.76 with the centroid off by up to 11 px: geometry floating.

WHAT THIS DOES INSTEAD
    It keeps OUR geometry and takes only the COLOURS from the published model. Our hand
    meshes already contain the cover geometry for the proximal segments (by face count,
    right_hand_index_rota_link1.STL matches the published body plus cover), they are simply
    one mesh per link, so a renderer can only paint them one colour. Here each face of our
    own mesh is labelled body or cover by which published part it lies closer to, and the
    two face sets are written as separate meshes.

    Nothing can float: every triangle written is a triangle of the input mesh, at its
    original coordinates. A misfit of the reference can only mislabel faces near the
    body/cover seam, which costs a slightly ragged colour boundary -- not displaced parts.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

BODY_RGBA = "0.004 0.004 0.004 1"      # published baseColorFactor 1/255
COVER_RGBA = "0.871 0.871 0.871 1"     # published baseColorFactor 222/255

# (our link, our mesh, published body, published cover, published fixed-joint offset)
PARTS = [
    ("xhand_right_hand_link",             "right_hand_link.STL",
     "hand_link_right.glb", "hand_back.glb",       (0.0, 0.0, 0.065)),
    ("xhand_right_hand_thumb_rota_link1", "right_hand_thumb_rota_link1.STL",
     "thumb_rota1.glb", "thumb_rotaback1.glb", (0.0, -0.0553000000000004, 0.0)),
    ("xhand_right_hand_thumb_rota_link2", "right_hand_thumb_rota_link2.STL",
     "thumb_rota2.glb", "thumb_rotaback2.glb", (0.0, -0.0499881470979494, 0.0)),
    ("xhand_right_hand_index_rota_link1", "right_hand_index_rota_link1.STL",
     "index_rota1.glb", "index_rotaback1.glb", (0.0, 0.0, 0.0558)),
    ("xhand_right_hand_index_rota_link2", "right_hand_index_rota_link2.STL",
     "index_rota2.glb", "index_rotaback2.glb", (0.0, 0.0, 0.0422482924089404)),
    ("xhand_right_hand_mid_link1",        "right_hand_mid_link1.STL",
     "mid_link1.glb",   "index_rotaback1.glb", (0.0, 0.0, 0.0557999999999999)),
    ("xhand_right_hand_mid_link2",        "right_hand_mid_link2.STL",
     "index_rota2.glb", "index_rotaback2.glb", (0.0, 0.0, 0.0422482924089405)),
    ("xhand_right_hand_ring_link1",       "right_hand_ring_link1.STL",
     "mid_link1.glb",   "index_rotaback1.glb", (0.0, 0.0, 0.0557999999999999)),
    ("xhand_right_hand_ring_link2",       "right_hand_ring_link2.STL",
     "index_rota2.glb", "index_rotaback2.glb", (0.0, 0.0, 0.0422482924089406)),
    ("xhand_right_hand_pinky_link1",      "right_hand_pinky_link1.STL",
     "mid_link1.glb",   "index_rotaback1.glb", (0.0, 0.0, 0.0558)),
    ("xhand_right_hand_pinky_link2",      "right_hand_pinky_link2.STL",
     "index_rota2.glb", "index_rotaback2.glb", (0.0, 0.0, 0.042248)),
]


def load(path: Path):
    import trimesh

    o = trimesh.load(path, process=False)
    if hasattr(o, "geometry"):
        return trimesh.util.concatenate(list(o.geometry.values()))
    return o


def signed_permutations() -> list:
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for row, col in enumerate(perm):
                M[row, col] = signs[row]
            out.append(M)
    return out


def fit(src: np.ndarray, dst: np.ndarray, sample: int = 4000) -> tuple:
    """Best signed-permutation rotation + nearest-neighbour translation, src -> dst."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    s = src[rng.choice(len(src), min(sample, len(src)), replace=False)]
    d = dst[rng.choice(len(dst), min(sample, len(dst)), replace=False)]
    tree = cKDTree(d)
    best = (None, None, np.inf)
    for M in signed_permutations():
        rot = s @ M.T
        t = d.mean(0) - rot.mean(0)
        for _ in range(15):
            dist, idx = tree.query(rot + t, k=1)
            t = t + (d[idx] - (rot + t)).mean(0)
        dist, _ = tree.query(rot + t, k=1)
        err = float(np.sqrt((dist ** 2).mean()))
        if err < best[2]:
            best = (M, t, err)
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glb_dir", required=True)
    ap.add_argument("--mesh_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--min_cover_frac", type=float, default=0.05,
                    help="below this share of faces, treat the link as having no cover")
    a = ap.parse_args()

    from scipy.spatial import cKDTree

    glb_dir, mesh_dir, out_dir = Path(a.glb_dir), Path(a.mesh_dir), Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    print(f"{'link':<36} {'fit rmse':>9} {'cover share':>12}  status")
    for link, ours, body_glb, cover_glb, offset in PARTS:
        our_path = mesh_dir / ours
        if not our_path.is_file():
            print(f"{link:<36} {'-':>9} {'-':>12}  mesh missing")
            continue
        mesh = load(our_path)
        body = load(glb_dir / body_glb)
        cover = load(glb_dir / cover_glb)

        M, t, rmse = fit(np.asarray(body.vertices), np.asarray(mesh.vertices))
        bv = np.asarray(body.vertices) @ M.T + t
        cv = (np.asarray(cover.vertices) + np.asarray(offset)) @ M.T + t

        # label by which published part each of OUR faces sits closer to
        cen = np.asarray(mesh.triangles).mean(axis=1)
        db, _ = cKDTree(bv).query(cen, k=1)
        dc, _ = cKDTree(cv).query(cen, k=1)
        is_cover = dc < db
        frac = float(is_cover.mean())

        if frac < a.min_cover_frac:
            print(f"{link:<36} {rmse:9.5f} {frac:11.1%}  no cover in our mesh -> all body")
            manifest[link] = {"parts": [{"mesh": None, "rgba": BODY_RGBA, "role": "body"}],
                              "fit_rmse_m": round(rmse, 6), "cover_face_share": frac,
                              "note": "our mesh carries no cover geometry; rendered all body"}
            continue

        parts = []
        for role, sel, rgba in (("body", ~is_cover, BODY_RGBA), ("cover", is_cover, COVER_RGBA)):
            sub = mesh.submesh([np.nonzero(sel)[0]], append=True)
            dst = out_dir / f"{link}_{role}.stl"
            sub.export(dst)
            parts.append({"mesh": dst.name, "rgba": rgba, "role": role,
                          "faces": int(sel.sum())})
        manifest[link] = {"parts": parts, "fit_rmse_m": round(rmse, 6),
                          "cover_face_share": round(frac, 4)}
        print(f"{link:<36} {rmse:9.5f} {frac:11.1%}  split {len(mesh.faces)} faces")

    if not manifest:
        raise SystemExit("FATAL: nothing split; manifest not written")
    Path(a.manifest).write_text(json.dumps({
        "source": {
            "repo": "https://github.com/fiveages-sim/robot-descriptions-common",
            "path": "dexhands/xhand1_description/meshes",
            "license": "Apache-2.0",
            "upstream": "official XHAND1_URDF_ver 1.3 (per package README)",
        },
        "note": ("OUR mesh faces, split by which published part they lie closer to, so the "
                 "published colours apply without importing published geometry; every "
                 "triangle keeps its original coordinates"),
        "links": manifest,
    }, indent=2) + "\n")
    print(f"\n{len(manifest)} link(s) -> {a.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
