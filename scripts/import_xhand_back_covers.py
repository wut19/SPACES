#!/usr/bin/env python3
"""Import the manufacturer's white back-cover parts into this repo's hand frame.

WHY
    The published XHand1 model (fiveages-sim/robot-descriptions-common,
    dexhands/xhand1_description, Apache-2.0, derived from the official XHAND1_URDF_ver 1.3)
    splits every finger segment into a black structural body and a WHITE back cover --
    index_rota2.glb (baseColorFactor 1/255) plus index_rotaback2.glb (222/255). This repo's
    hand meshes are the black bodies only, which is why a faithful render of them is a black
    hand that reads darker than product photography. The covers are a large part of what
    the real hand looks like, so they are imported here.

WHY THIS IS EXACT RATHER THAN APPROXIMATE
    Every cover hangs off its segment by a joint of ``type="fixed"`` with ``rpy="0 0 0"`` --
    a pure translation, e.g. ``index_back_joint2`` at ``xyz="0 0 0.04224829"`` on
    ``hand_index_rota_link2``. So a cover can be welded to the same MuJoCo body as its
    segment with no coupled motion and no linkage to approximate. (Had those joints been
    revolute, as a four-bar back cover might plausibly be, this would not be safe.)

THE FRAME PROBLEM
    The published parts are not in this repo's link frames: measured on
    index_rota_link2, our z extent matches their y extent, and the right hand is the
    published left hand scaled by (1, -1, 1). Rather than trust a hand-derived convention,
    the transform is SOLVED per part: for each segment we search the 48 signed axis
    permutations (mirrors included, which is how the left/right flip is absorbed) plus a
    centroid translation, and keep the one that best maps the published body onto ours. A
    fit that does not get within --tol is refused rather than written, because a silently
    misplaced cover would look like a rendering bug much later.

    The same transform then maps the cover, after the fixed-joint offset is applied in the
    published frame: ``p_ours = M @ (p_published + offset) + t``.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

# (our link, our body mesh, published body, published cover, fixed-joint offset)
# Offsets are read from the xacro with direction=+1; the left/right flip is absorbed by the
# solved transform. Middle, ring and little reuse the index parts, exactly as the xacro does.
PARTS = [
    # the published model ships a dedicated right palm; using the left one mis-fits by ~7 mm
    ("xhand_right_hand_link",             "right_hand_link.STL",
     "hand_link_right.glb", "hand_back.glb",   (0.0, 0.0, 0.065)),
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

COVER_RGBA = "0.871 0.871 0.871 1"     # 222/255, the published cover material
BODY_RGBA  = "0.004 0.004 0.004 1"     # 1/255, the published structural body


def load_mesh(path: Path):
    import trimesh

    obj = trimesh.load(path, process=False)
    if hasattr(obj, "geometry"):
        import trimesh as tm

        return tm.util.concatenate(list(obj.geometry.values()))
    return obj


def signed_permutations() -> list:
    """All 48 signed axis permutations: the rotations AND the mirrors.

    Mirrors are included deliberately -- the published model is the LEFT hand and the right
    is built from it by a (1, -1, 1) scale, so the correct map is improper.
    """
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for row, col in enumerate(perm):
                M[row, col] = signs[row]
            out.append(M)
    return out


def _kabsch(src: np.ndarray, dst: np.ndarray) -> tuple:
    """Proper-rotation rigid fit of corresponded points (no scaling, no reflection)."""
    sc, dc = src.mean(0), dst.mean(0)
    H = (src - sc).T @ (dst - dc)
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    if np.linalg.det(Vt.T @ U.T) < 0:
        D[2, 2] = -1.0
    R = Vt.T @ D @ U.T
    return R, dc - R @ sc


def solve_transform(src_v: np.ndarray, dst_v: np.ndarray, samples: int = 3000) -> tuple:
    """Rigid (R, t) mapping the published part onto this repo's mesh, plus RMSE.

    Two earlier attempts are worth recording, because each failed in a way that looked fine
    on its score:

      * signed axis permutations only. The models do not differ by a permutation, so per
        link this set the ROTATION wrong while still aligning centroids -- measured per
        link, the proximal segments scored IoU 0.58-0.65 against our own meshes with the
        centroid within a pixel: correctly centred, wrongly turned.
      * a percentile-trimmed distance score. Discarding the worst 30% lets a fit that
        matches only part of a part score 1-2 mm, which is how visibly floating covers
        passed.

    So: ICP with a full rotation estimate, seeded from the best few permutations, scored
    untrimmed. The right hand is the published LEFT hand mirrored, which a proper rotation
    cannot express, so the source is also tried pre-mirrored -- the mirror ends up inside
    the returned R.
    """
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    src_s = src_v[rng.choice(len(src_v), min(samples, len(src_v)), replace=False)]
    dst_s = dst_v[rng.choice(len(dst_v), min(samples, len(dst_v)), replace=False)]
    tree = cKDTree(dst_s)
    best = (None, None, np.inf)

    for mirror in (np.eye(3), np.diag([1.0, -1.0, 1.0])):
        base = src_s @ mirror.T
        # rank the permutation seeds cheaply, then refine only the promising ones
        seeds = []
        for M in signed_permutations():
            if np.linalg.det(M) < 0:
                continue                      # the mirror is handled explicitly above
            rot = base @ M.T
            t0 = dst_s.mean(0) - rot.mean(0)
            d, _ = tree.query(rot + t0, k=1)
            seeds.append((float(np.sqrt((d ** 2).mean())), M, t0))
        seeds.sort(key=lambda x: x[0])

        for _, M, t in seeds[:6]:
            R = M.copy()
            for _ in range(60):
                p = base @ R.T + t
                d, idx = tree.query(p, k=1)
                R_new, t_new = _kabsch(base, dst_s[idx])
                if np.allclose(R_new, R, atol=1e-9) and np.allclose(t_new, t, atol=1e-12):
                    break
                R, t = R_new, t_new
            d, _ = tree.query(base @ R.T + t, k=1)
            err = float(np.sqrt((d ** 2).mean()))
            if err < best[2]:
                best = (R @ mirror, t, err)

    R, t, err = best
    d_full = cKDTree(dst_v).query(src_v @ R.T + t, k=1)[0]
    return R, t, err, float(np.percentile(d_full, 99))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glb_dir", required=True)
    ap.add_argument("--mesh_dir", required=True, help="this repo's xhand mesh directory")
    ap.add_argument("--out_dir", required=True, help="where the converted covers are written")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tol", type=float, default=0.004,
                    help="max bounding-box residual, in metres, for a fit to be accepted")
    a = ap.parse_args()

    glb_dir, mesh_dir = Path(a.glb_dir), Path(a.mesh_dir)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, dict] = {}
    skipped: list[str] = []
    print(f"{'link':<36} {'residual':>9}  {'faces':>7}  status")
    for link, ours, body_glb, cover_glb, offset in PARTS:
        our_path = mesh_dir / ours
        if not our_path.is_file():
            skipped.append(f"{link}: {ours} missing")
            continue
        our_mesh = load_mesh(our_path)
        body = load_mesh(glb_dir / body_glb)
        cover = load_mesh(glb_dir / cover_glb)

        # Align against whichever published assembly this repo's mesh actually is: some of
        # our meshes are the body alone and some already merge the cover in (by face count,
        # right_hand_index_rota_link1.STL matches body+cover). Getting this wrong would
        # solve the transform against the wrong point cloud.
        import trimesh as _tm
        shifted = cover.copy()
        shifted.vertices = np.asarray(cover.vertices) + np.asarray(offset)
        merged = _tm.util.concatenate([body, shifted])
        n_body, n_merged = len(body.faces), len(merged.faces)
        use_merged = abs(len(our_mesh.faces) - n_merged) < abs(len(our_mesh.faces) - n_body)
        # Always align the BODY, never the merged assembly. The score is a one-directional
        # nearest-neighbour distance from source to target, so extra geometry in OUR mesh
        # (the merged links already carry their cover) costs nothing, whereas aligning the
        # assembly depends on the cover offset being right in advance -- which is what
        # reported 20 mm for every merged segment.
        M, t, resid, worst = solve_transform(np.asarray(body.vertices),
                                             np.asarray(our_mesh.vertices))
        if resid > a.tol or worst > 8 * a.tol:
            print(f"{link:<36} {resid:9.5f}  {'-':>7}  REFUSED (rmse {resid*1000:.1f} mm, "
                  f"worst {worst*1000:.1f} mm)")
            skipped.append(f"{link}: rmse {resid:.5f} m, worst {worst:.5f} m")
            continue

        # Both published parts are emitted, pre-transformed into this repo's link frame, so
        # the renderer can give each its own published material. The geometry is the
        # manufacturer's; ours is kept only for collision, which rendering never touches.
        out_parts = []
        for tag, mesh, rgba, src in (("body", body, BODY_RGBA, body_glb),
                                     ("cover", shifted, COVER_RGBA, cover_glb)):
            m2 = mesh.copy()
            m2.vertices = np.asarray(m2.vertices) @ M.T + t
            if np.linalg.det(M) < 0:              # a mirror flips winding
                m2.invert()
            dst = out_dir / f"{link}_{tag}.stl"
            m2.export(dst)
            out_parts.append({"mesh": dst.name, "rgba": rgba, "source": src,
                              "role": tag, "faces": int(len(m2.faces))})
        manifest[link] = {"parts": out_parts, "offset": list(offset),
                          "our_mesh_is": "body+cover" if use_merged else "body",
                          "rmse_m": round(resid, 6), "worst_m": round(worst, 6)}
        print(f"{link:<36} {resid:9.5f}  {len(our_mesh.faces):>7}  "
              f"ok (worst {worst*1000:.1f} mm, ours={'body+cover' if use_merged else 'body'})")

    if not manifest:
        raise SystemExit("FATAL: no cover was imported; nothing written")
    Path(a.manifest).write_text(json.dumps({
        "source": {
            "repo": "https://github.com/fiveages-sim/robot-descriptions-common",
            "path": "dexhands/xhand1_description/meshes",
            "license": "Apache-2.0",
            "upstream": "official XHAND1_URDF_ver 1.3 (per package README)",
        },
        "note": ("white back covers, welded to their segment by the published fixed joints; "
                 "vertices pre-transformed into this repo's link frames"),
        "covers": manifest,
    }, indent=2) + "\n")
    print(f"\n{len(manifest)} cover(s) -> {a.manifest}")
    for s in skipped:
        print(f"  skipped: {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
