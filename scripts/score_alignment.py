#!/usr/bin/env python3
"""Score a cross-embodiment alignment, and measure the geometry that decides grouping.

    # the criterion that decides whether correspondence groups are indicated
    python scripts/score_alignment.py --geometry --targets fr3v2_ruihand fr3v2_xhand

    # score aligned trajectories that already exist
    python scripts/score_alignment.py --episode <ep.json> --targets fr3v2_ruihand

WHY A SCRIPT
============
"Does correspondence help this hand?" has been answered ad hoc, and the answers live in
prose inside ``configs/cei/<emb>/contact_groups.json``. Two of those answers are
quantitative -- a 61 mm thumb-to-finger spread justified grouping wujihand, and a
correlation drop from +0.442 to +0.324 rejected it for xhand -- so they should be
reproducible by running something, not by trusting a comment.

Deliberately imports **mujoco only**, never ``spaces.cei``: the alignment package pulls
torch, pytorch_kinematics and scipy, which is both slow and intermittently broken in this
environment, and none of it is needed to do forward kinematics on a finished trajectory.

METRICS
-------
``spread``    zero-pose distance from each finger pad to the thumb pad, and the spread
              (max - min) across fingers. This is the grouping criterion: pooled matching
              lets any finger claim either jaw of the two-jaw source, so when one finger
              is markedly the closest to the thumb it gets recruited to the thumb's jaw
              and the rest trail. An even hand (ruihand, measured at 16 mm) does not have
              that failure mode and gains nothing from being grouped.

``grasp_mm``  distance between the source's contact centroid and the target's, averaged
              over the frames where the source gripper is closed. What the retargeting is
              nominally for.

``grasp_deg`` angle between the two approach directions over the same frames, where an
              approach direction is contact-centroid minus ee-link origin. Free of the
              roll about that axis, which the two hands' frames do not share.

``p90_deg``   90th percentile of that angle over the WHOLE episode, not just the grasp --
              a trajectory can grasp well and flail in between.

``jnt_sat``   fraction of (frame, joint) samples pinned within 1% of a joint limit. The
              signature of a target being asked to reach somewhere it cannot.

``corr``      per-finger correlation between the finger's total flexion and the source's
              gripper_position. The metric that rejected grouping for xhand: a finger that
              anti-correlates is closing when the source opens.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import mujoco
except ImportError:  # pragma: no cover
    print("FATAL: mujoco is required (conda activate SPACES)", file=sys.stderr)
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "franka_robotiq"


def registry_ee_links() -> dict:
    """``{embodiment: ee_link}`` parsed out of the registry source.

    Read by TEXT rather than imported: ``spaces.cei.embodiments`` pulls torch and
    pytorch_kinematics, which costs seconds and fails intermittently in this environment,
    and forward kinematics on a finished trajectory needs neither.

    Parsed rather than duplicated, because a hardcoded copy silently drifts -- an earlier
    version of this script guessed 'ruihand_base_link' where the registry says
    'ruihand_basez_link', and the only reason that surfaced was the body-id check below.
    """
    import re
    src = (ROOT / "src" / "spaces" / "cei" / "embodiments.py").read_text()
    out = {}
    for m in re.finditer(r'"([A-Za-z0-9_]+)"\s*:\s*\{', src):
        seg = src[m.end(): m.end() + 600]
        ee = re.search(r'"ee_link"\s*:\s*"([^"]+)"', seg)
        if ee:
            out.setdefault(m.group(1), ee.group(1))
    if not out:
        raise SystemExit("could not parse any ee_link out of embodiments.py")
    return out


def registry_models() -> dict:
    """``{embodiment: (asset_dir, xml_name)}`` from the registry's ``_model(...)`` calls.

    Also parsed rather than guessed. Globbing for ``*.xml`` under the asset dir is not
    good enough: franka_robotiq ships BOTH ``2f85.xml`` (the gripper alone) and
    ``panda_2f85.xml`` (arm + gripper), and picking the first sorted match loads the
    gripper, whose body list has no 'attachment' -- which is exactly the failure this
    replaced.
    """
    import re
    src = (ROOT / "src" / "spaces" / "cei" / "embodiments.py").read_text()
    out = {}
    for m in re.finditer(r'"([A-Za-z0-9_]+)"\s*:\s*\{', src):
        seg = src[m.end(): m.end() + 600]
        mo = re.search(r'_model\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\)', seg)
        if mo:
            out.setdefault(m.group(1), (mo.group(1), mo.group(2)))
    return out


def mjcf_of(emb: str) -> Path:
    d, name = _MODELS.get(emb, (emb, f"{emb}.xml"))
    for p in (ROOT / "assets" / d / "mjcf" / name, ROOT / "assets" / d / name):
        if p.is_file():
            return p
    raise SystemExit(f"no MJCF for {emb}: expected assets/{d}/mjcf/{name}")


def contact_links(emb: str) -> list:
    p = ROOT / "configs" / "cei" / emb / "contact_points.json"
    return list(json.loads(p.read_text()))


_MODELS = registry_models()
_EE = registry_ee_links()


class Model:
    """One embodiment's kinematics, plus the body ids its metrics need."""

    def __init__(self, emb: str):
        self.emb = emb
        self.m = mujoco.MjModel.from_xml_path(str(mjcf_of(emb)))
        self.d = mujoco.MjData(self.m)
        self.links = contact_links(emb)
        self.bid = {}
        for l in self.links:
            b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, l)
            if b < 0:
                raise SystemExit(f"{emb}: contact link '{l}' is not a body in the MJCF")
            self.bid[l] = b
        ee = _EE.get(emb)
        self.ee = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, ee) if ee else -1
        if ee and self.ee < 0:
            raise SystemExit(f"{emb}: ee_link '{ee}' is not a body in the MJCF")

    def fk(self, q) -> None:
        n = min(self.m.nq, len(q))
        self.d.qpos[:] = 0.0
        self.d.qpos[:n] = np.asarray(q, dtype=float)[:n]
        mujoco.mj_forward(self.m, self.d)

    def pads(self) -> dict:
        return {l: np.array(self.d.xpos[b]) for l, b in self.bid.items()}

    def centroid(self) -> np.ndarray:
        return np.stack(list(self.pads().values())).mean(axis=0)

    def approach(self):
        """(origin, unit direction) of the arm endpoint: ee origin -> contact centroid."""
        if self.ee < 0:
            return None, None
        o = np.array(self.d.xpos[self.ee])
        v = self.centroid() - o
        n = np.linalg.norm(v)
        return o, (v / n if n > 1e-9 else v)


def thumb_of(links: list) -> str | None:
    for l in links:
        if "thumb" in l.lower():
            return l
    return None


def geometry(emb: str) -> dict:
    """Zero-pose finger->thumb distances and their spread. The grouping criterion."""
    mo = Model(emb)
    mo.fk(np.zeros(mo.m.nq))
    pads = mo.pads()
    th = thumb_of(mo.links)
    if th is None:
        return {"target": emb, "note": "no link with 'thumb' in its name"}
    d = {l: 1000.0 * float(np.linalg.norm(p - pads[th]))
         for l, p in pads.items() if l != th}
    v = np.array(list(d.values()))
    return {"target": emb, "thumb": th, "dists_mm": d,
            "spread_mm": float(v.max() - v.min()), "mean_mm": float(v.mean()),
            "ratio": float((v.max() - v.min()) / max(v.mean(), 1e-9))}


def score(episode: Path, target: str, aligned_root: Path) -> dict:
    ep = json.loads(episode.read_text())
    frames = ep["frames"]
    sq = np.asarray([f["qpos"] for f in frames], dtype=float)
    grip = np.asarray([f.get("gripper_position", 0.0) for f in frames], dtype=float)

    inner = episode.parent.name
    npy = aligned_root / episode.parent.parent.name / inner / "aligned" / target / f"{inner}.qpos.npy"
    if not npy.is_file():
        return {"target": target, "error": f"no aligned trajectory at {npy}"}
    tq = np.load(npy)
    n = min(len(sq), len(tq))

    src, tgt = Model(SOURCE), Model(target)
    ang, dist = [], []
    for i in range(n):
        src.fk(sq[i]); tgt.fk(tq[i])
        _, sv = src.approach(); _, tv = tgt.approach()
        ang.append(np.degrees(np.arccos(np.clip(float(sv @ tv), -1, 1))))
        dist.append(1000.0 * float(np.linalg.norm(src.centroid() - tgt.centroid())))
    ang, dist = np.array(ang), np.array(dist)

    # "In grasp" = gripper closed. Normalised so the test does not depend on the units
    # DROID reports, which differ between episodes.
    g = (grip - grip.min()) / max(grip.max() - grip.min(), 1e-9)
    closed = g > 0.5
    sel = closed[:n] if closed[:n].any() else np.ones(n, dtype=bool)

    lo, hi = tgt.m.jnt_range[:, 0], tgt.m.jnt_range[:, 1]
    lim = (hi - lo) > 1e-6
    q = tq[:n, : tgt.m.nq]
    span = np.where(lim, hi - lo, 1.0)
    near = ((q - lo) < 0.01 * span) | ((hi - q) < 0.01 * span)
    jnt_sat = float(near[:, lim].mean()) if lim.any() else 0.0

    # Per-finger closure vs the recorded gripper signal, judged by SIGN CONSISTENCY.
    #
    # The source model cannot supply the reference: its MJCF is a 13-DOF linkage while the
    # CEI action is 8-D (7 arm joints + one gripper scalar), so writing qpos[7] leaves the
    # jaw gap pinned -- measured constant at 103.4 mm across a whole episode. Mapping the
    # scalar onto the linkage is the adapter's job, inside spaces.cei, which this script
    # deliberately does not import.
    #
    # And correlating against the raw signal needs to know whether larger means open or
    # closed, which is a property of the recording. So the verdict is built on AGREEMENT
    # instead: every finger of a coherently retargeted hand moves the same way with the
    # gripper, so the defect worth naming -- the one the EMD note describes as a thumb
    # curling backwards -- is a finger whose sign disagrees with the majority. That test
    # is identical under either convention.
    corr = {}
    for l in tgt.links:
        b = tgt.bid[l]
        vals = []
        for i in range(n):
            tgt.fk(tq[i])
            vals.append(float(np.linalg.norm(tgt.d.xpos[b] - tgt.d.xpos[tgt.ee])))
        v = -np.asarray(vals)                       # closure, not extension
        if v.std() < 1e-9 or g[:n].std() < 1e-9:
            corr[l] = float("nan")
        else:
            corr[l] = float(np.corrcoef(v, g[:n])[0, 1])
    vals = [v for v in corr.values() if v == v]
    maj = 1.0 if sum(1 for v in vals if v > 0) * 2 >= len(vals) else -1.0
    disagree = int(sum(1 for v in vals if (v > 0) != (maj > 0)))
    return {"target": target, "frames": n,
            "grasp_mm": float(dist[sel].mean()), "grasp_deg": float(ang[sel].mean()),
            "med_deg": float(np.median(ang)), "p90_deg": float(np.percentile(ang, 90)),
            "jnt_sat": jnt_sat, "corr": corr,
            "corr_mean": float(np.nanmean(list(corr.values()))),
            "corr_abs": float(np.nanmean(np.abs(list(corr.values())))),
            "corr_majority": maj, "corr_wrong": disagree}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--episode", default=None, help="source CEI episode json")
    ap.add_argument("--aligned_root", default="data/droid_cei_intermediate")
    ap.add_argument("--geometry", action="store_true",
                    help="only measure the zero-pose grouping criterion")
    ap.add_argument("--json_out", default=None)
    a = ap.parse_args()

    out = {"geometry": {}, "scores": {}}
    print(f"  {'target':20s} {'thumb pad':32s} {'spread':>8s} {'mean':>8s} {'ratio':>6s}")
    print("  " + "-" * 80)
    for t in a.targets:
        g = geometry(t)
        out["geometry"][t] = g
        if "note" in g:
            print(f"  {t:20s} {g['note']}")
            continue
        print(f"  {t:20s} {g['thumb']:32s} {g['spread_mm']:8.1f} {g['mean_mm']:8.1f} "
              f"{g['ratio']:6.2f}")
        for l, v in sorted(g["dists_mm"].items(), key=lambda kv: kv[1]):
            print(f"      {l:44s} {v:7.1f} mm")

    if not a.geometry:
        if not a.episode:
            print("\nFATAL: --episode is required unless --geometry", file=sys.stderr)
            return 2
        ep = Path(a.episode)
        aroot = Path(a.aligned_root)
        if not aroot.is_absolute():
            aroot = ROOT / aroot
        print(f"\n  {'target':20s} {'grasp mm':>9s} {'grasp deg':>10s} {'med':>6s} "
              f"{'p90':>6s} {'jnt_sat':>8s} {'|corr|':>7s} {'wrong':>6s}")
        print("  " + "-" * 80)
        for t in a.targets:
            s = score(ep, t, aroot)
            out["scores"][t] = s
            if "error" in s:
                print(f"  {t:20s} {s['error']}")
                continue
            print(f"  {t:20s} {s['grasp_mm']:9.1f} {s['grasp_deg']:10.1f} "
                  f"{s['med_deg']:6.1f} {s['p90_deg']:6.1f} {s['jnt_sat']:8.3f} "
                  f"{s['corr_abs']:7.3f} {s['corr_wrong']:6d}")

    if a.json_out:
        # allow_nan=False is deliberate -- a bare NaN is not valid JSON and every consumer
        # chokes on it -- so NaN has to be replaced BEFORE dumping, not tolerated.
        def scrub(o):
            if isinstance(o, dict):
                return {k: scrub(v) for k, v in o.items()}
            if isinstance(o, list):
                return [scrub(v) for v in o]
            if isinstance(o, float) and o != o:
                return None
            return o
        Path(a.json_out).write_text(json.dumps(scrub(out), indent=2, allow_nan=False))
        print(f"\n  wrote {a.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
