#!/usr/bin/env python3
"""Flag final deliverables hit by the observed failure modes. LISTS, never deletes.

    # cheap checks (extrinsic + arm configuration), minutes
    python scripts/filter_final_data.py --final_root data/droid_cei_final
    # + retargeting fidelity against the source gripper (reads the source episode JSON)
    python scripts/filter_final_data.py --check_source
    # score the rules against what you tagged in the review viewer
    python scripts/filter_final_data.py --validate_tags

Writes ``<final_root>/_filter_report.json`` (every measurement per item),
``_filter_flagged.txt`` / ``.csv`` and ``_filter_keep.txt``. Nothing is moved or
removed -- the lists are the product.


MODE 0: UNREADABLE OR STALE VIDEO  ->  video_truncated, frame_mismatch, stale_final
===================================================================================
Checked over EVERYTHING, no decode. A deliverable whose MP4 container is incomplete --
an interrupted write or copy -- is bad data whatever else is true of it, and the check
costs a handful of seeks because the top-level box chain is length-prefixed.
Two signatures: ``moov_missing`` (ffmpeg writes moov last without -movflags faststart,
so a killed encode leaves ftyp + mdat) and ``box_overruns_file`` (a box declaring more
bytes than the file holds -- the faststart case, where moov survives so the file still
looks valid; cv2 opens it and reports the FULL frame count, and only the reads fail, so
decode-based detection misses it silently).

``stale_final``     the shipped mp4 predates the render it should have come from, so what
                    ships is not what the render produced. Two stats, and a defect in its
                    own right.


MODE 1: INACCURATE EXTRINSIC / MISPLACED HAND
    ->  extrinsic_low_iou, extrinsic_kept_initial,
        extrinsic_gripper_offmask, extrinsic_grasp_offset, grasp_no_contact
==============================================================================
The fitter's silhouette overlap, preferring ``extrinsic_map.json``'s ``eval_iou``
(measured uniformly) over ``fit_stats.iou_final`` (scored on the fitter's own selected
frames, so optimistically biased).

Reach: catches "the robot is in totally the wrong place", which is a large silhouette
disagreement. It is WEAK on a small end-effector offset, because IoU is computed over the
whole arm, so centimetres at the fingertips barely move it -- and a low IoU is evidence of
gross misplacement, while a normal IoU is no certificate of good registration. Two
PIXEL-SPACE checks cover that gap, both measured on the images at the START and END of
the grasp -- the two instants the real gripper is provably in contact, so the real
gripper's pixels mark where the object IS:

``extrinsic_gripper_offmask``  the SOURCE gripper's authored pad points, projected through
                            this episode's fitted extrinsic, land OUTSIDE the SAM3 mask at
                            EVERY grasp edge. Pads and mask are the same physical gripper,
                            so a persistent gap is registration error, localised at the
                            grasp rather than diluted over the arm. Measured 2-4 px on a
                            good episode. The MINIMUM across edges, because SAM3 does drop
                            the arm on individual frames and one dropped frame would
                            otherwise read as a large "outside the mask" distance.

``extrinsic_grasp_offset``  how far the RENDERED target hand sits from the REAL gripper:
                            the translation that best aligns the robot-only render's
                            silhouette to the SAM3 mask inside a window around the grasp.
                            Measured on the images, so it sees the whole chain --
                            extrinsic, bind pose, retargeted qpos, renderer conventions --
                            and it needs no MJCF for the target.

                            Flagged on the EXCESS over the median for the same
                            (target, camera), against a cutoff taken from that group's own
                            robust spread (``--grasp_shift_sigmas`` x MAD sigma, floored at
                            ``--max_grasp_shift_excess_px``). Both are properties of the
                            group rather than guesses: two different hands never project
                            onto each other exactly -- 26-33 px raw for
                            franka_allegro/ext1, which is hand geometry -- and how far that
                            wanders per episode depends on the hand's pose at the grasp,
                            its distance from the camera and the mask's quality, so a broad
                            group must not be judged at a tight one's cutoff. The statistic
                            is the MEAN over the grasp edges, not the max: with two samples
                            the max is the noisier of the two and one bad edge frame should
                            not decide a verdict. ``--max_grasp_shift_px`` remains as an
                            absolute floor for groups too small to have a spread.

``grasp_no_contact``        the hand is not ON the object: the rendered silhouette
                            covers less than ``--min_grasp_cover`` of the real gripper's
                            region WHERE IT ACTUALLY SITS (zero shift), or falls that far
                            below its group. Needed because the shift rule above is
                            forgiving by construction -- the alignment finds the hand's
                            BEST placement, so a hand beside the object aligns well a few
                            tens of pixels away. Measured: a 53 px displacement leaves
                            coverage 0.479 with a best-fit IoU of 1.000.

``grasp_pad_offset``        the distance between the SOURCE gripper pads and the TARGET
                            fingertip pads at a grasp edge, in MILLIMETRES, measured
                            between the AUTHORED CONTACT SURFACES rather than link frames.
                            The surfaces are what must be where the object is, and using
                            them removes most of the per-embodiment error: across ten
                            targets on a good episode the distance spans 14.4-25.7 mm from
                            the surfaces against 23.7-58.3 mm from the link origins. That
                            is what allows a single GLOBAL cutoff -- and being global it
                            keeps working where a whole (target, camera) is bad, which is
                            exactly where the median-based pixel rules go blind. It is
                            camera-free, so it says nothing about the extrinsic or the
                            render; the pixel rules above cover those.

``pad_tip_px``              (reported, does NOT flag) the same distance projected. Kept for
                            the visual reading only: it is camera-dependent, measuring
                            2.8-8.7 px on ext1 against 8.7-30.8 px on ext2 for the SAME
                            episode, so one pixel cutoff cannot serve both views.

The earlier FK version of this measure:
                            the distance between the source gripper's link origins and the
                            target's fingertip link origins, projected through the same
                            extrinsic. It flagged badly for two measured reasons. It sorts
                            by embodiment and camera -- 7.8-41.4 px across (target, camera)
                            on ONE good episode, straddling any single cutoff -- because
                            it uses link origins, which sit 27 mm behind the Robotiq pad
                            face and 33-48 mm behind the various fingertip pads. And it is
                            nearly blind to what its name claims: both point sets go
                            through the SAME extrinsic, so corrupting the fitted pose by
                            40 cm moved it only 12.8 -> 23.8 px, under the cutoff a
                            healthy episode already exceeded.


MODE 2: STRANGE ARM CONFIGURATION  ->  arm_descend_up
========================================================================
Measuring "does the end-effector point up" was WRONG and has been removed as a rule.
It compares orientation against GRAVITY, so all it can find is tasks that legitimately
require pointing up -- which is a property of the task, not a defect. Confirmed in use:
it flagged exactly those episodes.

The defect is an INCONSISTENCY: the hand travels down to grasp something while still
pointing up. So orientation is now compared against MOTION and against the SOURCE, both
of which are task-agnostic:

``arm_descend_up``     the arm's ENDPOINT pointing up while the arm travels DOWN -- for a
                       table-top task, the strange movement reported. Two corrections
                       make this work where earlier attempts did not:

                       * the direction is a RIGID axis of the wrist frame, calibrated per
                         embodiment from the hand's geometry at a neutral pose, NOT the
                         offset to the fingertip centroid. That offset moves when the
                         fingers curl, and measured across seven embodiments the two
                         disagree by 6-25 deg on average and up to 62 -- enough to invent
                         an upward endpoint on an episode whose arm is fine. The hand
                         motion is the part that works; it does not belong in this metric.
                       * it is net of the SOURCE doing the same thing
                         (``descend_up_excess``), so a task that genuinely requires the
                         hand up cancels instead of being flagged.
``src_angle_*``        (reported, does NOT flag) angle between the target's approach direction
                       and the SOURCE gripper's, both in world frame, by FK of
                       franka_robotiq on the source qpos. The most direct measure of
                       retargeting fidelity: the objects are in the same place, so the
                       hand should approach them from a comparable direction. Costs one
                       source-episode JSON read per episode, hence opt-in. Note the
                       alignment does NOT constrain end-effector pose by default
                       (``ee_pos_weight``/``ee_rot_weight`` are 0), so expect a
                       moderate spread and flag only gross disagreement.
``joint_saturation``   (reported, does NOT flag) a solve jammed against its joint
                       limits.

Only ``arm_descend_up`` flags. The angle measures answer a different question -- how far
the retargeted hand pose differs from the source's -- and since the alignment does not
constrain end-effector pose at all by default (``ee_pos_weight`` / ``ee_rot_weight`` are
0), a 40-60 deg spread is normal rather than defective. Flagging on it would mostly
report that the hands are shaped differently, which is true of every episode.

``ee_frac_up`` / ``ee_mean_z`` are still REPORTED, because they are useful context, but
they no longer flag anything.


CHOOSE THRESHOLDS FROM THE PRINTED DISTRIBUTIONS AND THE THRESHOLD SWEEP, which shows
what fraction of the dataset each candidate cutoff would flag -- the defaults were set
from a handful of local episodes. ``--validate_tags`` scores every rule against the
labels from ``spaces.pipeline.final_review`` and reports precision/recall, which is the
only honest way to set a cutoff.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spaces import layout                                          # noqa: E402
from spaces.cei.embodiments import EMBODIMENTS, contact_points_path  # noqa: E402
from spaces.config import apply_config                             # noqa: E402
from spaces.pipeline.final_review import Catalogue                 # noqa: E402

SOURCE_EMBODIMENT = "franka_robotiq"



# ── 0. container integrity ───────────────────────────────────────────────────
# Runs over EVERYTHING, because a deliverable that cannot be decoded is bad data
# whatever else is true of it.
#
# No decode: the top-level MP4 box chain is length-prefixed, so walking it costs ~8
# bytes per box and a handful of seeks. Two failure signatures, both from interrupted
# writes or copies:
#   moov_missing      -- ffmpeg writes moov LAST unless -movflags faststart, so a killed
#                        encode leaves ftyp + mdat and nothing else. This is exactly the
#                        file that produces "moov atom not found".
#   box_overruns_file -- a box header declaring more bytes than the file holds. This is
#                        the faststart case: moov is near the front and survives, so the
#                        file still LOOKS valid. cv2.VideoCapture opens it and reports
#                        the full frame count; only the reads fail. Measured on a
#                        deliberately truncated deliverable, so decode-based detection
#                        would have missed it silently.
def video_integrity(path: Path) -> dict:
    out = {"ok": False, "reason": "missing", "bytes": None, "boxes": None}
    try:
        size = path.stat().st_size
    except OSError:
        return out
    out["bytes"] = size
    if size < 1024:
        out["reason"] = "too_small"
        return out
    boxes = []
    try:
        with open(path, "rb") as f:
            off = 0
            for _ in range(64):
                f.seek(off)
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                ln = int.from_bytes(hdr[:4], "big")
                typ = hdr[4:8].decode("latin-1", "replace")
                if ln == 1:
                    ext = f.read(8)
                    if len(ext) < 8:
                        break
                    ln = int.from_bytes(ext, "big")
                elif ln == 0:
                    ln = size - off
                boxes.append(typ)
                if off + ln > size:
                    out["reason"] = f"box_overruns_file:{typ}"
                    out["boxes"] = ",".join(boxes)
                    return out
                if ln < 8:
                    break
                off += ln
                if off >= size:
                    break
    except OSError as exc:
        out["reason"] = f"unreadable:{type(exc).__name__}"
        return out
    out["boxes"] = ",".join(boxes)
    if "moov" not in boxes:
        out["reason"] = "moov_missing"
        return out
    if "mdat" not in boxes:
        out["reason"] = "mdat_missing"
        return out
    out["ok"], out["reason"] = True, None
    return out


def mp4_frame_count(path: Path) -> int | None:
    """Frame count from the MP4 sample table. No decoder, no full read.

    Descends moov/trak/mdia/minf/stbl/stsz and returns its sample count, which for a
    video track is the number of coded frames. Verified against a real deliverable:
    stsz reports 316 where the episode JSON says num_frames 316.

    Deliberately NOT cv2's CAP_PROP_FRAME_COUNT: on a file truncated to 60 % that still
    reports the full 316 (measured), because it reads the intact moov header and never
    looks at whether the samples are actually there.
    """
    def walk(f, start, end, want, depth=0):
        off = start
        while off + 8 <= end and depth < 8:
            f.seek(off)
            hdr = f.read(8)
            if len(hdr) < 8:
                return None
            ln = int.from_bytes(hdr[:4], "big")
            typ = hdr[4:8]
            body = off + 8
            if ln == 1:
                ext = f.read(8)
                if len(ext) < 8:
                    return None
                ln = int.from_bytes(ext, "big")
                body = off + 16
            elif ln == 0:
                ln = end - off
            if ln < 8:
                return None
            if typ == want:
                return body
            if typ in (b"moov", b"trak", b"mdia", b"minf", b"stbl"):
                got = walk(f, body, off + ln, want, depth + 1)
                if got is not None:
                    return got
            off += ln
        return None

    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            body = walk(f, 0, size, b"stsz")
            if body is None:
                return None
            f.seek(body)
            blob = f.read(12)                      # version+flags, sample_size, count
            if len(blob) < 12:
                return None
            return int.from_bytes(blob[8:12], "big")
    except OSError:
        return None


def json_num_frames(path: Path) -> int | None:
    """``num_frames`` from a 4 KB prefix of the episode JSON.

    It sits at byte ~109, so there is no reason to parse ~430 KB for it.
    """
    try:
        with open(path, "rb") as f:
            m = re.search(rb'"num_frames"\s*:\s*(\d+)', f.read(4096))
        return int(m.group(1)) if m else None
    except OSError:
        return None


def integrity_signal(it: dict) -> dict:
    """Integrity of the shipped mp4 for one item."""
    base = Path(it["final_root"]) / it["target"] / it["ep"] / it["inner"]
    f = base / f"{it['camera']}.mp4"
    r = video_integrity(f)
    out = {"video_ok": r["ok"], "video_problem": r["reason"],
           "video_boxes": r["boxes"], "mp4_frames": None, "json_frames": None,
           "frame_delta": None, "stale_final": None}
    # The video and the qpos trajectory are indexed by the SAME timestep, so a
    # disagreement means the two are not describing the same episode -- every consumer
    # that reads frame i of the video alongside frame i of the JSON is then silently
    # misaligned. Both numbers are nearly free: one from the sample table, one from a
    # 4 KB prefix.
    if r["ok"]:
        out["mp4_frames"] = mp4_frame_count(f)
        out["json_frames"] = json_num_frames(base / f"{it['inner']}.json")
        if out["mp4_frames"] is not None and out["json_frames"] is not None:
            out["frame_delta"] = out["mp4_frames"] - out["json_frames"]
    # Staleness: the shipped mp4 predates the render it should have been made from, so
    # what ships is not what the render produced. Two stats, and a defect in its own
    # right.
    comp = layout.render_dir(Path(it["inter_root"]), Path(it["ep"]) / it["inner"],
                             it["target"], it["camera"]) / "composite_over_inpainted.mp4"
    try:
        out["stale_final"] = bool(f.stat().st_mtime < comp.stat().st_mtime - 3600)
    except OSError:
        pass
    return out


# ── 1. extrinsic ─────────────────────────────────────────────────────────────
def extrinsic_signal(it: dict) -> dict:
    """``iou`` and ``kept_initial`` for one (episode, camera)."""
    inter = Path(it["inter_root"])
    rel = Path(it["ep"]) / it["inner"]
    out = {"iou": None, "iou_source": None, "kept_initial": None}
    cei_root = Path(it["cei_root"])
    m = cei_root / f"{it['camera']}_ext_param" / "extrinsic_map.json"
    try:
        blob = json.loads(m.read_text())
        rec = (blob.get("episodes") or {}).get(it["ep"]) or {}
        if rec.get("eval_iou") is not None:
            out["iou"] = float(rec["eval_iou"])
            out["iou_source"] = "extrinsic_map.eval_iou"
    except Exception:
        pass
    if out["iou"] is None:
        p = layout.extrinsic_json(inter, rel, it["camera"])
        try:
            fs = json.loads(p.read_text()).get("fit_stats") or {}
            if fs.get("iou_final") is not None:
                out["iou"] = float(fs["iou_final"])
                out["iou_source"] = "fit_stats.iou_final"
            if fs.get("kept_initial") is not None:
                out["kept_initial"] = bool(fs["kept_initial"])
        except Exception:
            pass
    return out


# ── 2. arm configuration ─────────────────────────────────────────────────────
class FkProbe:
    """MuJoCo FK for one embodiment. The model is loaded ONCE and reused.

    The arm-endpoint direction is a RIGID axis of the wrist frame, not the offset to the
    fingertip centroid. This matters and was wrong before: the fingertip centroid MOVES
    when the fingers curl, so a fingertip-derived direction mixes hand articulation into
    what is supposed to be arm orientation. Measured across seven embodiments, the two
    disagree by 6-25 deg on average and up to 62 deg -- easily enough to invent an
    upward-pointing endpoint on an episode whose arm is fine, which is exactly the false
    positive that was reported. The finger motion is the part that works; it has no
    business in this metric.

    The axis is CALIBRATED per embodiment rather than hard-coded: at a neutral pose, take
    the direction from the wrist origin to the fingertip centroid and express it in the
    wrist's own frame. That is the hand's real approach axis, derived from its geometry,
    and being expressed locally it is then rigid under all finger motion.
    """

    def __init__(self, name: str):
        import mujoco
        self.mj = mujoco
        spec = EMBODIMENTS[name]
        self.model = mujoco.MjModel.from_xml_path(str(spec["model"]))
        self.data = mujoco.MjData(self.model)
        bid = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
        self.ee = bid(spec["ee_link"]) if spec.get("ee_link") else -1
        cp = contact_points_path(name)
        self.tips = []
        # The authored contact POINTS, per body, in that body's own frame. The link names
        # alone put the measurement at the body ORIGIN, which sits 27 mm behind the
        # Robotiq pad face and 33-48 mm behind the various fingertip pads (measured), so
        # anything that has to mean "the grasp surface" -- the pixel-space seed below --
        # transforms these instead.
        self.tip_pts = {}
        if cp:
            blob = json.load(open(cp))
            self.tips = [b for b in (bid(l) for l in blob) if b >= 0]
            for link, pts in blob.items():
                i = bid(link)
                if i >= 0 and pts:
                    self.tip_pts[i] = np.asarray(pts, dtype=float)
        self.lim = self.model.jnt_limited.astype(bool)
        self.lo = self.model.jnt_range[:, 0]
        self.hi = self.model.jnt_range[:, 1]
        self.ok = self.ee >= 0 and bool(self.tips)
        self.axis = self._calibrate_axis() if self.ok else None
        self._all_geoms = None      # lazily built silhouette geometry (see silhouette())
        self._grip_geoms = None

    def _calibrate_axis(self) -> np.ndarray:
        """The neutral-pose approach direction, expressed in the wrist's own frame."""
        neutral = np.where(self.lim, 0.5 * (self.lo + self.hi), 0.0)
        self.data.qpos[:] = 0
        n = min(self.model.nq, len(neutral))
        self.data.qpos[:n] = neutral[:n]
        self.mj.mj_forward(self.model, self.data)
        v = self.data.xpos[self.tips].mean(axis=0) - self.data.xpos[self.ee]
        a = self.data.xmat[self.ee].reshape(3, 3).T @ v
        nrm = float(np.linalg.norm(a))
        return a / nrm if nrm > 1e-9 else np.array([0.0, 0.0, 1.0])

    def _geom_points(self, subtree_of: int = -1) -> list:
        """[(geom id, vertices in the geom frame)] for the whole model or one subtree.

        Mesh vertices are subsampled 8:1 -- the silhouette is built from per-geom convex
        hulls, and a hull barely moves under that stride (~20k points for the Robotiq
        gripper, rendering in 4 ms).
        """
        keep = None
        if subtree_of >= 0:
            keep = set()
            for b in range(self.model.nbody):
                p = b
                while p > 0:
                    if p == subtree_of:
                        keep.add(b)
                        break
                    p = self.model.body_parentid[p]
        out = []
        for g in range(self.model.ngeom):
            if keep is not None and self.model.geom_bodyid[g] not in keep:
                continue
            if int(self.model.geom_type[g]) == self.mj.mjtGeom.mjGEOM_MESH:
                i = self.model.geom_dataid[g]
                a, n = self.model.mesh_vertadr[i], self.model.mesh_vertnum[i]
                V = np.asarray(self.model.mesh_vert[a:a + n][::8], dtype=float)
            else:
                s = self.model.geom_size[g]
                V = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1])
                              for z in (-s[2], s[2])], dtype=float)
            if len(V):
                out.append((g, V))
        return out

    def silhouette(self, qrow: np.ndarray, T, K, gripper_only: bool = False):
        """Rasterise this model at one pose, projected through (T, K).

        Per-geom convex hulls, unioned -- not one hull over everything, which would bridge
        the gap between the fingers and invent area no surface occupies.
        """
        import cv2
        if gripper_only:
            if self._grip_geoms is None:
                self._grip_geoms = self._geom_points(self.ee)
            sets = self._grip_geoms
        else:
            if self._all_geoms is None:
                self._all_geoms = self._geom_points(-1)
            sets = self._all_geoms
        from spaces.extrinsic.camera import project_points_numpy
        n = min(self.model.nq, len(qrow))
        self.data.qpos[:] = 0
        self.data.qpos[:n] = qrow[:n]
        self.mj.mj_forward(self.model, self.data)
        out = np.zeros((int(K.height), int(K.width)), np.uint8)
        for g, V in sets:
            R = self.data.geom_xmat[g].reshape(3, 3)
            uv, ok = project_points_numpy((R @ V.T).T + self.data.geom_xpos[g], T, K)
            uv = uv[np.asarray(ok)]
            if len(uv) >= 3:
                cv2.fillConvexPoly(out, cv2.convexHull(uv.astype(np.int32)), 1)
        return out

    def contact_world(self, qrow: np.ndarray) -> np.ndarray | None:
        """The authored contact points for ONE pose, in the model's root frame.

        Used by the pixel-space check as the seed for "where the real gripper is", so it
        has to be the pad surface rather than the link origin.
        """
        if not self.tip_pts:
            return None
        n = min(self.model.nq, len(qrow))
        self.data.qpos[:] = 0
        self.data.qpos[:n] = qrow[:n]
        self.mj.mj_forward(self.model, self.data)
        out = []
        for b, P in self.tip_pts.items():
            R = self.data.xmat[b].reshape(3, 3)
            out.append((R @ P.T).T + self.data.xpos[b])
        return np.concatenate(out) if out else None

    def trajectory(self, qpos: np.ndarray, sub: int) -> tuple:
        """(rigid approach dirs, fingertip dirs, ee positions, contact centroids, indices).

        The centroid is of the AUTHORED CONTACT POINTS -- the gripper pads and the
        fingertip pads -- not of the link origins. That is the surface which has to be
        where the object is, and using it removes most of the per-embodiment error:
        measured across ten targets on a good episode, the source-to-target distance at
        the grasp spans 11.9-25.1 mm from the contact surfaces against 23.7-58.3 mm from
        the link origins, a spread of 13 mm rather than 35. That is what makes a single
        global cutoff meaningful. Falls back to the origins when a model has no authored
        points.
        """
        n = min(self.model.nq, qpos.shape[1])
        idx = np.linspace(0, len(qpos) - 1, min(sub, len(qpos))).astype(int)
        appr, tip, pos, cen = [], [], [], []
        for t in idx:
            self.data.qpos[:n] = qpos[t, :n]
            self.mj.mj_forward(self.model, self.data)
            e = np.array(self.data.xpos[self.ee], dtype=float)
            w = self.data.xmat[self.ee].reshape(3, 3) @ self.axis
            nw = float(np.linalg.norm(w))
            appr.append(w / nw if nw > 1e-9 else np.zeros(3))
            c = self._contact_centroid()
            cen.append(c)
            v = c - e
            nv = float(np.linalg.norm(v))
            tip.append(v / nv if nv > 1e-9 else np.zeros(3))
            pos.append(e)
        return (np.asarray(appr), np.asarray(tip), np.asarray(pos),
                np.asarray(cen), idx)

    def _contact_centroid(self) -> np.ndarray:
        """Centroid of the authored contact points at the CURRENT pose (mj_forward done)."""
        if not self.tip_pts:
            return self.data.xpos[self.tips].mean(axis=0).copy()
        tot, n = np.zeros(3), 0
        for b, P in self.tip_pts.items():
            R = self.data.xmat[b].reshape(3, 3)
            tot += ((R @ P.T).T + self.data.xpos[b]).sum(axis=0)
            n += len(P)
        return tot / max(n, 1)

    @staticmethod
    def _velocity(pos: np.ndarray) -> np.ndarray:
        v = np.zeros_like(pos)
        if len(pos) >= 3:
            v[1:-1] = pos[2:] - pos[:-2]
        v[0] = pos[1] - pos[0]
        v[-1] = pos[-1] - pos[-2]
        return v

    def measure(self, qpos: np.ndarray, sub: int = 96,
                move_eps: float = 0.002) -> dict:
        out = {"arm_frac_up": None, "arm_mean_z": None,
               "arm_descend_up": None, "n_descend": None,
               "tip_frac_up": None, "tip_descend_up": None, "ee_moving_frac": None,
               "joint_sat": None,
               "n_frames": int(len(qpos)) if qpos is not None else None,
               "appr": None, "pos": None, "cen": None, "desc": None}
        if not self.ok or qpos is None or qpos.ndim != 2 or len(qpos) < 2:
            return out
        appr, tip, pos, cen, idx = self.trajectory(qpos, sub)
        good = np.linalg.norm(appr, axis=1) > 0.5
        if good.sum() < 2:
            return out
        out["arm_frac_up"] = float((appr[good, 2] > 0).mean())
        # Continuous companion to the fraction: -1 is straight down. Reported because a
        # fraction of 0 hides how decisively the endpoint points down.
        out["arm_mean_z"] = float(appr[good, 2].mean())
        out["tip_frac_up"] = float((tip[good, 2] > 0).mean())
        v = self._velocity(pos)
        speed = np.linalg.norm(v, axis=1)
        moving = (speed > move_eps) & good
        out["ee_moving_frac"] = float(moving.mean())
        # Descending: the reported failure is an endpoint pointing UP while the arm
        # travels DOWN, which for a table-top task is the strange movement described.
        desc = moving & (v[:, 2] < -move_eps)
        if desc.sum() >= 2:
            out["arm_descend_up"] = float((appr[desc, 2] > 0).mean())
            out["tip_descend_up"] = float((tip[desc, 2] > 0).mean())
            out["n_descend"] = int(desc.sum())
        # Handed out so the SOURCE can be read on exactly these frames. Comparing the
        # target's statistic against one computed over the source's OWN descending frames
        # was wrong: two robots with different arms do not descend at the same moments, so
        # the difference subtracted one population of frames from another.
        out["desc"] = desc
        n = min(self.model.nq, qpos.shape[1])
        q = qpos[idx][:, :n]
        lim = self.lim[:n]
        if lim.any():
            span = self.hi[:n] - self.lo[:n]
            tol = 0.01 * np.where(span > 0, span, 1.0)
            hit = ((q <= self.lo[:n] + tol) | (q >= self.hi[:n] - tol)) & lim
            out["joint_sat"] = float(hit.mean())
        out["appr"] = appr
        out["pos"] = pos
        out["cen"] = cen
        return out


_PROBE_CACHE: dict = {}


def _probe(name: str):
    p = _PROBE_CACHE.get(name)
    if p is None:
        p = _PROBE_CACHE[name] = FkProbe(name)
    return p


def _source_reference(cei_root: str, ep: str, inner: str, sub: int) -> dict | None:
    """The SOURCE demonstration's endpoint direction, its grasp, and its own descents.

    The source is the reference for both arm-configuration checks:

    * the ANGLE between the two endpoint directions at the grasp, since the real robot
      grasped these objects successfully from that direction;
    * the same descend-while-pointing-up statistic, so that a task which genuinely
      requires it cancels. Judging the target alone cannot work -- tried twice, and both
      times it flagged episodes whose task needs the hand up. If the source does the same
      thing, it is the task; only an EXCESS over the source is a retargeting defect.

    The grasp comes from ``gripper_position`` (verified: one open->closed transition at
    frame 65 of 199, closing to 0.828).
    """
    try:
        j = Path(cei_root) / ep / inner / f"{inner}.json"
        frames = json.loads(j.read_text()).get("frames") or []
        q = np.asarray([f["qpos"] for f in frames if f.get("qpos")], dtype=float)
        if q.ndim != 2 or len(q) < 2:
            return None
        probe = _probe(SOURCE_EMBODIMENT)
        appr, _, pos, cen, idx = probe.trajectory(q, sub)
        v = probe._velocity(pos)
        speed = np.linalg.norm(v, axis=1)
        good = np.linalg.norm(appr, axis=1) > 0.5
        desc = (speed > 0.002) & (v[:, 2] < -0.002) & good
        src_desc_up = (float((appr[desc, 2] > 0).mean()) if desc.sum() >= 2 else None)
        grip = np.asarray([f.get("gripper_position") for f in frames
                           if f.get("qpos")], dtype=float)
        closed = None
        if len(grip) == len(q) and np.isfinite(grip).all():
            lo, hi = float(np.nanmin(grip)), float(np.nanmax(grip))
            if hi - lo > 0.05:
                closed = grip[idx] > lo + 0.5 * (hi - lo)
        # The grasp BOUNDARIES: where contact starts and where it is released. Those
        # are the two moments the hand is provably at the object, so they are where an
        # end-effector placement offset actually matters -- as opposed to mid-reach,
        # where a few centimetres are harmless.
        g_edges = []
        if closed is not None:
            ci = np.flatnonzero(closed)
            if len(ci):
                g_edges = sorted({int(ci[0]), int(ci[-1])})
        return {"appr": appr, "closed": closed, "idx": idx, "cen": cen,
                "g_edges": g_edges, "src_descend_up": src_desc_up,
                "src_frac_up": float((appr[good, 2] > 0).mean())}
    except Exception:
        return None


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", a, b), -1.0, 1.0)))


def _grasp_offset(cen: np.ndarray, ref: dict) -> dict:
    """How far the target's fingertips sit from the source gripper's pads AT THE GRASP.

    This is the measurement for the extrinsic/placement offset that silhouette IoU cannot
    see. IoU is computed over the whole arm, so a few centimetres at the fingertips barely
    move it -- but a few centimetres at the fingertips is exactly what makes the data
    noisy, because the hand then closes beside the object rather than on it.

    Evaluated at the START and END of the grasp, read from ``gripper_position``. At those
    two instants the real gripper is provably in contact with the object, so the source
    pads mark where the object IS. The target's fingertips should be in the same place;
    the distance between them is the placement error at the only moments it matters.

    Both are in the common robot-base frame -- verified, since the pads and the fingertip
    pads measure 14.4-25.7 mm apart at grasp across TEN embodiments, which is
    hand-geometry scale rather than frame-mismatch scale. Both sides are the AUTHORED
    CONTACT SURFACES; taking the link origins instead widens that to 23.7-58.3 mm, i.e.
    it adds more per-embodiment error than the signal being measured. The 3D form is
    independent of the camera, which is why it carries the global cutoff;
    ``projection_signal`` adds the image-space form for the visual reading only.
    """
    out = {"pad_tip_mm": None, "pad_tip_max_mm": None,
           "grasp_pts_tgt": None, "grasp_pts_src": None}
    edges = ref.get("g_edges") or []
    src_cen = ref.get("cen")
    if not edges or src_cen is None or cen is None:
        return out
    n = min(len(cen), len(src_cen))
    e = [i for i in edges if i < n]
    if not e:
        return out
    d = [float(np.linalg.norm(cen[i] - src_cen[i])) * 1000.0 for i in e]
    out["pad_tip_mm"] = float(np.mean(d))
    out["pad_tip_max_mm"] = float(np.max(d))
    out["grasp_pts_tgt"] = [cen[i].tolist() for i in e]
    out["grasp_pts_src"] = [src_cen[i].tolist() for i in e]
    return out


def _load_camera(it: dict):
    """(T_cam_in_root, Intrinsics) for this item's camera, or None."""
    from spaces.extrinsic.camera import Intrinsics
    cands = [layout.extrinsic_json(Path(it["inter_root"]),
                                   Path(it["ep"]) / it["inner"], it["camera"]),
             Path(it["cei_root"]) / f"{it['camera']}_ext_param" / "extrinsic.json"]
    for p in cands:
        try:
            e = json.loads(p.read_text())
            T = np.asarray(e["T_cam_in_urdf_root"], dtype=float)
            k = e["intrinsics"]
            return T, Intrinsics(**{f: k[f] for f in
                                    ("fx", "fy", "cx", "cy", "width", "height")})
        except Exception:
            continue
    return None


def projection_signal(it: dict) -> dict:
    """Pixel gap between the SOURCE gripper pad and the TARGET fingertips, both projected
    through this camera's fitted extrinsic, at the start and end of the grasp.

    Why this is the measurement for a constant grasp offset. Silhouette IoU is computed
    over the whole arm, so centimetres at the fingertips barely move it -- and the whole
    arm is not what matters. At the two instants the grasp opens and closes, the real
    gripper is provably in contact, so the source pads mark where the object IS. Project
    the pads and the target's fingertips through the same camera, and the gap between them
    is the misplacement a reviewer sees in the composite: the hand closing beside the
    object instead of on it.

    In PIXELS rather than millimetres because that is the quantity that reads as wrong in
    the rendered result -- the same 20 mm matters far more for a near camera than a distant
    one, and projecting through the fitted extrinsic accounts for that automatically. The
    metric distance is still reported as ``pad_tip_mm``, but does not flag.

    Measured on a good episode across seven embodiments: 7-15 px (25-40 mm).
    """
    out = {"pad_tip_px": None, "pad_tip_px_max": None}
    tgt_pts, src_pts = it.get("grasp_pts_tgt"), it.get("grasp_pts_src")
    if not tgt_pts or not src_pts:
        return out
    cam = _load_camera(it)
    if cam is None:
        return out
    T, K = cam
    from spaces.extrinsic.camera import project_points_numpy
    try:
        uv_t, ok_t = project_points_numpy(np.asarray(tgt_pts, dtype=float), T, K)
        uv_s, ok_s = project_points_numpy(np.asarray(src_pts, dtype=float), T, K)
    except Exception:
        return out
    good = np.asarray(ok_t) & np.asarray(ok_s)
    if not good.any():
        return out                  # behind the camera: no evidence either way
    d = np.linalg.norm(uv_t[good] - uv_s[good], axis=1)
    out["pad_tip_px"] = float(np.mean(d))
    out["pad_tip_px_max"] = float(np.max(d))
    return out


def _source_on_frames(ref: dict, desc: np.ndarray) -> dict:
    """The SOURCE end-effector's orientation on the TARGET's descending frames.

    The precondition for flagging a strange arm configuration: before saying the target's
    endpoint points up while descending, check what the ORIGINAL end-effector was doing at
    those same moments. If it was pointing up too, the demonstration calls for it and the
    retarget is only reproducing the task.

    Frame-matched deliberately. The earlier version compared against a source statistic
    taken over the SOURCE's own descending frames, which are different frames, so the
    difference could be nonzero on perfectly good data.
    """
    out = {"src_descend_up_same": None, "n_descend_shared": None}
    src = ref.get("appr")
    if src is None or desc is None:
        return out
    n = min(len(src), len(desc))
    d = desc[:n]
    if d.sum() < 2:
        return out
    a = src[:n][d]
    good = np.linalg.norm(a, axis=1) > 0.5
    if good.sum() < 2:
        return out
    out["src_descend_up_same"] = float((a[good, 2] > 0).mean())
    out["n_descend_shared"] = int(good.sum())
    return out


def _compare_to_source(appr: np.ndarray, ref: dict) -> dict:
    """Per-frame target-vs-source approach disagreement, weighted to the grasp."""
    out = {"src_angle_mean": None, "src_angle_p90": None, "src_angle_grasp": None,
           "src_angle_approach": None, "n_grasp": None, "src_descend_up": None,
           "src_frac_up": None, "descend_up_excess": None}
    out["src_descend_up"] = ref.get("src_descend_up")
    out["src_frac_up"] = ref.get("src_frac_up")
    src = ref["appr"]
    n = min(len(appr), len(src))
    if n < 2:
        return out
    appr, src = appr[:n], src[:n]
    good = (np.linalg.norm(appr, axis=1) > 0.5) & (np.linalg.norm(src, axis=1) > 0.5)
    if good.sum() < 2:
        return out
    ang = np.full(n, np.nan)
    ang[good] = _angle_deg(appr[good], src[good])
    out["src_angle_mean"] = float(np.nanmean(ang))
    out["src_angle_p90"] = float(np.nanpercentile(ang, 90))
    closed = ref.get("closed")
    if closed is not None and len(closed) >= n:
        closed = closed[:n]
        gr = closed & good
        if gr.sum() >= 2:
            out["src_angle_grasp"] = float(np.nanmean(ang[gr]))
            out["n_grasp"] = int(gr.sum())
        # The reach INTO the first grasp: where a wrong orientation means the hand
        # never had a chance of taking the object.
        first = np.flatnonzero(closed)
        if len(first):
            lo = max(0, int(first[0]) - max(3, n // 10))
            win = np.zeros(n, dtype=bool)
            win[lo:int(first[0]) + 1] = True
            win &= good
            if win.sum() >= 2:
                out["src_angle_approach"] = float(np.nanmean(ang[win]))
    return out


def _fk_chunk(arg):
    """FK for a batch of episodes of ONE target, inside a worker process."""
    target, inter_root, cei_root, keys, sub, want_source = arg
    try:
        probe = _probe(target)
    except Exception as exc:
        return target, {}, f"{type(exc).__name__}: {exc}"
    if not probe.ok:
        return target, {}, "no ee_link/fingertip links"
    out = {}
    for ep, inner in keys:
        q = None
        try:
            q = np.load(Path(inter_root) / ep / inner / "aligned" / target
                        / f"{inner}.qpos.npy")
        except Exception:
            pass
        m = probe.measure(q, sub) if q is not None else {}
        appr = m.pop("appr", None)
        cen = m.pop("cen", None)
        desc = m.pop("desc", None)
        m.pop("pos", None)
        if want_source and appr is not None:
            ref = _source_reference(cei_root, ep, inner, sub)
            if ref is not None:
                c = _compare_to_source(appr, ref)
                c.update(_grasp_offset(cen, ref))
                c.update(_source_on_frames(ref, desc))
                # the raw frame numbers, so the projection pass can index the masks
                gi = ref.get("idx")
                c["grasp_edge_frames"] = [int(gi[i]) for i in (ref.get("g_edges") or [])
                                          if i < len(gi)]
                # Only the EXCESS over the source is a defect: if the source also
                # descends while pointing up, the task requires it.
                if (m.get("arm_descend_up") is not None
                        and c.get("src_descend_up_same") is not None):
                    c["descend_up_excess"] = (m["arm_descend_up"]
                                              - c["src_descend_up_same"])
                m.update(c)
        out[f"{ep}\t{inner}"] = m
    return target, out, None


# ── 3. pixel-space end-effector offset ───────────────────────────────────────
# The offset a reviewer actually sees, measured on the IMAGES rather than on kinematics.
#
# Why not the 3D/FK version above (pad_tip_px, kept as context): it compares the
# source gripper's link origins with the target's fingertip link origins and projects
# both through the SAME extrinsic. Measured consequences: on one good episode it spans
# 7.8-41.4 px across (target, camera) purely from hand geometry and camera distance --
# more than the 30 px cutoff -- while corrupting the fitted extrinsic by 40 cm moves it
# only 12.8 -> 23.8 px, i.e. below the cutoff. It sorts by embodiment, and it cannot see
# a misregistration at all, because an extrinsic error moves both point sets together.
#
# The pixel-space version compares what was RENDERED with what was RECORDED:
#   real   the SAM3 mask of the real robot in the source video
#   synth  the target robot's own silhouette from the robot-only render
# and reports the translation that best puts the synthetic hand onto the real gripper,
# inside a window around the grasp. Because the synthetic side is the actual render, it
# sees the whole chain -- extrinsic, bind pose, retargeted qpos, renderer conventions --
# and it needs no MJCF for the target, so it also covers embodiments whose model is not
# in the checkout (where the FK pass silently measures nothing).
_SRC_GRASP_CACHE: dict = {}
_SRC_QPOS_CACHE: dict = {}
_EXT_PIXEL_CACHE: dict = {}


def _source_qpos(cei_root: str, ep: str, inner: str):
    """The source episode's qpos, cached per episode (each has up to 20 items)."""
    key = (cei_root, ep, inner)
    if key not in _SRC_QPOS_CACHE:
        try:
            frames = json.loads((Path(cei_root) / ep / inner
                                 / f"{inner}.json").read_text()).get("frames") or []
            q = np.asarray([f["qpos"] for f in frames if f.get("qpos")], dtype=float)
            _SRC_QPOS_CACHE[key] = q if q.ndim == 2 and len(q) else None
        except Exception:
            _SRC_QPOS_CACHE[key] = None
    return _SRC_QPOS_CACHE[key]


def _source_grasp_frames(cei_root: str, ep: str, inner: str) -> list:
    """[(frame, pad points in the root frame)] at the START and END of the grasp.

    Read from the SOURCE episode only -- ``gripper_position`` for the two instants the
    real gripper is provably in contact, and the source MJCF's authored pad points for
    where its pads are then. Independent of the target embodiment, hence shared by every
    (target, camera) of the episode and cached.
    """
    key = (cei_root, ep, inner)
    if key in _SRC_GRASP_CACHE:
        return _SRC_GRASP_CACHE[key]
    got: list = []
    try:
        j = Path(cei_root) / ep / inner / f"{inner}.json"
        frames = json.loads(j.read_text()).get("frames") or []
        rows = [(f["qpos"], f.get("gripper_position")) for f in frames if f.get("qpos")]
        q = np.asarray([r[0] for r in rows], dtype=float)
        grip = np.asarray([np.nan if r[1] is None else r[1] for r in rows], dtype=float)
        if len(q) >= 2 and np.isfinite(grip).all():
            lo, hi = float(grip.min()), float(grip.max())
            if hi - lo > 0.05:
                closed = np.flatnonzero(grip > lo + 0.5 * (hi - lo))
                if len(closed):
                    probe = _probe(SOURCE_EMBODIMENT)
                    for t in sorted({int(closed[0]), int(closed[-1])}):
                        pts = probe.contact_world(q[t])
                        if pts is not None:
                            got.append((t, pts))
    except Exception:
        got = []
    _SRC_GRASP_CACHE[key] = got
    return got


def _align_shift(syn: np.ndarray, real: np.ndarray, c, radius: int, search: int):
    """The translation that best puts ``syn`` onto ``real`` inside a window around ``c``.

    A window, because the measurement has to be LOCAL to the gripper: silhouette IoU over
    the whole arm is what already misses this, and both silhouettes are contaminated
    elsewhere -- DROID's SAM3 masks carry the mounting rail and the operator, and the
    render carries stray Gaussians (measured: the pixel farthest from the robot base is
    the image corner in BOTH, which is why a "distal region" localiser does not work).

    Normalised cross-correlation over the window, argmax = the shift. Verified against
    injected displacements: recovered to within 1 px.
    """
    import cv2
    H, W = real.shape
    x0, x1 = int(max(0, round(c[0]) - radius)), int(min(W, round(c[0]) + radius))
    y0, y1 = int(max(0, round(c[1]) - radius)), int(min(H, round(c[1]) + radius))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    tmpl = real[y0:y1, x0:x1].astype(np.float32)
    if tmpl.sum() < 100:
        return None                          # no real gripper here to align to
    # the search area: the window grown by `search` in every direction, clipped
    sx0, sx1 = max(0, x0 - search), min(W, x1 + search)
    sy0, sy1 = max(0, y0 - search), min(H, y1 + search)
    area = syn[sy0:sy1, sx0:sx1].astype(np.float32)
    if area.shape[0] <= tmpl.shape[0] or area.shape[1] <= tmpl.shape[1]:
        return None
    if area.sum() < 100:
        return None                          # nothing rendered near the grasp
    res = cv2.matchTemplate(area, tmpl, cv2.TM_CCORR_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    # loc is where the template sits in `area`; dx/dy is how far syn must move to get there
    dx = (x0 - sx0) - loc[0]
    dy = (y0 - sy0) - loc[1]
    t = tmpl > 0
    sh = np.roll(np.roll(syn, dy, axis=0), dx, axis=1)[y0:y1, x0:x1].astype(bool)
    iou = float((sh & t).sum()) / max(1, int((sh | t).sum()))
    # Coverage AS RENDERED, i.e. at zero shift. The alignment above is deliberately
    # forgiving -- it slides the hand to its best possible fit, so it under-reports what
    # the viewer sees -- while this is the overlap actually on screen: what fraction of the
    # real gripper the rendered hand covers where it truly sits. A hand that is offset
    # reads low here even when the best-fit shift looks modest.
    at0 = syn[y0:y1, x0:x1].astype(bool)
    cover = float((at0 & t).sum()) / max(1, int(t.sum()))
    return int(dx), int(dy), float(score), iou, cover


def _extrinsic_pixel_signal(it: dict) -> dict:
    """Is the fitted extrinsic aligned AT THE GRIPPER, in pixel space?

    A separate error source from retargeting, and invisible to ``pad_tip_mm``, which is
    camera-free. The fitter maximises silhouette IoU over the WHOLE ARM, which the big
    links dominate, so a pose can score respectably while the gripper -- the only part that
    matters at the grasp -- sits off the real one. Measured on a real episode: whole-arm
    IoU 0.61-0.65 on ext1 while 38 % of the projected gripper fell outside the SAM3 mask.

    Source-only: the SOURCE robot's own geometry, at the RECORDED joints, projected through
    THIS episode's extrinsic, against the real mask. So it is independent of the target
    embodiment and of the render -- a property of the recording and its calibration, shared
    by every target rendered from it.

        ext_gripper_cover  fraction of the projected GRIPPER silhouette inside the mask
        ext_arm_cover      the same for the whole robot, so "off at the gripper" can be
                           told apart from "off everywhere" (which extrinsic_low_iou has)
        ext_gripper_deficit  arm cover - gripper cover
        ext_arm_iou        whole-arm IoU, for continuity with the fitter's own number

    Cover rather than IoU for the gripper: a window around it necessarily contains forearm
    and rail, which are mask but not gripper, so an IoU there is diluted by the mask side
    (measured 0.17-0.45 on a good episode) while cover asks the question that matters --
    is the predicted gripper on the robot at all.
    """
    import cv2
    out = {"ext_gripper_cover": None, "ext_arm_cover": None, "ext_arm_iou": None,
           "ext_gripper_deficit": None, "ext_gripper_px": None}
    edges = _source_grasp_frames(it["cei_root"], it["ep"], it["inner"])
    cam = _load_camera(it)
    if not edges or cam is None:
        return out
    T, K = cam
    rel = Path(it["ep"]) / it["inner"]
    mdir = layout.mask_dir(Path(it["inter_root"]), rel, it["camera"])
    masks = sorted(mdir.glob("*.png")) if mdir.is_dir() else []
    if not masks:
        return out
    try:
        probe = _probe(SOURCE_EMBODIMENT)
    except Exception:
        return out
    q = _source_qpos(it["cei_root"], it["ep"], it["inner"])
    if q is None:
        return out
    gcov, acov, aiou, dpx = [], [], [], []
    for t, _pts in edges:
        if t >= len(masks) or t >= len(q):
            continue
        mk = cv2.imread(str(masks[t]), cv2.IMREAD_GRAYSCALE)
        if mk is None:
            continue
        A = probe.silhouette(q[t], T, K)
        G = probe.silhouette(q[t], T, K, gripper_only=True)
        if mk.shape != A.shape:
            mk = cv2.resize(mk, (A.shape[1], A.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
        R = (mk > 8).astype(np.uint8)
        if A.sum() < 50 or G.sum() < 20 or R.sum() < 200:
            continue
        acov.append(float((A & R).sum()) / float(A.sum()))
        aiou.append(float((A & R).sum()) / max(1.0, float((A | R).sum())))
        gcov.append(float((G & R).sum()) / float(G.sum()))
        # how far the predicted gripper is from the mask it should sit on, for scale
        if (G & R).sum() < G.sum():
            dt = cv2.distanceTransform(1 - R, cv2.DIST_L2, 3)
            dpx.append(float(dt[G > 0].mean()))
        else:
            dpx.append(0.0)
    if gcov:
        # the BEST edge: flag only when even the most favourable frame is bad, so one
        # frame where SAM3 dropped the arm cannot condemn an episode
        out["ext_gripper_cover"] = float(np.max(gcov))
        out["ext_arm_cover"] = float(np.max(acov))
        out["ext_arm_iou"] = float(np.max(aiou))
        out["ext_gripper_deficit"] = out["ext_arm_cover"] - out["ext_gripper_cover"]
        out["ext_gripper_px"] = float(np.min(dpx))
    return out


def pixel_offset_signal(it: dict) -> dict:
    """How far the RENDERED target hand sits from the REAL gripper, in pixels.

    Per grasp edge: the SAM3 mask is the real robot, the robot-only render is the target
    robot, and the reported shift is what would put the second onto the first near the
    grasp. ``seed_off_mask_px`` is the sanity gate -- the projected source pads should
    land ON the SAM3 mask (measured 2-3 px on a good episode); if they do not, this
    episode's extrinsic or source FK is itself wrong and the shift means little.
    """
    import cv2
    out = {"grasp_shift_px": None, "grasp_shift_px_max": None, "grasp_shift_dx": None,
           "grasp_shift_dy": None, "grasp_shift_iou": None, "grasp_cover": None,
           "seed_off_mask_px": None,
           "seed_off_mask_px_max": None, "grasp_shift_frames": None,
           "grasp_shift_saturated": None, "pixel_note": None}
    edges = _source_grasp_frames(it["cei_root"], it["ep"], it["inner"])
    if not edges:
        out["pixel_note"] = "no grasp detected in gripper_position"
        return out
    cam = _load_camera(it)
    if cam is None:
        out["pixel_note"] = "no extrinsic for this camera"
        return out
    T, K = cam
    from spaces.extrinsic.camera import project_points_numpy
    rel = Path(it["ep"]) / it["inner"]
    rd = layout.render_dir(Path(it["inter_root"]), rel, it["target"], it["camera"])
    robot = rd / "videos" / f"cei_{it['camera']}_deform_robot.mp4"
    mdir = layout.mask_dir(Path(it["inter_root"]), rel, it["camera"])
    masks = sorted(mdir.glob("*.png")) if mdir.is_dir() else []
    if not masks:
        out["pixel_note"] = "no SAM3 masks"
        return out
    if not (robot.is_file() and video_integrity(robot)["ok"]):
        out["pixel_note"] = "no usable robot-only render"
        return out
    cap = cv2.VideoCapture(str(robot))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        shifts, ious, offs, used, dxy, covers = [], [], [], [], [], []
        for t, pts in edges:
            if t >= total or t >= len(masks):
                continue
            uv, ok = project_points_numpy(pts, T, K)
            if not np.asarray(ok).any():
                continue
            seed = uv[np.asarray(ok)].mean(axis=0)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            got, fr = cap.read()
            if not got:
                continue
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            mk = cv2.imread(str(masks[t]), cv2.IMREAD_GRAYSCALE)
            if mk is None:
                continue
            if mk.shape != g.shape:
                mk = cv2.resize(mk, (g.shape[1], g.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
            syn = (g > 25).astype(np.uint8)
            real = (mk > 8).astype(np.uint8)
            if syn.sum() < 200 or real.sum() < 200:
                continue
            dt = cv2.distanceTransform(1 - real, cv2.DIST_L2, 3)
            sx = int(np.clip(round(seed[0]), 0, real.shape[1] - 1))
            sy = int(np.clip(round(seed[1]), 0, real.shape[0] - 1))
            offs.append(float(dt[sy, sx]))
            r = _align_shift(syn, real, seed, it.get("grasp_window_px", 90),
                             it.get("grasp_search_px", 70))
            if r is None:
                continue
            dx, dy, _score, iou, cover = r
            shifts.append(float(np.hypot(dx, dy)))
            dxy.append((dx, dy))
            ious.append(iou)
            covers.append(cover)
            used.append(int(t))
        if shifts:
            out["grasp_shift_px"] = float(np.mean(shifts))
            out["grasp_shift_px_max"] = float(np.max(shifts))
            j = int(np.argmax(shifts))
            out["grasp_shift_dx"], out["grasp_shift_dy"] = dxy[j]
            out["grasp_shift_iou"] = float(np.median(ious))
            out["grasp_cover"] = float(np.median(covers)) if covers else None
            out["grasp_shift_frames"] = used
            # A shift AT the search limit is a lower bound, not a measurement: the true
            # offset is at least this. It still flags (the rule is one-sided), but a
            # consumer must not read the number as precise.
            lim = int(it.get("grasp_search_px", 70)) - 1
            out["grasp_shift_saturated"] = bool(
                max(abs(d[0]) for d in dxy) >= lim or max(abs(d[1]) for d in dxy) >= lim)
        elif out["pixel_note"] is None:
            out["pixel_note"] = "no grasp frame could be aligned"
        if offs:
            # The MINIMUM across the grasp edges, not the maximum. SAM3 does drop the arm
            # on individual frames (that is why obtain_mask re-prompts at several), and one
            # dropped frame puts the projected pads far "outside" a mask that simply is not
            # there. Requiring EVERY measured edge to be off-mask costs nothing on a real
            # registration error, which persists across the episode. The max is reported.
            out["seed_off_mask_px"] = float(np.min(offs))
            out["seed_off_mask_px_max"] = float(np.max(offs))
    finally:
        cap.release()
    return out


def _group_cutoffs(values: dict, min_items: int, floor: float, sigmas: float,
                   flag_pct: float = 0.0) -> tuple:
    """Per (target, camera): the baseline shift, its robust sigma, and the cutoff.

    Both are properties of the group rather than guesses. The BASELINE is the median,
    because two different hands never project onto each other exactly and that constant is
    geometry. The CUTOFF is ``sigmas`` MAD-based sigmas of the group, floored: how far the
    shift wanders between episodes of the SAME (target, camera) depends on the hand's pose
    at the grasp, its distance from the camera and the mask's quality, so a broad group
    must not be judged at a tight group's cutoff -- and a tight group must not flag on a
    few pixels of jitter, hence the floor.

    ``flag_pct`` inverts the question. Rather than choosing a pixel cutoff and discovering
    the rate, name the RATE -- "flag the worst 8 % of every group" -- and the cutoff is
    that group's percentile. Use it when you know roughly how much of the data is bad, or
    when the pixel cutoffs keep landing wrong; it is the only form of this knob whose units
    are the thing being asked for. The cost is honest and unavoidable: a quantile flags its
    share whether or not the data deserves it, so on a clean group it flags clean episodes.
    It only ever TIGHTENS (``min`` with the sigma cutoff), so it cannot let a gross offset
    through.

    A group under ``min_items`` gets neither: a median from three episodes is worse than
    no median, so those items are left to the absolute floor.
    """
    base, cut, sig = {}, {}, {}
    for k, v in values.items():
        if len(v) < min_items:
            continue
        arr = np.asarray(v, dtype=float)
        med = float(np.median(arr))
        sigma = 1.4826 * float(np.median(np.abs(arr - med)))
        base[k], sig[k] = med, sigma
        # sigmas <= 0 disables the adaptive term, leaving the FLAT floor. That is not just
        # a convenience: MAD assumes most of the group is good. Where a substantial share
        # of a (target, camera) is genuinely bad the sigma inflates, the cutoff widens, and
        # the rule hides the very episodes it exists to catch -- the same trap that made a
        # dataset-wide z-score useless for brightness. A flat floor cannot do that.
        c = max(float(floor), float(sigmas) * sigma) if sigmas > 0 else float(floor)
        if flag_pct and flag_pct > 0:
            q = float(np.percentile(arr - med, 100.0 - float(flag_pct)))
            c = min(c, q)
        cut[k] = c
    return base, cut, sig


def _group_median_sigma(values: dict, min_items: int) -> tuple:
    """Median and robust sigma per group, for a measure judged from BELOW.

    Same statistics as ``_group_cutoffs`` (median + MAD, so the bad episodes being looked
    for cannot inflate the cutoff meant to catch them), separated out because coverage is
    worse when it is SMALL: its cutoff is a floor under the group, not a ceiling over it.
    """
    med, sig = {}, {}
    for k, v in values.items():
        if len(v) < min_items:
            continue
        arr = np.asarray(v, dtype=float)
        m = float(np.median(arr))
        med[k] = m
        sig[k] = 1.4826 * float(np.median(np.abs(arr - m)))
    return med, sig


def _pixel_chunk(arg):
    """The pixel-space passes for a batch of items, inside a worker process."""
    items, window, search = arg
    out = []
    for it in items:
        j = dict(it)
        j["grasp_window_px"], j["grasp_search_px"] = window, search
        try:
            sig = pixel_offset_signal(j)
        except Exception as exc:
            sig = {"pixel_note": f"{type(exc).__name__}: {exc}"}
        # target-independent, so computed once per (episode, camera) rather than once per
        # (episode, target, camera) -- ten targets share one answer
        key = (it["ep"], it["inner"], it["camera"])
        if key not in _EXT_PIXEL_CACHE:
            try:
                _EXT_PIXEL_CACHE[key] = _extrinsic_pixel_signal(j)
            except Exception:
                _EXT_PIXEL_CACHE[key] = {}
        sig.update(_EXT_PIXEL_CACHE[key])
        out.append(sig)
    return out


# ── reporting ────────────────────────────────────────────────────────────────
def pct(vals, qs=(1, 5, 25, 50, 75, 95, 99)) -> str:
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if not len(v):
        return "no data"
    return "  ".join(f"p{q}={np.percentile(v, q):.3f}" for q in qs) + f"   n={len(v)}"


def main() -> int:
    global SOURCE_EMBODIMENT          # set from --source below
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final_root", nargs="+", default=None,
                    help="deliverable roots (default: every data/*_cei_final)")
    # mode 1
    ap.add_argument("--min_iou", type=float, default=0.45)
    ap.add_argument("--flag_kept_initial", action="store_true")
    # mode 2
    ap.add_argument("--max_descend_up_excess", type=float, default=0.15,
                    help="flag arm_descend_up when the fraction of DESCENDING frames "
                         "whose arm endpoint points UP exceeds the SOURCE's by this "
                         "much. Net of the source, so a task that needs the hand up "
                         "does not count. Measured from a rigid wrist axis, not the "
                         "fingertip centroid, which moves with finger curl.")
    ap.add_argument("--no_check_source", action="store_true",
                    help="skip the source comparison. It is ON by default because it "
                         "is the only task-agnostic arm-configuration signal; the cost "
                         "is one source-episode JSON read per episode.")
    ap.add_argument("--fk_frames", type=int, default=96,
                    help="frames sampled for FK; needs to be high enough that the "
                         "velocity estimate is meaningful")
    ap.add_argument("--max_src_descend_up", type=float, default=0.20,
                    help="refuse to flag arm_descend_up when the SOURCE end-effector was "
                         "itself pointing up on more than this fraction of the SAME "
                         "descending frames — the demonstration calls for it, so the "
                         "retarget is not at fault")
    # mode 3: the end-effector offset, measured in PIXEL SPACE on the images
    ap.add_argument("--no_pixel_offset", action="store_true",
                    help="skip the pixel-space offset check. It is ON by default: it is "
                         "the only measure of the offset a reviewer actually sees, since "
                         "it compares the RENDERED target hand with the RECORDED real "
                         "gripper. Costs one decoded frame per grasp edge (2 per item).")
    ap.add_argument("--max_grasp_shift_excess_px", type=float, default=40.0,
                    help="the offset cutoff, in pixels over the median of the same "
                         "(target, camera). Flat by default, which is the setting that "
                         "held up in use; --grasp_shift_sigmas turns it into a floor under "
                         "an adaptive cutoff instead.")
    ap.add_argument("--grasp_shift_sigmas", type=float, default=0.0,
                    help="0 (default) = OFF: the cutoff is the flat "
                         "--max_grasp_shift_excess_px. Above 0 it becomes "
                         "max(floor, this x the group's robust sigma), which adapts to how "
                         "much a (target, camera) naturally wanders — but MAD assumes most "
                         "of the group is GOOD, so where a real share of a group is bad the "
                         "sigma inflates and the cutoff hides them. That is why it is off: "
                         "the adaptive settings measurably under-flagged.")
    ap.add_argument("--grasp_shift_stat", choices=("max", "mean"), default="max",
                    help="which statistic over the grasp edges the rule judges: 'max' "
                         "(default) is the stricter reading and what worked in use; 'mean' "
                         "is less sensitive to a single bad edge frame, at the cost of "
                         "missing an offset that only shows at one end of the grasp. Both "
                         "are always reported.")
    ap.add_argument("--min_ext_gripper_cover", type=float, default=0.40,
                    help="flag extrinsic_gripper_misaligned when this fraction or less of "
                         "the projected SOURCE gripper falls inside the real SAM3 mask at "
                         "its best grasp edge. This is the EXTRINSIC's error at the "
                         "gripper, in pixel space, and it is invisible to the millimetre "
                         "rule (camera-free) and under-weighted by the fitter, which "
                         "maximises WHOLE-ARM IoU -- measured on a real episode, ext1 "
                         "scored 0.61-0.65 arm IoU while 38%% of its gripper fell outside "
                         "the mask. Source-only, so it is a property of the recording and "
                         "its calibration, shared by every target. The mask includes rail "
                         "and operator, which only ever INFLATES cover, so a low value is "
                         "strong evidence rather than noise.")
    ap.add_argument("--max_pad_tip_mm", type=float, default=50.0,
                    help="flag grasp_pad_offset when the TARGET fingertip pads sit this "
                         "many MILLIMETRES from the SOURCE gripper pads at a grasp edge. "
                         "Measured between the AUTHORED CONTACT SURFACES, not link "
                         "origins, which is what makes one global number work: across ten "
                         "targets on a good episode it spans 14.4-25.7 mm (surfaces) "
                         "against 23.7-58.3 mm (origins). Camera-free, so unlike the pixel "
                         "rules it needs no per-(target, camera) baseline — and therefore "
                         "cannot be blinded by a group that is mostly bad. 50 is ~2x the "
                         "worst good value measured.")
    ap.add_argument("--grasp_cover_sigmas", type=float, default=3.0,
                    help="how many robust sigmas BELOW its (target, camera) median a "
                         "coverage counts as no-contact, on top of the absolute "
                         "--min_grasp_cover floor. Separate from --grasp_shift_sigmas "
                         "because that one is off by default and a shared 0 would collapse "
                         "this cutoff onto the median. 0 = absolute floor only.")
    ap.add_argument("--min_grasp_cover", type=float, default=0.25,
                    help="flag grasp_no_contact when the rendered hand covers less than "
                         "this fraction of the real gripper's region WHERE IT ACTUALLY "
                         "SITS (zero shift). This is the rule for 'the hand is not on the "
                         "object at all', which the shift rule can miss: the alignment "
                         "finds the hand's best placement, so a hand beside the object "
                         "aligns well a few tens of pixels away. Used as a floor under "
                         "max(this, group median - sigmas x group sigma), so an "
                         "embodiment whose coverage is uniformly poor cannot normalise "
                         "itself into looking fine.")
    ap.add_argument("--grasp_shift_flag_pct", type=float, default=0.0,
                    help="INVERT the knob: instead of a pixel cutoff, name the RATE — "
                         "e.g. 8 flags the worst 8%% of every (target, camera) group, the "
                         "cutoff being that group's percentile. Use this when you know "
                         "roughly what fraction of the data is bad; it is the only form of "
                         "the knob whose units are what is actually being asked for. It "
                         "only ever tightens, never loosens. Honest cost: a quantile flags "
                         "its share whether the data deserves it or not, so on a clean "
                         "group it flags clean episodes. 0 = off.")
    ap.add_argument("--max_grasp_shift_px", type=float, default=100.0,
                    help="absolute cutoff on the raw shift, applied however small the "
                         "group is. Must stay well above any group's median, which is "
                         "geometry: the highest measured locally was 33 px. Setting it "
                         "near a median flags that whole embodiment.")
    ap.add_argument("--max_seed_off_mask_px", type=float, default=25.0,
                    help="flag extrinsic_gripper_offmask when the projected SOURCE "
                         "gripper pads land this far OUTSIDE the SAM3 mask at EVERY grasp "
                         "edge. The pads and the mask are the same physical gripper, so a "
                         "persistent gap means this episode's extrinsic is wrong where it "
                         "matters — which whole-arm IoU can miss. Measured 2-4 px on a "
                         "good episode.")
    ap.add_argument("--min_baseline_items", type=int, default=8,
                    help="(target, camera) groups smaller than this get no baseline, so "
                         "only the absolute floor applies — inventing a median from three "
                         "episodes would be worse than not flagging.")
    ap.add_argument("--grasp_window_px", type=int, default=90,
                    help="half-size of the window around the grasp the alignment is "
                         "measured in; big enough for the hand, small enough to exclude "
                         "the rail and the operator")
    ap.add_argument("--grasp_search_px", type=int, default=70,
                    help="how far the alignment may search; an offset beyond this reads "
                         "as the search limit rather than its true size")
    # plumbing
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=48,
                    help="THREADS for the IO-bound passes. Latency-bound.")
    ap.add_argument("--procs", type=int,
                    default=(int(os.environ.get("SPACES_FILTER_PROCS", "0"))
                             or (os.cpu_count() or 8)),
                    help="PROCESSES for the CPU-bound passes (FK).")
    ap.add_argument("--rescan", action="store_true",
                    help="rebuild the deliverable catalogue instead of reusing "
                         "<final_root>/_review_catalogue.json. The cache only knows the "
                         "deliverables that existed when it was written, so a tree the "
                         "pipeline has added renders to needs this — otherwise the new "
                         "items are never judged, and cei_to_lerobot then refuses them "
                         "as unjudged.")
    ap.add_argument("--validate_tags", action="store_true")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--source", default=SOURCE_EMBODIMENT, choices=sorted(EMBODIMENTS),
                    help="the robot in the SOURCE recordings, whose FK the source-side checks "
                         "use (grasp frames, source pads, descend-up baseline, extrinsic at the "
                         "gripper). franka_robotiq for DROID; a dexterous source's episodes "
                         "record its full joint vector, in its model's joint order.")
    # Thresholds change far more often than this code does, so they are settable in
    # the same YAML every other tool reads: put them under "scripts.filter_final_data"
    # in configs/spaces.yaml (or $SPACES_CONFIG). Command-line flags still win.
    apply_config(ap, "scripts.filter_final_data")
    a = ap.parse_args()
    # The worker pools fork after this, so they see it too.
    SOURCE_EMBODIMENT = a.source

    roots = ([Path(r) for r in a.final_root] if a.final_root
             else sorted(Path("data").glob("*_cei_final")))
    roots = [r for r in roots if r.is_dir()]
    if not roots:
        print("FATAL: no *_cei_final roots found; pass --final_root", file=sys.stderr)
        return 1

    t0 = time.monotonic()
    cat = Catalogue(roots, workers=a.workers, use_cache=not a.rescan)
    cat.build()
    items = cat.items[: a.limit] if a.limit else cat.items
    if not items:
        print("FATAL: no deliverables found", file=sys.stderr)
        return 1
    print(f"[filter] {len(items)} deliverable(s)   [{time.monotonic() - t0:.1f}s]",
          flush=True)

    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for it, sig in zip(items, pool.map(integrity_signal, items)):
            it.update(sig)
        bad = [i for i in items if i.get("video_ok") is False]
        print(f"[filter] container integrity: {len(bad)} of {len(items)} unreadable "
              f"[{time.monotonic() - t0:.1f}s]", flush=True)
        for i in bad[:20]:
            print(f"    {i['video_problem']:26s} {i['target']}/{i['ep']}/"
                  f"{i['camera']}.mp4", flush=True)
        if len(bad) > 20:
            print(f"    … and {len(bad) - 20} more (all in the report)", flush=True)
        for it, sig in zip(items, pool.map(extrinsic_signal, items)):
            it.update(sig)
    print(f"[filter] extrinsic read   [{time.monotonic() - t0:.1f}s]", flush=True)

    # ── FK: a process pool across every target at once ──────────────────────
    fk_jobs, per_ep_index = [], {}
    by_target: dict = defaultdict(list)
    for it in items:
        by_target[it["target"]].append(it)
    for tgt, group in by_target.items():
        if tgt not in EMBODIMENTS:
            print(f"[filter] {tgt}: not a registered embodiment — FK skipped",
                  file=sys.stderr)
            continue
        per_ep: dict = {}
        for it in group:
            per_ep.setdefault((it["ep"], it["inner"]), []).append(it)
        per_ep_index[tgt] = per_ep
        keys = list(per_ep)
        n_chunks = max(1, min(len(keys), a.procs * 4))
        size = max(1, (len(keys) + n_chunks - 1) // n_chunks)
        for i in range(0, len(keys), size):
            fk_jobs.append((tgt, group[0]["inter_root"], group[0]["cei_root"],
                            keys[i:i + size], a.fk_frames, (not a.no_check_source)))
    if fk_jobs:
        n_eps = sum(len(j[3]) for j in fk_jobs)
        print(f"[filter] FK: {n_eps} episode-target(s) in {len(fk_jobs)} chunk(s) "
              f"across {a.procs} process(es)"
              f"{' + source comparison' if (not a.no_check_source) else ''}…", flush=True)
        warned, done = set(), 0
        with cf.ProcessPoolExecutor(max_workers=a.procs) as pool:
            for tgt, got, err in pool.map(_fk_chunk, fk_jobs):
                if err and tgt not in warned:
                    print(f"[filter] {tgt}: FK unavailable ({err})", file=sys.stderr)
                    warned.add(tgt)
                    continue
                per_ep = per_ep_index.get(tgt, {})
                for k, m in got.items():
                    ep, inner = k.split("\t", 1)
                    for it in per_ep.get((ep, inner), ()):
                        it.update(m)
                done += len(got)
                if done and done % 20000 < len(got):
                    print(f"  ... {done}/{n_eps}   [{time.monotonic() - t0:.1f}s]",
                          flush=True)
        print(f"[filter] FK done   [{time.monotonic() - t0:.1f}s]", flush=True)

    # ── grasp offset in pixels ──────────────────────────────────────────────
    # After FK, because it consumes the 3D points FK produced; threaded, because it is
    # one small extrinsic read per item and nothing else.
    if any(i.get("grasp_pts_tgt") for i in items):
        with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
            for it, sig in zip(items, pool.map(projection_signal, items)):
                it.update(sig)
        n_off = sum(1 for i in items if i.get("pad_tip_px") is not None)
        print(f"[filter] grasp offset projected for {n_off} of {len(items)} item(s)"
              f"   [{time.monotonic() - t0:.1f}s]", flush=True)

    # ── pixel space: the rendered hand against the real gripper ─────────────
    # Independent of the FK pass above -- it needs the SOURCE model only, so it also
    # covers targets whose MJCF is not in the checkout. Chunked BY EPISODE so the
    # source-side grasp FK is computed once for the episode's ~20 (target, camera) items.
    if not a.no_pixel_offset:
        order = sorted(range(len(items)),
                       key=lambda i: (items[i]["ep"], items[i]["inner"]))
        chunks, size = [], max(1, (len(order) + a.procs * 4 - 1) // (a.procs * 4))
        for i in range(0, len(order), size):
            idx = order[i:i + size]
            chunks.append((idx, [items[j] for j in idx]))
        print(f"[filter] pixel-space offset on {len(items)} item(s) in "
              f"{len(chunks)} chunk(s) (decodes 2 frames each)…", flush=True)
        done = 0
        with cf.ProcessPoolExecutor(max_workers=a.procs) as pool:
            for (idx, _), sigs in zip(chunks, pool.map(
                    _pixel_chunk, ((c[1], a.grasp_window_px, a.grasp_search_px)
                                   for c in chunks))):
                for j, sig in zip(idx, sigs):
                    items[j].update(sig)
                done += len(idx)
                if done % 20000 < len(idx):
                    print(f"  ... {done}/{len(items)}   "
                          f"[{time.monotonic() - t0:.1f}s]", flush=True)
        n_px = sum(1 for i in items if i.get("grasp_shift_px_max") is not None)
        print(f"[filter] pixel-space offset measured for {n_px} of {len(items)} item(s)"
              f"   [{time.monotonic() - t0:.1f}s]", flush=True)
        # The BASELINE, and the CUTOFF, both per (target, camera).
        #
        # Baseline: two different hands never project onto each other exactly, so the raw
        # shift carries a constant per group -- the same bias that made the FK measure sort
        # by embodiment. Subtract the group median and what remains is the episode's own
        # deviation, which is what "this one is offset" means.
        #
        # Cutoff: how much deviation is normal is also a property of the group, not
        # something to guess once. The hand's pose at the grasp, its distance from the
        # camera and the mask's quality all differ per episode, so a group with a broad
        # spread must not be flagged at the same absolute excess as a tight one. The
        # cutoff is therefore `--grasp_shift_sigmas` robust sigmas (MAD-based) of the
        # group, and never below the `--max_grasp_shift_excess_px` floor -- a tight group
        # would otherwise flag on a few pixels of jitter.
        #
        # Measured on the MEAN over the grasp edges rather than the max: with two samples
        # the max is the noisier statistic, and one bad edge frame (a mask glitch) should
        # not by itself decide the verdict. The max stays reported.
        grp: dict = defaultdict(list)
        # Which per-item statistic the rule judges. Both are measured; 'max' over the grasp
        # edges is the stricter reading and the one that held up in use.
        stat_key = ("grasp_shift_px_max" if a.grasp_shift_stat == "max"
                    else "grasp_shift_px")
        for it in items:
            if it.get(stat_key) is not None:
                it["grasp_shift_stat_px"] = it[stat_key]
                grp[(it["target"], it["camera"])].append(it[stat_key])
        base, cut, sig = _group_cutoffs(grp, a.min_baseline_items,
                                        a.max_grasp_shift_excess_px,
                                        a.grasp_shift_sigmas,
                                        a.grasp_shift_flag_pct)
        for it in items:
            key = (it["target"], it["camera"])
            it["grasp_shift_base_px"] = base.get(key)
            it["grasp_shift_cut_px"] = cut.get(key)
            if key in base and it.get("grasp_shift_stat_px") is not None:
                it["grasp_shift_excess_px"] = it["grasp_shift_stat_px"] - base[key]
        # COVERAGE, judged from below. The shift above is forgiving by construction -- it
        # slides the rendered hand to its best possible fit -- so a hand sitting BESIDE the
        # object still reports a modest shift. Coverage is the overlap AS RENDERED, so that
        # case reads low here. It keeps its OWN sigma knob: the shift rule's adaptive term
        # is off by default, and a shared 0 would collapse this cutoff onto the group median
        # and flag half of every group.
        cgrp: dict = defaultdict(list)
        for it in items:
            if it.get("grasp_cover") is not None:
                cgrp[(it["target"], it["camera"])].append(it["grasp_cover"])
        cmed, csig = _group_median_sigma(cgrp, a.min_baseline_items)
        for it in items:
            key = (it["target"], it["camera"])
            it["grasp_cover_base"] = cmed.get(key)
            it["grasp_cover_cut"] = (
                max(a.min_grasp_cover, cmed[key] - a.grasp_cover_sigmas * csig[key])
                if (key in cmed and a.grasp_cover_sigmas > 0) else a.min_grasp_cover)
        if grp:
            print(f"[filter] pixel offset by (target, camera) — "
                  f"{len(base)} of {len(grp)} group(s) have >= {a.min_baseline_items} "
                  f"item(s) and get a baseline"
                  + (f"; cutoff = worst {a.grasp_shift_flag_pct:g}%"
                     if a.grasp_shift_flag_pct else
                     (f"; cutoff = flat {a.max_grasp_shift_excess_px:g} px on "
                      f"{a.grasp_shift_stat}" if a.grasp_shift_sigmas <= 0 else
                      f"; cutoff = max({a.max_grasp_shift_excess_px:g} px, "
                      f"{a.grasp_shift_sigmas:g}sigma) on {a.grasp_shift_stat}"))
                  + ("" if base else "; only the absolute floor applies"), flush=True)
            for k in sorted(grp):
                v = np.asarray(grp[k], dtype=float)
                if k in base:
                    over = int((v - base[k] > cut[k]).sum())
                    print(f"           {k[0]:20s} {k[1]:5s} n={len(v):<6d} "
                          f"median {base[k]:6.1f}  sigma {sig[k]:5.1f}"
                          f"  cutoff +{cut[k]:5.1f}  ->  {over} flagged "
                          f"({100 * over / len(v):.1f}%)", flush=True)
                else:
                    print(f"           {k[0]:20s} {k[1]:5s} n={len(v):<6d} "
                          f"median {np.median(v):6.1f}  (no baseline; floor "
                          f"{a.max_grasp_shift_px:.0f} px only)", flush=True)

    # ── verdicts ────────────────────────────────────────────────────────────
    for it in items:
        r = []
        if it.get("iou") is not None and it["iou"] < a.min_iou:
            r.append("extrinsic_low_iou")
        if a.flag_kept_initial and it.get("kept_initial"):
            r.append("extrinsic_kept_initial")
        # Arm configuration is judged ONLY against the source demonstration. Rules
        # phrased in the world axes -- "points up", "descends while pointing up" -- were
        # both tried and both just found tasks that need the hand up; see
        # _source_reference. ee_frac_up / ee_descend_up / ee_motion_conflict are still
        # measured and reported, but they no longer flag anything.
        # ── arm endpoint: ONE rule ──────────────────────────────────────
        # The reported failure: the arm's ENDPOINT points up while the arm travels down,
        # which for a table-top task is the strange movement described. From a rigid
        # wrist axis (finger curl cannot affect it) and net of the source, so a task that
        # genuinely requires the hand up does not count.
        #
        # src_angle_grasp / src_angle_approach / src_angle_p90 / joint_sat are still
        # MEASURED and reported, but deliberately do not flag. They answer a different
        # question -- how far the retargeted hand pose differs from the source's -- and
        # the alignment does not constrain end-effector pose at all by default
        # (ee_pos_weight / ee_rot_weight are 0), so a 40-60 deg spread is normal rather
        # than defective. Flagging on it would mostly report that the hands are shaped
        # differently, which is true of every episode.
        # Two conditions, not one. An excess over the source is necessary but not
        # sufficient: the ORIGINAL end-effector must also not have been pointing up on
        # those same frames. If it was, the demonstration calls for it.
        if (it.get("descend_up_excess") is not None
                and it["descend_up_excess"] > a.max_descend_up_excess
                and (it.get("src_descend_up_same") is None
                     or it["src_descend_up_same"] <= a.max_src_descend_up)):
            r.append("arm_descend_up")

        # ── end-effector placement at the grasp, IN PIXEL SPACE ─────────
        # What the reviewer sees: how far the RENDERED hand is from the REAL gripper near
        # the grasp, measured by aligning the render's silhouette to the SAM3 mask inside
        # a window. Flagged on the EXCESS over the median for the same (target, camera),
        # because two different hands never coincide exactly and that constant is
        # geometry, not defect; the absolute floor still catches a gross miss when a group
        # is too small to have a baseline.
        #
        # The FK measures (pad_tip_mm, pad_tip_px) are still reported but do NOT
        # flag: they compare link origins through one shared extrinsic, so they scale with
        # embodiment and camera and are nearly blind to a wrong extrinsic (a 40 cm camera
        # error moved them only 12.8 -> 23.8 px).
        if (it.get("grasp_shift_excess_px") is not None
                and it.get("grasp_shift_cut_px") is not None
                and it["grasp_shift_excess_px"] > it["grasp_shift_cut_px"]):
            r.append("extrinsic_grasp_offset")
        elif (it.get("grasp_shift_stat_px") is not None
                and it["grasp_shift_stat_px"] > a.max_grasp_shift_px):
            r.append("extrinsic_grasp_offset")
        # ── the extrinsic is off AT THE GRIPPER (pixel space) ───────────
        # Distinct from both the retargeting rules and extrinsic_low_iou: the pose can score
        # well over the whole arm and still misproject the gripper, which is the only part
        # that matters at the grasp. Source geometry only, so this says nothing about the
        # target -- it condemns the recording's calibration, for every target.
        if (it.get("ext_gripper_cover") is not None
                and it["ext_gripper_cover"] <= a.min_ext_gripper_cover):
            r.append("extrinsic_gripper_misaligned")

        # ── the contact SURFACES do not meet ────────────────────────────
        # Distance between the source gripper pads and the target fingertip pads at a
        # grasp edge, in millimetres, between the authored contact surfaces. Camera-free
        # and embodiment-tight (14.4-25.7 mm across ten targets on a good episode), so it
        # is judged GLOBALLY -- no group median, which means it keeps working where a whole
        # (target, camera) is bad and the median-based pixel rule goes blind.
        if (it.get("pad_tip_max_mm") is not None
                and it["pad_tip_max_mm"] > a.max_pad_tip_mm):
            r.append("grasp_pad_offset")

        # ── the hand is not ON the object ────────────────────────────────
        # Reported as the visible failure: the hand does not contact the object at all. The
        # shift rule above can miss exactly that, because the alignment finds the hand's
        # BEST placement and reports how far it had to go -- a hand beside the object aligns
        # well a few tens of pixels away. Coverage is measured where the hand actually is,
        # so it separates "slightly off" from "not on it".
        if (it.get("grasp_cover") is not None
                and it.get("grasp_cover_cut") is not None
                and it["grasp_cover"] < it["grasp_cover_cut"]):
            r.append("grasp_no_contact")
        # The registration check the whole-arm IoU is weak at: the SOURCE pads and the
        # SAM3 mask are the same physical gripper, so if the projected pads land off the
        # mask, this episode's extrinsic is wrong exactly where the grasp happens.
        if (it.get("seed_off_mask_px") is not None
                and it["seed_off_mask_px"] > a.max_seed_off_mask_px):
            r.append("extrinsic_gripper_offmask")

        # ── the file itself (unchanged; not part of either mode) ─────────────
        if it.get("video_ok") is False:
            r.append("video_truncated")
        if it.get("frame_delta") not in (None, 0):
            r.append("frame_mismatch")
        if it.get("stale_final"):
            r.append("stale_final")
        if (it.get("bytes") or 0) < 50_000:
            r.append("tiny_file")
        it["reasons"] = list(dict.fromkeys(r))

    flagged = [i for i in items if i["reasons"]]
    keep = [i for i in items if not i["reasons"]]
    print("\n" + "=" * 78)
    print(f"FLAGGED {len(flagged)} of {len(items)} "
          f"({100 * len(flagged) / len(items):.1f}%)   KEEP {len(keep)}")
    print("=" * 78)
    counts = Counter(r for i in flagged for r in i["reasons"])
    print("\nby reason (an item can have several):")
    for r, c in counts.most_common():
        print(f"   {r:26s} {c:7d}  {100 * c / len(items):5.1f}% of all")
    print("\nmeasurements — SET THRESHOLDS FROM THESE, not from the defaults:")
    for k, label in (("iou", "extrinsic IoU"),
                     ("descend_up_excess", "descend-up EXCESS over source"),
                     ("arm_descend_up", "arm endpoint up while descending"),
                     ("src_descend_up_same", "  SOURCE on the same frames"),
                     ("src_descend_up", "  [context] source, own frames"),
                     ("grasp_shift_excess_px", "PIXEL shift over group median"),
                     ("grasp_shift_cut_px", "  the cutoff it is judged against"),
                     ("grasp_shift_stat_px", "PIXEL shift render->real gripper"),
                     ("grasp_shift_px", "  mean over the grasp edges"),
                     ("grasp_shift_px_max", "  worst of the two grasp edges"),
                     ("grasp_shift_base_px", "  its (target,camera) median"),
                     ("grasp_shift_iou", "  window IoU at best shift"),
                     ("grasp_cover", "COVER of real gripper as rendered"),
                     ("grasp_cover_base", "  its (target,camera) median"),
                     ("grasp_cover_cut", "  the floor it is judged against"),
                     ("ext_gripper_cover", "EXTRINSIC: gripper inside mask"),
                     ("ext_arm_cover", "  whole arm inside mask"),
                     ("ext_gripper_deficit", "  arm - gripper (off AT the gripper)"),
                     ("ext_arm_iou", "  whole-arm IoU"),
                     ("seed_off_mask_px", "source pads OUTSIDE the mask"),
                     ("pad_tip_max_mm", "PAD-to-FINGERTIP at grasp (mm)"),
                     ("pad_tip_mm", "  mean of the two grasp edges"),
                     ("pad_tip_px_max", "  [context] the same in px"),
                     ("frame_delta", "mp4 frames - json num_frames"),

                     ("src_angle_grasp", "[context] vs source at grasp (deg)"),
                     ("src_angle_p90", "[context] vs source p90 (deg)"),
                     ("arm_frac_up", "[context] arm endpoint up"),
                     ("arm_mean_z", "[context] endpoint world-z (-1=down)"),
                     ("tip_descend_up", "[context] fingertip-based (BIASED)"),
                     ("joint_sat", "[context] joint saturation")):
        print(f"   {label:32s} {pct([i.get(k) for i in items])}")
    # The IoU can come from two DIFFERENT metrics, and they are not comparable:
    # extrinsic_map's eval_iou is measured uniformly over every episode, while
    # fit_stats.iou_final is scored on the fitter's own selected frames at its own
    # resolution. One --min_iou cutoff applied to a mixture therefore flags the two
    # populations at different effective strictness -- a source of both false positives
    # and false negatives that is invisible unless the split is printed.
    by_src = Counter(i.get("iou_source") for i in items if i.get("iou") is not None)
    if by_src:
        print("\n   extrinsic IoU BY SOURCE (the two metrics are NOT comparable):")
        for src, n in by_src.most_common():
            vals = [i.get("iou") for i in items if i.get("iou_source") == src]
            print(f"     {str(src):26s} {pct(vals)}")
        if len(by_src) > 1:
            print(f"     -> {len(by_src)} sources in one dataset, so --min_iou "
                  f"{a.min_iou} means something different for each")

    # ── how many items each candidate threshold would flag ──────────────────
    # Printed because the defaults are the weakest part of this tool: they were set from
    # a handful of local episodes, and the honest way to choose them is to look at what
    # they would cost on the real distribution. Read down a row until the count stops
    # looking like "clear failures" and starts looking like "most of the dataset".
    sweeps = [
        ("grasp_shift_excess (>)", "grasp_shift_excess_px",
         [10, 20, 35, 50, 70, 100, 140], lambda v, t: v > t),
        ("grasp_shift_px (>)", "grasp_shift_stat_px",
         [30, 50, 70, 80, 100, 140, 200], lambda v, t: v > t),
        ("ext_gripper_cover (<)", "ext_gripper_cover",
         [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], lambda v, t: v < t),
        ("grasp_cover        (<)", "grasp_cover",
         [0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9], lambda v, t: v < t),
        ("seed_off_mask_px  (>)", "seed_off_mask_px",
         [5, 10, 20, 40, 60, 80, 120], lambda v, t: v > t),
        ("pad_tip_mm (max >)", "pad_tip_max_mm", [20, 30, 40, 50, 70, 100, 150],
         lambda v, t: v > t),
        ("descend_up_excess    (>)", "descend_up_excess",
         [0.05, 0.1, 0.15, 0.25, 0.4, 0.6, 0.8], lambda v, t: v > t),
        ("extrinsic IoU        (<)", "iou", [0.2, 0.3, 0.35, 0.4, 0.45, 0.55, 0.65],
         lambda v, t: v < t),
    ]
    shown = [sw for sw in sweeps
             if any(i.get(sw[1]) is not None for i in items)]
    if shown:
        print("\nthreshold sweep — % of measured items each cutoff would flag.")
        print("   Cutoffs differ per measure, so each row carries its own.")
        for label, key, cuts, hit in shown:
            vals = [i[key] for i in items if i.get(key) is not None]
            row = "  ".join(
                f"{t}:{100 * sum(1 for v in vals if hit(v, t)) / len(vals):.0f}%"
                for t in cuts)
            print(f"   {label:26s} n={len(vals):<7d} {row}")

    print("\nflagged by target:")
    tot_t = Counter(i["target"] for i in items)
    for t, c in Counter(i["target"] for i in flagged).most_common():
        print(f"   {t:18s} {c:7d} / {tot_t[t]:7d}  {100 * c / tot_t[t]:5.1f}%")

    if a.validate_tags:
        tags = {}
        for r in roots:
            try:
                tags.update(json.loads((r / "_review_tags.json").read_text())["tags"])
            except Exception:
                pass
        if not tags:
            print("\n[validate] no _review_tags.json — tag items in "
                  "spaces.pipeline.final_review first", file=sys.stderr)
        else:
            key = lambda i: f"{i['dataset']}|{i['target']}|{i['ep']}|{i['camera']}"
            want = {"robot misplaced": ["extrinsic_low_iou", "extrinsic_kept_initial",
                                        "extrinsic_gripper_offmask",
                                        "extrinsic_grasp_offset", "grasp_no_contact",
                                        "grasp_pad_offset",
                                        "extrinsic_gripper_misaligned"],
                    "bad hand pose": ["arm_descend_up"]}
            print(f"\n[validate] {len(tags)} tagged item(s)")
            for tag, rules in want.items():
                n_tag = sum(1 for i in items if tags.get(key(i)) == tag)
                if not n_tag:
                    print(f"   {tag!r}: nothing tagged; cannot score")
                    continue
                print(f"   {tag!r} ({n_tag} tagged)")
                for rule in rules + ["ANY OF THESE"]:
                    hit = (lambda i: bool(set(rules) & set(i["reasons"]))) \
                        if rule == "ANY OF THESE" else (lambda i: rule in i["reasons"])
                    tp = sum(1 for i in items if tags.get(key(i)) == tag and hit(i))
                    fn = n_tag - tp
                    fp = sum(1 for i in items if key(i) in tags
                             and tags[key(i)] != tag and hit(i))
                    prec = tp / (tp + fp) if tp + fp else float("nan")
                    print(f"      {rule:24s} recall {tp / n_tag:.2f} ({tp}/{n_tag})"
                          f"  precision {prec:.2f} (fp={fp})")

    out = Path(a.out_dir) if a.out_dir else roots[0]
    out.mkdir(parents=True, exist_ok=True)
    # json.dumps emits BARE NaN / Infinity for non-finite floats, which is not valid
    # JSON: every strict parser rejects it, and a browser's JSON.parse throws, so a single
    # NaN anywhere silently blanks any tool reading this report. numpy's nan-aware
    # reductions can produce one from an all-NaN slice, so scrub rather than hope.
    def _finite(o):
        if isinstance(o, float):
            return o if o == o and o not in (float("inf"), float("-inf")) else None
        if isinstance(o, dict):
            return {k: _finite(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_finite(v) for v in o]
        return o

    n_scrub = sum(1 for i in items for v in i.values()
                  if isinstance(v, float) and not (v == v))
    if n_scrub:
        print(f"[filter] {n_scrub} non-finite measurement(s) written as null")
    items = [_finite(i) for i in items]
    rep = out / "_filter_report.json"
    tmp = rep.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "format": "cei_filter_report",
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "thresholds": {k: getattr(a, k) for k in
                       ("min_iou", "max_grasp_shift_excess_px", "grasp_shift_sigmas",
                        "grasp_shift_flag_pct", "grasp_shift_stat",
                        "max_grasp_shift_px", "min_grasp_cover",
                        "grasp_cover_sigmas", "max_pad_tip_mm",
                        "min_ext_gripper_cover",
                        "max_seed_off_mask_px",
                        "min_baseline_items", "max_descend_up_excess",
                        "max_src_descend_up")},
        "checked": {"source": (not a.no_check_source),
                    "pixel_offset": (not a.no_pixel_offset)},
        "n_items": len(items), "n_flagged": len(flagged),
        "by_reason": dict(counts), "items": items},
        indent=0, default=str, allow_nan=False))
    tmp.replace(rep)

    def write_list(path: Path, rows: list) -> None:
        t = path.with_suffix(".tmp")
        with open(t, "w") as f:
            for i in rows:
                f.write(f"{i['dataset']}\t{i['target']}\t{i['ep']}\t{i['inner']}\t"
                        f"{i['camera']}\t{','.join(i['reasons']) or '-'}\n")
        t.replace(path)

    write_list(out / "_filter_flagged.txt", flagged)
    write_list(out / "_filter_keep.txt", keep)
    cols = ["dataset", "target", "ep", "inner", "camera", "reasons", "iou",
            "iou_source",
            "grasp_shift_excess_px", "grasp_shift_cut_px",
            "grasp_shift_stat_px", "grasp_shift_px",
            "grasp_shift_px_max", "grasp_shift_base_px", "grasp_shift_dx",
            "grasp_shift_dy", "grasp_shift_iou", "grasp_cover", "grasp_cover_base",
            "grasp_cover_cut", "seed_off_mask_px",
            "seed_off_mask_px_max", "grasp_shift_frames",
            "grasp_shift_saturated", "pixel_note",
            "ext_gripper_cover", "ext_arm_cover", "ext_gripper_deficit",
            "ext_arm_iou", "ext_gripper_px",
            "pad_tip_px_max", "pad_tip_px", "pad_tip_mm",
            "pad_tip_max_mm", "descend_up_excess", "arm_descend_up",
            "src_descend_up_same", "n_descend_shared", "src_descend_up",
            "arm_frac_up",
            "arm_mean_z",
            "tip_descend_up", "src_angle_grasp", "src_angle_approach", "src_angle_p90",
            "src_angle_mean", "n_grasp", "n_descend", "mp4_frames", "json_frames",
            "frame_delta", "joint_sat",
            "stale_final",
            "video_ok", "video_problem",
            "ee_frac_up", "bytes", "num_frames"]
    with open(out / "_filter_flagged.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in flagged:
            w.writerow([",".join(i["reasons"]) if c == "reasons" else i.get(c)
                        for c in cols])
    print(f"\nwrote {rep}")
    print(f"      {out / '_filter_flagged.txt'}  ({len(flagged)} lines)")
    print(f"      {out / '_filter_flagged.csv'}")
    print(f"      {out / '_filter_keep.txt'}  ({len(keep)} lines)")
    print("\nNOTHING WAS MOVED OR DELETED.")
    if a.no_check_source:
        print("Arm configuration NOT checked (--no_check_source was passed, and it is "
              "the only task-agnostic signal for it).")
    if a.no_pixel_offset:
        print("End-effector offset NOT checked in pixel space (--no_pixel_offset); the "
              "reported FK offsets do not flag.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
