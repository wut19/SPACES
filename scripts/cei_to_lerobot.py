#!/usr/bin/env python3
"""Convert the FILTERED CEI deliverables into LeRobot v2.1 datasets for openpi.

    # everything that survived the filter, one dataset per target embodiment
    python scripts/cei_to_lerobot.py \
        --final_root data/droid_cei_final \
        --out_root data/lerobot --workers 32

    # DROID-compatible schema instead (see SCHEMAS below)
    python scripts/cei_to_lerobot.py --schema droid ...

    # check an existing conversion without writing anything
    python scripts/cei_to_lerobot.py --out_root data/lerobot --validate_only

One dataset per TARGET EMBODIMENT, pooling every ``--final_root``: the action
dimension is a property of the robot (19-27 here), so targets cannot share a dataset,
while batches can and should.

WHAT IS EXCLUDED
================
Each root's ``_filter_report.json`` (from ``scripts/filter_final_data.py``) decides.
An (episode, target, camera) with any reason is dropped, and by default an episode is
admitted for a target only when EVERY requested camera survived -- a LeRobot dataset has
one feature set for all frames, so an episode missing a camera would need a black video
or a second dataset. ``--allow_missing_camera`` keeps such episodes and writes the
cameras it has, which is only safe if the training config reads one camera.
Absent reports are fatal unless ``--no_filter`` is passed, so an unfiltered conversion is
never silent.

SCHEMAS  (--schema)
===================
``full`` (default)      the retargeted TARGET robot, in full:

                            state    float32 (N,)   qpos, N = the target's own dim
                            actions  float32 (N,)   qpos of the NEXT frame (absolute)

                        Keeps the hand, which is the point of a cross-embodiment
                        dataset. openpi has no built-in config for it, so copy
                        ``LeRobotLiberoDataConfig`` and repack ``state``/``actions``
                        (the README section prints the snippet).

``droid``               openpi's DROID naming, so ``LeRobotDROIDDataConfig`` and the
                        pi05-droid norm stats apply:

                            joint_position    float32 (7,)  the target's ARM joints
                            gripper_position  float32 (1,)  the source gripper, 0..1
                            actions           float32 (8,)  7 joint velocities + gripper

                        Lossy on purpose: a 12-16 DoF hand collapses to one scalar, and
                        an arm with fewer than 7 joints (the ur7e targets have 6) is
                        zero-padded, which is recorded in info.json as
                        ``cei.arm_padded``. Use it to fine-tune pi05-droid cheaply;
                        use ``full`` to learn the hand.

WHAT ONE EPISODE IS  (--episode_unit)
=====================================
``camera`` (default)    each exterior view is its OWN single-view episode, so one
                        deliverable yields two. The dataset then has ONE image feature,
                        ``exterior_image_1_left``, whichever camera it came from -- a
                        feature set that depended on the view could not be one dataset,
                        and the view is recorded per episode in meta/cei_episodes.jsonl.
                        The filter judges cameras separately anyway, so this also stops a
                        flagged ext2 from costing a perfectly good ext1.

``episode``             one episode per deliverable carrying both views as
                        ``exterior_image_1_left`` and ``exterior_image_2_left``. The views
                        stay coupled, so a flagged camera costs the whole episode unless
                        --allow_missing_camera.

Note what ``camera`` implies for splits: the same trajectory appears twice, once per
view, so a random train/val split puts two views of one demonstration on both sides.
Split by ``meta/cei_episodes.jsonl``'s ``ep`` if that matters.

THE WRIST VIEW DOES NOT EXIST HERE, and openpi's ``DroidInputs`` expects one. The CEI
pipeline renders only the world-fixed ext1/ext2 -- the DROID wrist camera is
gripper-mounted, so a target robot's wrist view would have to be rendered from a pose
that no longer exists. ``--wrist_from ext1|ext2|none`` (default ``none``) can duplicate an
exterior view into ``wrist_image_left`` to satisfy a config that requires the key; it is
NOT a wrist view and the duplication is recorded in info.json as ``cei.wrist_is_duplicate``.

VIDEO IS COPIED, NOT RE-ENCODED
===============================
The composites are already h264 / yuv420p / 640x480 / 30 fps, which is what LeRobot's
decoder wants, so the mp4 is hardlinked (``--video_mode``: hardlink, else symlink, else
copy). Re-encoding ~100k clips would dominate the conversion and lose quality for
nothing; openpi resizes to 224x224 at training time regardless.

``--subsample N`` keeps every Nth frame and divides the recorded fps by N. Note the
content is ALREADY ~15 Hz (the container says 30; see measured_rate), so ``2`` gives
~7.5 Hz of real control rate, NOT DROID's 15 Hz. It rewrites
the parquet only -- the mp4 keeps every frame -- so the video and the trajectory would no
longer share a timebase; it therefore re-encodes with ffmpeg's ``select`` filter, which is
the one case where video is touched.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spaces.config import apply_config                             # noqa: E402

CODEBASE_VERSION = "v2.1"
_FRAMES: dict = {}          # (ep, target, camera) -> frames, from the filter reports
CHUNK_SIZE = 1000
CAMERA_FEATURE = {"ext1": "exterior_image_1_left", "ext2": "exterior_image_2_left"}
# The image key of a single-view episode. openpi's DROID naming, so its DroidInputs and
# LeRobotDROIDDataConfig find the view without a bespoke mapping.
SINGLE_VIEW_FEATURE = "exterior_image_1_left"


# ── discovery ────────────────────────────────────────────────────────────────
def load_excluded(root: Path, no_filter: bool) -> tuple[set, set, dict]:
    """(flagged, judged, per-reason tally) as {(ep, target, camera)} sets.

    TWO sets, not one. "Not flagged" and "judged and found clean" are different claims:
    an item the report never mentions has not been checked at all -- which happens
    whenever renders are produced after the last filter pass, exactly the state a tree is
    in while the pipeline is still catching up. Admitting those would convert unjudged
    data under a filtered name, so ``judged`` is what admission is tested against.

    The report is the contract between the two tools: it lists every deliverable with
    its measurements and its reasons. An absent report means the tree was never filtered,
    which is a different situation from "nothing was flagged" -- so it is refused rather
    than treated as empty.
    """
    p = root / "_filter_report.json"
    if not p.is_file():
        if no_filter:
            return set(), set(), {}
        raise SystemExit(
            f"FATAL: {p} not found. Run scripts/filter_final_data.py on {root} first, "
            f"or pass --no_filter to convert everything (including known-bad items).")
    blob = json.loads(p.read_text())
    bad, judged, tally = set(), set(), defaultdict(int)
    for it in blob.get("items") or []:
        key = (it["ep"], it["target"], it["camera"])
        judged.add(key)
        # frame counts the filter already measured, so duration costs no extra IO and
        # --dry_run can answer "how much data is this" before anything is written
        n = it.get("json_frames") or it.get("mp4_frames")
        if n:
            _FRAMES[key] = int(n)
        for r in it.get("reasons") or []:
            tally[r] += 1
        if it.get("reasons"):
            bad.add(key)
    return bad, judged, dict(tally)


def discover(roots: list, cameras: list, no_filter: bool, allow_missing: bool,
             limit: int = 0, allow_unreported: bool = False,
             episode_unit: str = "camera",
             targets: list | None = None, include: str | None = None,
             episodes: set | None = None) -> tuple[dict, dict]:
    """{target: [episode records]}, and why anything was dropped.

    ``episode_unit`` decides what one LeRobot episode IS:

    ``camera``   one per (deliverable episode, camera) -- the two exterior views become
                 two independent single-view episodes. Doubles the episode count, makes
                 the dataset single-view (one image feature), and lets a camera be
                 admitted or rejected on its own, since the filter judges cameras
                 separately anyway.
    ``episode``  one per deliverable episode, carrying both views as two features. The
                 views stay coupled, so a flagged camera costs the whole episode unless
                 --allow_missing_camera.
    """
    out: dict = defaultdict(list)
    stats = {"seen": 0, "flagged": 0, "incomplete": 0, "no_json": 0, "unjudged": 0,
             "unjudged_examples": [], "unjudged_by_root": defaultdict(int),
             "judged_by_root": defaultdict(int), "by_reason": defaultdict(int)}
    for root in roots:
        root = Path(root)
        bad, judged, tally = load_excluded(root, no_filter)
        for k, v in tally.items():
            stats["by_reason"][k] += v
        for tdir in sorted(p for p in root.iterdir() if p.is_dir()):
            target = tdir.name
            # Skip a target nobody asked for BEFORE walking it. Discovery is one stat per
            # (episode, camera), and on a network mount that is the dominant cost of the
            # whole run -- a single-target export would otherwise pay for all ten.
            if targets and target not in targets:
                continue
            for inner_dir in sorted(tdir.glob("*/*")):
                if not inner_dir.is_dir():
                    continue
                ep, inner = inner_dir.parent.name, inner_dir.name
                if include and not re.search(include, ep):
                    continue
                if episodes is not None and ep not in episodes:
                    continue
                stats["seen"] += 1
                js = inner_dir / f"{inner}.json"
                if not js.is_file():
                    stats["no_json"] += 1
                    continue
                keep = []
                for cam in cameras:
                    key = (ep, target, cam)
                    # existence FIRST: a camera that was never rendered is not an
                    # unjudged deliverable, it is simply absent, and conflating the two
                    # turns every unrendered view into a spurious warning
                    if not (inner_dir / f"{cam}.mp4").is_file():
                        continue
                    if key in bad:
                        stats["flagged"] += 1
                        continue
                    if not (no_filter or allow_unreported) and key not in judged:
                        # exists on disk, rendered after the last filter pass: unchecked
                        stats["unjudged"] += 1
                        stats["unjudged_by_root"][str(root)] += 1
                        if len(stats["unjudged_examples"]) < 5:
                            stats["unjudged_examples"].append(
                                f"{root.name}: {target}/{ep}/{cam}")
                        continue
                    stats["judged_by_root"][str(root)] += 1
                    keep.append(cam)
                if episode_unit == "camera":
                    # each surviving view is its own episode, so nothing is coupled
                    for cam in keep:
                        out[target].append({"root": str(root), "ep": ep, "inner": inner,
                                            "dir": str(inner_dir), "json": str(js),
                                            "cameras": [cam], "camera": cam,
                                            "episode_unit": "camera",
                                            "frames": _FRAMES.get((ep, target, cam))})
                    continue
                if not keep or (len(keep) != len(cameras) and not allow_missing):
                    if keep:
                        stats["incomplete"] += 1
                    continue
                out[target].append({"root": str(root), "ep": ep, "inner": inner,
                                    "dir": str(inner_dir), "json": str(js),
                                    "cameras": keep, "episode_unit": "episode",
                                    "frames": _FRAMES.get((ep, target, keep[0]))})
    for t in out:
        out[t].sort(key=lambda r: (r["root"], r["ep"], r["inner"],
                                   r.get("camera") or ""))
        if limit:
            out[t] = out[t][:limit]
    return dict(out), stats


# ── one episode ──────────────────────────────────────────────────────────────
def measured_rate(blob: dict) -> tuple:
    """(frames, wall-clock span in s, median frame interval in s) from the timestamps.

    The JSON's ``fps`` field and the mp4's container rate BOTH say 30, but the frames are
    ~67 ms apart -- DROID is a ~15 Hz recording that droid2cei re-encoded at 30 fps, so
    the composites play at about twice real speed. Every frame is a distinct capture (one
    action_index each), so this is a labelling error, not duplicated frames.

    It matters twice: any statement about HOURS is otherwise out by 2x, and anything that
    reasons in seconds -- an action horizon expressed as a duration, a control period --
    would be too. It does NOT break frame alignment: image i still goes with state i,
    because the parquet timestamps and the video's container rate agree with each other.
    """
    f = blob.get("frames") or []
    ts = [x.get("master_timestamp") for x in f if x.get("master_timestamp") is not None]
    if len(ts) < 2:
        return len(f), None, None
    a = np.asarray(ts, dtype=float) / 1000.0
    # TWO statistics, for two different questions. The SPAN is elapsed wall-clock time and
    # is what hours must come from. The MEDIAN interval is the control rate: the mean is
    # dragged down by occasional dropped frames (70.8 ms mean vs 67 ms median here), so
    # rounding the mean would declare 14 Hz for a 15 Hz recording.
    return len(f), float(a[-1] - a[0]), float(np.median(np.diff(a)))


def episode_task(blob: dict, default_prompt: str) -> str:
    """The language instruction, preferring what a human wrote.

    DROID's post-release paraphrases are the best text available (three per episode,
    written by annotators looking at the video); ``task_instruction`` comes from the
    operator's menu prompt, which the README notes is 87 % a menu selection rather than a
    description. Either beats a constant.
    """
    ann = (blob.get("droid_annotations") or {}).get("language_instructions") or []
    for t in ann:
        if isinstance(t, str) and t.strip():
            return t.strip()
    t = blob.get("task_instruction")
    if isinstance(t, str) and t.strip():
        return t.strip()
    return default_prompt


def frame_arrays(blob: dict, schema: str, subsample: int) -> dict:
    """The numeric columns for one episode, already subsampled.

    ``actions`` is the NEXT frame's value, so a policy trained on it predicts where to go
    rather than where it is; the last frame repeats the final state, which is the standard
    way to keep the arrays the same length as the video.
    """
    frames = blob.get("frames") or []
    if not frames:
        return {}
    idx = list(range(0, len(frames), max(1, subsample)))
    qpos = np.asarray([frames[i]["qpos"] for i in idx], dtype=np.float32)
    arm = np.asarray([frames[i].get("arm_positions") or [] for i in idx],
                     dtype=np.float32)
    grip = np.asarray([[frames[i].get("gripper_position") or 0.0] for i in idx],
                      dtype=np.float32)
    if schema == "full":
        if all("action" in frames[i] for i in idx):
            # Recorded commands (e.g. spaces.sim.record's target-robot replays): the target
            # sent after each frame, which is what the robot executed. NEXT-frame state
            # would under-command a grasp, where the fingers stop on the object.
            act = np.asarray([frames[i]["action"] for i in idx], dtype=np.float32)
            return {"state": qpos, "actions": act}
        nxt = np.concatenate([qpos[1:], qpos[-1:]], axis=0)
        return {"state": qpos, "actions": nxt}
    # DROID schema: 7 arm joints, one gripper scalar, and joint VELOCITY actions --
    # pi05-droid was pre-trained on joint velocity, so absolute targets would not match
    # its norm stats.
    if arm.ndim != 2 or not arm.size:
        return {}
    n_arm = arm.shape[1]
    if n_arm < 7:
        arm = np.pad(arm, ((0, 0), (0, 7 - n_arm)))
    elif n_arm > 7:
        arm = arm[:, :7]
    fps_eff = float(blob.get("fps") or 30.0) / max(1, subsample)
    vel = np.diff(arm, axis=0, append=arm[-1:]) * fps_eff
    return {"joint_position": arm, "gripper_position": grip,
            "actions": np.concatenate([vel, grip], axis=1).astype(np.float32)}


def video_stats(path: Path, n: int = 4) -> dict | None:
    """min/max/mean/std per channel from a few frames, in LeRobot's 0..1 convention.

    Sampled rather than exhaustive: these numbers exist so a consumer can normalise
    images, and openpi computes its own statistics anyway. Full decoding of every clip
    would cost more than the rest of the conversion put together.
    """
    try:
        import cv2
    except Exception:
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return None
        acc = []
        for t in np.linspace(0, total - 1, min(n, total)).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, fr = cap.read()
            if ok:
                acc.append(fr[:, :, ::-1].astype(np.float32) / 255.0)   # BGR -> RGB
        if not acc:
            return None
        a = np.stack(acc)
        f = lambda v: np.asarray(v, dtype=np.float64).reshape(3, 1, 1).tolist()
        return {"min": f(a.min(axis=(0, 1, 2))), "max": f(a.max(axis=(0, 1, 2))),
                "mean": f(a.mean(axis=(0, 1, 2))), "std": f(a.std(axis=(0, 1, 2))),
                "count": [int(len(acc))]}
    finally:
        cap.release()


def numeric_stats(a: np.ndarray) -> dict:
    return {"min": a.min(axis=0).tolist(), "max": a.max(axis=0).tolist(),
            "mean": a.mean(axis=0, dtype=np.float64).tolist(),
            "std": a.std(axis=0, dtype=np.float64).tolist(), "count": [int(len(a))]}


def place_video(src: Path, dst: Path, mode: str, subsample: int,
                itsscale: float = 1.0) -> None:
    """hardlink / symlink / copy the mp4 -- or rewrite it when the timebase must change.

    ``itsscale`` retimes the stream WITHOUT re-encoding: every frame is kept and the
    timestamps are scaled, so a 30 fps container holding ~15 Hz captures becomes a 15 fps
    container. That has to happen whenever the declared fps changes, because LeRobot
    decodes by TIMESTAMP -- asking for i/15 s in a 30 fps file returns frame 2i, i.e. the
    images would silently stop matching the states. Verified on a real composite: 30/1 ->
    15/1, all 316 frames kept, frame 100 pixel-identical, byte size unchanged.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if subsample <= 1 and abs(itsscale - 1.0) > 1e-9:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-itsscale", f"{itsscale:.9f}",
                        "-i", str(src), "-c", "copy", str(dst)], check=True)
        return
    if subsample > 1:
        # the parquet keeps every Nth frame, so the video has to as well or the two stop
        # sharing a timebase; this is the only path that re-encodes
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src),
               "-vf", f"select=not(mod(n\\,{subsample}))", "-vsync", "0",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(dst)]
        subprocess.run(cmd, check=True)
        return
    for how in ([mode] if mode != "auto" else ["hardlink", "symlink", "copy"]):
        try:
            if how == "hardlink":
                os.link(src, dst)
            elif how == "symlink":
                dst.symlink_to(src.resolve())
            else:
                shutil.copy2(src, dst)
            return
        except OSError:
            continue
    raise OSError(f"could not place {src} -> {dst}")


def convert_episode(arg) -> dict:
    """Write one episode's parquet + videos. Returns its metadata row."""
    (rec, ep_index, out_dir, schema, subsample, cameras, video_mode, wrist_from,
     default_prompt, image_stats, fps_mode, target_fps) = arg
    import pyarrow as pa
    import pyarrow.parquet as pq

    blob = json.loads(Path(rec["json"]).read_text())
    cols = frame_arrays(blob, schema, subsample)
    if not cols:
        return {"error": "no frames", "rec": rec}
    n = len(next(iter(cols.values())))
    container_fps = float(blob.get("fps") or 30.0)
    fps = container_fps / max(1, subsample)
    itsscale = 1.0
    if fps_mode == "measured" and target_fps:
        # ONE rate for the whole dataset, decided by the caller. Per-episode rounding was a
        # bug: LeRobot has a single fps in info.json, so an episode whose median interval
        # rounded to 9 Hz got timestamps 1/9 s apart while the dataset declared 15, and
        # lerobot's check_timestamps_sync rejected the dataset on load ("diff 0.1111").
        itsscale = container_fps / float(target_fps)
        fps = float(target_fps) / max(1, subsample)
    chunk = ep_index // CHUNK_SIZE
    out_dir = Path(out_dir)

    keys = {}
    if rec.get("episode_unit") == "camera":
        # A single-view episode gets ONE image key, and it is the same key whichever
        # camera it came from -- a dataset whose feature set depended on the source view
        # could not be trained as one dataset. The view is recorded per episode in
        # meta/cei_episodes.jsonl instead.
        keys[SINGLE_VIEW_FEATURE] = Path(rec["dir"]) / f"{rec['camera']}.mp4"
    else:
        for cam in cameras:
            if cam in rec["cameras"]:
                keys[CAMERA_FEATURE[cam]] = Path(rec["dir"]) / f"{cam}.mp4"
    if wrist_from != "none":
        # In camera mode this duplicates the episode's own view; there is no second view
        # to borrow, which is another reason it is not a wrist camera.
        src_cam = (rec["camera"] if rec.get("episode_unit") == "camera"
                   else (wrist_from if wrist_from in rec["cameras"] else None))
        if src_cam:
            keys["wrist_image_left"] = Path(rec["dir"]) / f"{src_cam}.mp4"
    stats = {}
    for feat, src in keys.items():
        dst = (out_dir / "videos" / f"chunk-{chunk:03d}" / feat
               / f"episode_{ep_index:06d}.mp4")
        place_video(src, dst, video_mode, subsample, itsscale)
        if image_stats:
            s = video_stats(dst)
            if s:
                stats[feat] = s

    task = episode_task(blob, default_prompt)
    table = {k: [row.tolist() for row in v] for k, v in cols.items()}
    table["timestamp"] = [i / fps for i in range(n)]
    table["frame_index"] = list(range(n))
    table["episode_index"] = [ep_index] * n
    table["index"] = [0] * n                     # rewritten with the global offset later
    table["task_index"] = [0] * n                # rewritten once tasks are pooled
    for k, v in cols.items():
        stats[k] = numeric_stats(v)
    for k in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        stats[k] = numeric_stats(np.asarray(table[k], dtype=np.float64).reshape(-1, 1))

    # An EXPLICIT schema, because lerobot loads these files with
    # load_dataset("parquet", ...) and takes the dtypes from the file itself -- it does
    # not cast against info.json. Writing float64 where the features declare float32
    # would hand the trainer tensors of a different dtype than its normalisation stats.
    schema = pa.schema(
        [(k, pa.list_(pa.float32())) for k in cols]
        + [("timestamp", pa.float32()), ("frame_index", pa.int64()),
           ("episode_index", pa.int64()), ("index", pa.int64()),
           ("task_index", pa.int64())])
    pdir = out_dir / "data" / f"chunk-{chunk:03d}"
    pdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(table, schema=schema),
                   pdir / f"episode_{ep_index:06d}.parquet")
    n_all, span, _med = measured_rate(blob)
    return {"episode_index": ep_index, "length": n, "task": task, "stats": stats,
            "features": sorted(keys), "fps": fps, "retimed": abs(itsscale - 1) > 1e-9,
            "measured_span_s": span, "measured_frames": n_all,
            "source": {"root": rec["root"], "ep": rec["ep"], "inner": rec["inner"],
                       "cameras": rec["cameras"]}}


# ── dataset assembly ─────────────────────────────────────────────────────────
def numeric_features(schema: str, dims: dict) -> dict:
    if schema == "full":
        return {"state": {"dtype": "float32", "shape": [dims["state"]],
                          "names": ["state"]},
                "actions": {"dtype": "float32", "shape": [dims["actions"]],
                            "names": ["actions"]}}
    return {"joint_position": {"dtype": "float32", "shape": [7],
                               "names": ["joint_position"]},
            "gripper_position": {"dtype": "float32", "shape": [1],
                                 "names": ["gripper_position"]},
            "actions": {"dtype": "float32", "shape": [8], "names": ["actions"]}}


def video_feature(width: int, height: int, fps: float) -> dict:
    return {"dtype": "video", "shape": [height, width, 3],
            "names": ["height", "width", "channel"],
            "info": {"video.height": height, "video.width": width,
                     "video.codec": "h264", "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "video.fps": fps,
                     "video.channels": 3, "has_audio": False}}


def probe_size(path: Path) -> tuple:
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w and h:
            return w, h
    except Exception:
        pass
    return 640, 480


def write_dataset(target: str, recs: list, out_dir: Path, a) -> dict:
    """Convert every episode of one target and write the meta/ files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "videos", "meta"):
        shutil.rmtree(out_dir / sub, ignore_errors=True)
    # Decide the dataset's single rate BEFORE dispatching, from a sample of episodes: the
    # median of their median intervals, rounded. Every episode is then written and retimed
    # to that one value, so timestamps and info.json cannot disagree.
    target_fps = None
    if a.fps_mode == "measured":
        meds = []
        for r in recs[:max(1, a.rate_sample)]:
            try:
                _n, _span, med = measured_rate(json.loads(Path(r["json"]).read_text()))
            except Exception:
                continue
            if med and med > 0:
                meds.append(med)
        if meds:
            target_fps = max(1, round(1.0 / float(np.median(meds))))
            print(f"[cei_to_lerobot] {target} dataset fps = {target_fps} "
                  f"(median of {len(meds)} episode median intervals); every episode is "
                  f"written and retimed to it", flush=True)
    jobs = [(r, i, str(out_dir), a.schema, a.subsample, a.cameras, a.video_mode,
             a.wrist_from, a.default_prompt, not a.no_image_stats, a.fps_mode, target_fps)
            for i, r in enumerate(recs)]
    rows, errors = [], []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for got in pool.map(convert_episode, jobs, chunksize=4):
            (errors if got.get("error") else rows).append(got)
    if not rows:
        return {"target": target, "episodes": 0, "errors": errors}
    rows.sort(key=lambda r: r["episode_index"])

    # tasks are pooled across the dataset, and `index` is global, so both are assigned
    # here rather than per episode
    tasks: dict = {}
    for r in rows:
        tasks.setdefault(r["task"], len(tasks))
    import pyarrow.parquet as pq
    import pyarrow as pa
    running = 0
    for r in rows:
        chunk = r["episode_index"] // CHUNK_SIZE
        p = (out_dir / "data" / f"chunk-{chunk:03d}"
             / f"episode_{r['episode_index']:06d}.parquet")
        t = pq.read_table(p)
        n = t.num_rows
        t = t.set_column(t.schema.get_field_index("index"), "index",
                         pa.array(list(range(running, running + n)), pa.int64()))
        t = t.set_column(t.schema.get_field_index("task_index"), "task_index",
                         pa.array([tasks[r["task"]]] * n, pa.int64()))
        pq.write_table(t, p)
        r["stats"]["index"] = numeric_stats(
            np.arange(running, running + n, dtype=np.float64).reshape(-1, 1))
        r["stats"]["task_index"] = numeric_stats(
            np.full((n, 1), tasks[r["task"]], dtype=np.float64))
        running += n

    fps = rows[0]["fps"]
    fps = int(round(fps)) if abs(fps - round(fps)) < 1e-6 else fps
    first = recs[0]
    cam0 = next(iter(rows[0]["features"]), None)
    w, h = probe_size(out_dir / "videos" / "chunk-000" / cam0
                      / "episode_000000.mp4") if cam0 else (640, 480)
    vfeats = {f: video_feature(w, h, fps) for f in
              sorted({f for r in rows for f in r["features"]})}
    blob0 = json.loads(Path(first["json"]).read_text())
    dims = {"state": len(blob0["frames"][0]["qpos"]),
            "actions": len(blob0["frames"][0]["qpos"])}
    n_arm = len(blob0["frames"][0].get("arm_positions") or [])
    features = {**vfeats, **numeric_features(a.schema, dims),
                "timestamp": {"dtype": "float32", "shape": [1], "names": None},
                "frame_index": {"dtype": "int64", "shape": [1], "names": None},
                "episode_index": {"dtype": "int64", "shape": [1], "names": None},
                "index": {"dtype": "int64", "shape": [1], "names": None},
                "task_index": {"dtype": "int64", "shape": [1], "names": None}}
    total_frames = sum(r["length"] for r in rows)
    info = {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": target,
        "total_episodes": len(rows),
        "total_frames": total_frames,
        "total_tasks": len(tasks),
        "total_videos": sum(len(r["features"]) for r in rows),
        "total_chunks": (len(rows) + CHUNK_SIZE - 1) // CHUNK_SIZE,
        "chunks_size": CHUNK_SIZE,
        "fps": fps,
        "splits": {"train": f"0:{len(rows)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": ("videos/chunk-{episode_chunk:03d}/{video_key}/"
                       "episode_{episode_index:06d}.mp4"),
        "features": features,
        # provenance, so a dataset can be traced back and its compromises are legible
        "cei": {"generator": "scripts/cei_to_lerobot.py", "schema": a.schema,
                "episode_unit": a.episode_unit,
                "views_per_episode": (1 if a.episode_unit == "camera"
                                      else len(a.cameras)),
                "source_embodiment": blob0.get("source_embodiment"),
                "target_embodiment": target, "subsample": a.subsample,
                "final_roots": sorted({r["source"]["root"] for r in rows}),
                "filtered": not a.no_filter,
                "arm_padded": bool(a.schema == "droid" and n_arm < 7),
                "arm_joints": n_arm,
                "wrist_is_duplicate": (a.wrist_from if a.wrist_from != "none"
                                       else False),
                # The declared fps is the CONTAINER rate, which the parquet timestamps
                # match -- frame i lines up with state i either way. The measured rate is
                # the truth about wall-clock time, and it is ~half: DROID records at
                # ~15 Hz and droid2cei re-encoded at 30. Anything reasoning in SECONDS
                # (a control period, an action horizon as a duration) must use this.
                "declared_fps": fps,
                "fps_mode": a.fps_mode,
                "video_retimed": any(r.get("retimed") for r in rows),
                "measured_fps": (round(sum(r["measured_frames"] - 1 for r in rows
                                           if r.get("measured_span_s"))
                                       / max(1e-9, sum(r["measured_span_s"] for r in rows
                                                       if r.get("measured_span_s"))), 3)
                                 if any(r.get("measured_span_s") for r in rows) else None),
                "total_hours_real": (round(sum(r["measured_span_s"] for r in rows
                                               if r.get("measured_span_s")) / 3600.0, 2)
                                     if any(r.get("measured_span_s") for r in rows)
                                     else None)},
    }
    meta = out_dir / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text(json.dumps(info, indent=4))
    with open(meta / "tasks.jsonl", "w") as f:
        for task, i in sorted(tasks.items(), key=lambda kv: kv[1]):
            f.write(json.dumps({"task_index": i, "task": task}) + "\n")
    with open(meta / "episodes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"episode_index": r["episode_index"],
                                "tasks": [r["task"]], "length": r["length"]}) + "\n")
    with open(meta / "episodes_stats.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"episode_index": r["episode_index"],
                                "stats": r["stats"]}) + "\n")
    with open(meta / "cei_episodes.jsonl", "w") as f:      # provenance, not LeRobot's
        for r in rows:
            f.write(json.dumps({"episode_index": r["episode_index"],
                                **r["source"]}) + "\n")
    return {"target": target, "episodes": len(rows), "frames": total_frames,
            "tasks": len(tasks), "errors": errors, "dir": str(out_dir)}


# ── validation ───────────────────────────────────────────────────────────────
def validate(out_dir: Path) -> list:
    """Check a written dataset against its own metadata. Returns a list of problems."""
    import pyarrow.parquet as pq
    bad = []
    try:
        info = json.loads((out_dir / "meta" / "info.json").read_text())
    except Exception as exc:
        return [f"{out_dir}: unreadable info.json ({exc})"]
    eps = [json.loads(l) for l in
           (out_dir / "meta" / "episodes.jsonl").read_text().splitlines() if l.strip()]
    tasks = [json.loads(l) for l in
             (out_dir / "meta" / "tasks.jsonl").read_text().splitlines() if l.strip()]
    stats = [json.loads(l) for l in
             (out_dir / "meta" / "episodes_stats.jsonl").read_text().splitlines()
             if l.strip()]
    if len(eps) != info["total_episodes"]:
        bad.append(f"{out_dir}: episodes.jsonl has {len(eps)}, info says "
                   f"{info['total_episodes']}")
    if len(tasks) != info["total_tasks"]:
        bad.append(f"{out_dir}: tasks.jsonl has {len(tasks)}, info says "
                   f"{info['total_tasks']}")
    if len(stats) != len(eps):
        bad.append(f"{out_dir}: episodes_stats.jsonl has {len(stats)}, episodes "
                   f"{len(eps)}")
    if sum(e["length"] for e in eps) != info["total_frames"]:
        bad.append(f"{out_dir}: episode lengths sum to "
                   f"{sum(e['length'] for e in eps)}, info says {info['total_frames']}")
    known = set(t["task"] for t in tasks)
    running = 0
    vkeys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    for e in eps:
        i = e["episode_index"]
        p = out_dir / info["data_path"].format(episode_chunk=i // CHUNK_SIZE,
                                              episode_index=i)
        if not p.is_file():
            bad.append(f"{out_dir}: missing {p}")
            continue
        t = pq.read_table(p)
        if t.num_rows != e["length"]:
            bad.append(f"episode {i}: parquet has {t.num_rows} rows, meta says "
                       f"{e['length']}")
        missing = [k for k in info["features"]
                   if info["features"][k]["dtype"] != "video"
                   and k not in t.column_names]
        if missing:
            bad.append(f"episode {i}: parquet lacks {missing}")
        idx = t.column("index").to_pylist()
        if idx and idx[0] != running:
            bad.append(f"episode {i}: index starts at {idx[0]}, expected {running}")
        if idx != list(range(idx[0], idx[0] + len(idx))):
            bad.append(f"episode {i}: index is not contiguous")
        running += t.num_rows
        if any(x not in range(len(tasks)) for x in set(t.column("task_index").to_pylist())):
            bad.append(f"episode {i}: task_index out of range")
        if not set(e["tasks"]) <= known:
            bad.append(f"episode {i}: task not in tasks.jsonl")
        for k in vkeys:
            v = out_dir / info["video_path"].format(episode_chunk=i // CHUNK_SIZE,
                                                    video_key=k, episode_index=i)
            if not v.exists():
                bad.append(f"episode {i}: missing video {v}")
    # the keys openpi will ask for
    want = ({"state", "actions"} if "state" in info["features"]
            else {"joint_position", "gripper_position", "actions"})
    if not want <= set(info["features"]):
        bad.append(f"{out_dir}: openpi keys {sorted(want)} not all present")
    return bad


def try_lerobot(out_dir: Path, repo_id: str, python: str | None = None) -> str:
    """Load with lerobot itself -- the only check that proves the format.

    lerobot is usually NOT installed in the pipeline env (it pulls torch, datasets and a
    video decoder), so ``--lerobot_python`` runs the load in the interpreter that has it,
    e.g. the one openpi uses. Without it the check degrades to "skipped" rather than
    pretending the format was verified.
    """
    if python:
        code = (
            "import sys\n"
            "try:\n"
            "    from lerobot.datasets.lerobot_dataset import LeRobotDataset\n"
            "except Exception:\n"
            "    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset\n"
            f"ds = LeRobotDataset({repo_id!r}, root={str(out_dir)!r})\n"
            "it = ds[0]\n"
            "print(f'loaded with lerobot: {ds.num_episodes} episode(s), "
            "{ds.num_frames} frame(s), fps {ds.fps}')\n"
            "print('   first item: ' + ', '.join(f'{k}{tuple(v.shape)}' "
            "for k, v in sorted(it.items()) if hasattr(v, 'shape')))\n")
        r = subprocess.run([python, "-c", code], capture_output=True, text=True)
        if r.returncode != 0:
            return f"LOAD FAILED ({python}): {(r.stderr or r.stdout).strip().splitlines()[-1]}"
        return r.stdout.strip()
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except Exception:
        try:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        except Exception as exc:
            return f"lerobot not importable ({type(exc).__name__}), skipped"
    try:
        ds = LeRobotDataset(repo_id, root=str(out_dir))
        item = ds[0]
        return (f"loaded with lerobot: {ds.num_episodes} episode(s), "
                f"{ds.num_frames} frame(s), first item keys "
                f"{sorted(k for k in item)[:6]}…")
    except Exception as exc:
        return f"LOAD FAILED: {type(exc).__name__}: {exc}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final_root", nargs="+", default=None,
                    help="deliverable roots (default: every data/*_cei_final)")
    ap.add_argument("--out_root", default="data/lerobot",
                    help="one subdirectory per target embodiment is written here")
    ap.add_argument("--repo_id_template", default="spaces/{target}",
                    help="repo id recorded for each dataset; {target} is substituted")
    ap.add_argument("--schema", choices=("full", "droid"), default="full",
                    help="full = the target's own qpos as state/actions (keeps the "
                         "hand); droid = openpi's 7-joint + gripper DROID naming")
    ap.add_argument("--cameras", nargs="+", default=["ext1", "ext2"])
    ap.add_argument("--episode_unit", choices=("camera", "episode"), default="camera",
                    help="camera (default) = each exterior view is its OWN single-view "
                         "episode, so the dataset has one image feature and twice the "
                         "episodes, and a flagged camera costs only itself; episode = one "
                         "episode carrying both views as two features")
    ap.add_argument("--wrist_from", choices=("none", "ext1", "ext2"), default="none",
                    help="duplicate an exterior view as wrist_image_left, for configs "
                         "that require the key. It is NOT a wrist view.")
    ap.add_argument("--targets", nargs="+", default=None,
                    help="restrict to these target embodiments")
    ap.add_argument("--fps_mode", choices=("container", "measured"), default="container",
                    help="which rate the dataset DECLARES. container (default) keeps the "
                         "composites' 30 fps and hardlinks them, which is cheap and "
                         "self-consistent but describes ~15 Hz captures as 30 fps, so "
                         "anything reasoning in seconds is out by 2x. measured declares "
                         "the rate the timestamps show (~15) and RETIMES each video to "
                         "match by stream copy -- no re-encode and every frame kept, but "
                         "it writes new files, so the composites can no longer be "
                         "hardlinked (~750 KB per episode-camera).")
    ap.add_argument("--subsample", type=int, default=1,
                    help="keep every Nth frame and divide fps by N. The content is "
                         "ALREADY ~15 Hz despite the 30 fps container, so 2 gives ~7.5 Hz "
                         "of real rate, not DROID's 15. Re-encodes the video.")
    ap.add_argument("--video_mode", choices=("auto", "hardlink", "symlink", "copy"),
                    default="auto", help="auto tries hardlink, then symlink, then copy")
    ap.add_argument("--default_prompt", default="perform the demonstrated task",
                    help="used when an episode has no language annotation")
    ap.add_argument("--no_filter", action="store_true",
                    help="convert everything, including items the filter flagged")
    ap.add_argument("--allow_unreported", action="store_true",
                    help="admit deliverables the filter report does not mention. OFF by "
                         "default: an item rendered after the last filter pass has not "
                         "been judged, and converting it would put unchecked data in a "
                         "dataset labelled filtered. Re-run filter_final_data instead.")
    ap.add_argument("--allow_missing_camera", action="store_true",
                    help="admit an episode whose other camera was flagged or absent")
    ap.add_argument("--no_image_stats", action="store_true",
                    help="skip per-episode video statistics (a few decoded frames each)")
    ap.add_argument("--eval_frac", type=float, default=0.0,
                    help="hold out this fraction of TRAJECTORIES as a second dataset, "
                         "<target>_eval (0.001 = 0.1%%). Split by trajectory, never by "
                         "episode: with --episode_unit camera each trajectory is TWO "
                         "episodes (ext1, ext2), so an episode-level split would put two "
                         "views of the same demonstration on both sides and the eval "
                         "number would be meaningless. openpi has no validation loop, so "
                         "the held-out set is for offline evaluation -- but holding it out "
                         "of training is what makes that possible at all.")
    ap.add_argument("--eval_seed", type=int, default=0,
                    help="seed for choosing the held-out trajectories, so the same split "
                         "is reproducible across re-exports")
    ap.add_argument("--rate_sample", type=int, default=25,
                    help="episode JSONs sampled in --dry_run to MEASURE the frame "
                         "interval, since the declared fps is wrong (30 claimed, ~15 Hz "
                         "actual). The writing run measures every episode.")
    ap.add_argument("--limit", type=int, default=0, help="episodes per target")
    ap.add_argument("--include", default=None,
                    help="export only episodes whose name matches this regex (e.g. '^cube_in_bowl_')")
    ap.add_argument("--episodes_file", default=None,
                    help="export only the episodes named in this file (one name per line; "
                         "'#' comments), e.g. a mixture drawn from several --final_root")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    ap.add_argument("--lerobot_python", default=None,
                    help="interpreter that has lerobot installed; the written dataset is "
                         "loaded with it as the final check. Without it, that check is "
                         "skipped rather than silently assumed to pass.")
    ap.add_argument("--validate_only", action="store_true",
                    help="check the datasets already under --out_root and exit")
    ap.add_argument("--dry_run", action="store_true",
                    help="report what would be converted, write nothing")
    apply_config(ap, "scripts.cei_to_lerobot")
    a = ap.parse_args()

    out_root = Path(a.out_root)
    if a.validate_only:
        dirs = sorted(p for p in out_root.iterdir()
                      if (p / "meta" / "info.json").is_file()) if out_root.is_dir() else []
        if not dirs:
            print(f"FATAL: no datasets under {out_root}", file=sys.stderr)
            return 1
        rc = 0
        for d in dirs:
            bad = validate(d)
            print(f"[{d.name}] {'OK' if not bad else str(len(bad)) + ' PROBLEM(S)'}")
            for b in bad[:20]:
                print(f"    {b}")
            rc |= bool(bad)
            print(f"    {try_lerobot(d, a.repo_id_template.format(target=d.name), a.lerobot_python)}")
        return rc

    roots = ([Path(r) for r in a.final_root] if a.final_root
             else sorted(Path("data").glob("*_cei_final")))
    roots = [r for r in roots if r.is_dir()]
    if not roots:
        print("FATAL: no *_cei_final roots found; pass --final_root", file=sys.stderr)
        return 1
    t0 = time.monotonic()
    episodes = None
    if a.episodes_file:
        episodes = {ln.split("#", 1)[0].strip() for ln in Path(a.episodes_file).read_text().splitlines()}
        episodes.discard("")
        print(f"[cei_to_lerobot] episodes_file {a.episodes_file}: {len(episodes)} episode name(s)")
    by_target, stats = discover(roots, a.cameras, a.no_filter,
                                a.allow_missing_camera, a.limit, a.allow_unreported,
                                a.episode_unit, a.targets, a.include, episodes)
    if a.targets:
        # Name the targets that ARE there. A typo or a batch whose renders are not
        # finished otherwise ends in a bare "nothing to convert", which on a cluster
        # means reading logs to discover a one-word mistake.
        missing = [t for t in a.targets if t not in by_target]
        if missing:
            # list the target DIRECTORIES that exist, since the walk skipped them and
            # by_target cannot say what else was there
            present = sorted({p.name for r in roots for p in Path(r).iterdir()
                              if p.is_dir()})
            print(f"[cei_to_lerobot] --targets {' '.join(missing)}: no admitted "
                  f"deliverables. Target directories present: "
                  f"{', '.join(present) if present else '<none>'}", file=sys.stderr)
        by_target = {k: v for k, v in by_target.items() if k in a.targets}
    print(f"[cei_to_lerobot] roots: {', '.join(str(r) for r in roots)}")
    print(f"[cei_to_lerobot] {stats['seen']} deliverable(s) seen; "
          f"{stats['flagged']} (episode, camera) flagged by the filter; "
          f"{stats['unjudged']} not mentioned in any report; "
          f"{stats['incomplete']} episode(s) dropped for an incomplete camera set; "
          f"{stats['no_json']} without an episode JSON")
    if stats["unjudged"]:
        print(f"[cei_to_lerobot] WARNING: {stats['unjudged']} (episode, camera) exist on "
              f"disk but are mentioned in no filter report, so they were never judged "
              f"and are EXCLUDED. Per root — rescan only the ones listed:",
              file=sys.stderr)
        for r, n in sorted(stats["unjudged_by_root"].items(), key=lambda kv: -kv[1]):
            ok = stats["judged_by_root"].get(r, 0)
            print(f"                  {Path(r).name:32s} {n:7d} unjudged / "
                  f"{ok + n} on disk"
                  f"   -> python scripts/filter_final_data.py --final_root {r} --rescan",
                  file=sys.stderr)
        for e in stats["unjudged_examples"]:
            print(f"                  e.g. {e}", file=sys.stderr)
        print(f"                  (or --allow_unreported to convert them unchecked)",
              file=sys.stderr)
    if stats["by_reason"]:
        print("[cei_to_lerobot] filter reasons in the source reports:")
        for r, c in sorted(stats["by_reason"].items(), key=lambda kv: -kv[1]):
            print(f"                  {r:30s} {c}")
    if not by_target:
        print("FATAL: nothing to convert", file=sys.stderr)
        return 1
    print(f"[cei_to_lerobot] {len(by_target)} target(s), schema={a.schema}, "
          f"episode_unit={a.episode_unit}, subsample={a.subsample}:")
    fps_nom = 30.0 / max(1, a.subsample)
    # The declared rate is wrong (see measured_rate), so sample real spans instead of
    # multiplying by it. A sample, because this runs before anything is converted and the
    # JSONs are the expensive part; the writing run measures every episode.
    sample_dt = None
    probe = [r for recs in by_target.values() for r in recs][:a.rate_sample]
    spans, med_dts = [], []
    for r in probe:
        try:
            n, span, med = measured_rate(json.loads(Path(r["json"]).read_text()))
        except Exception:
            continue
        if span and n > 1:
            spans.append(span / (n - 1))
            if med:
                med_dts.append(med)
    if spans:
        sample_dt = float(np.median(spans))
        med = float(np.median(med_dts)) if med_dts else sample_dt
        print(f"[cei_to_lerobot] MEASURED from {len(spans)} episode(s): mean interval "
              f"{1000 * sample_dt:.1f} ms ({1 / sample_dt:.2f} Hz, what HOURS use), "
              f"median interval {1000 * med:.1f} ms ({1 / med:.2f} Hz -> would declare "
              f"{round(1 / med)} fps). The JSON and the mp4 both claim {fps_nom:g}.")
    for t, recs in sorted(by_target.items()):
        known = [r["frames"] for r in recs if r.get("frames")]
        if not known:
            print(f"                  {t:20s} {len(recs):6d} episode(s)")
            continue
        # scale by coverage: some items may predate the frame-count column
        mean_n = sum(known) / len(known)
        frames = mean_n * len(recs)
        dt = sample_dt if sample_dt else 1.0 / fps_nom
        hours = frames * dt / 3600.0
        uniq = len({(r["root"], r["ep"], r["inner"]) for r in recs})
        uniq_hours = mean_n * uniq * dt / 3600.0
        print(f"                  {t:20s} {len(recs):6d} episode(s)  "
              f"~{frames / 1e6:.1f}M frames  {hours:7.1f} h real time"
              f"   ({uniq} distinct trajectory(ies) = {uniq_hours:.1f} h, "
              f"each view counted once)"
              + ("" if len(known) == len(recs)
                 else f"   [mean {mean_n:.0f} frames from {100 * len(known) / len(recs):.0f}% "
                      f"with a count]"))
    if a.dry_run:
        print("\n[cei_to_lerobot] --dry_run: nothing written.")
        return 0

    # Hold out whole TRAJECTORIES before anything is written, so no episode of a held-out
    # trajectory can reach the training set through its other camera.
    eval_by_target: dict = {}
    if a.eval_frac and a.eval_frac > 0:
        import random
        for t, recs in sorted(by_target.items()):
            trajs = sorted({(r["root"], r["ep"], r["inner"]) for r in recs})
            k = max(1, int(round(len(trajs) * a.eval_frac)))
            held = set(random.Random(a.eval_seed).sample(trajs, k))
            eval_by_target[t] = [r for r in recs
                                 if (r["root"], r["ep"], r["inner"]) in held]
            by_target[t] = [r for r in recs
                            if (r["root"], r["ep"], r["inner"]) not in held]
            print(f"[cei_to_lerobot] {t}: held out {k} of {len(trajs)} trajectory(ies) "
                  f"({100 * k / len(trajs):.3f}%) = {len(eval_by_target[t])} eval "
                  f"episode(s); {len(by_target[t])} remain for training", flush=True)

    summary = []
    for t, recs in sorted(by_target.items()):
        out_dir = out_root / t
        print(f"\n[cei_to_lerobot] {t}: {len(recs)} episode(s) -> {out_dir}", flush=True)
        got = write_dataset(t, recs, out_dir, a)
        summary.append(got)
        if got["episodes"]:
            print(f"[cei_to_lerobot] {t}: {got['episodes']} episode(s), "
                  f"{got['frames']} frame(s), {got['tasks']} task(s)   "
                  f"[{time.monotonic() - t0:.1f}s]", flush=True)
        for e in got["errors"][:5]:
            print(f"    FAILED {e.get('rec', {}).get('ep')}: {e.get('error')}",
                  file=sys.stderr)

    for t, recs in sorted(eval_by_target.items()):
        if not recs:
            continue
        out_dir = out_root / f"{t}_eval"
        print(f"\n[cei_to_lerobot] {t} EVAL: {len(recs)} episode(s) -> {out_dir}", flush=True)
        got = write_dataset(f"{t}_eval", recs, out_dir, a)
        summary.append(got)
        if got["episodes"]:
            print(f"[cei_to_lerobot] {t}_eval: {got['episodes']} episode(s), "
                  f"{got['frames']} frame(s)", flush=True)

    print("\n" + "=" * 78)
    rc = 0
    for got in summary:
        if not got["episodes"]:
            continue
        d = Path(got["dir"])
        bad = validate(d)
        rc |= bool(bad)
        print(f"{got['target']:20s} {got['episodes']:6d} ep  "
              f"{got['frames']:9d} frames  {'OK' if not bad else 'PROBLEMS'}")
        for b in bad[:10]:
            print(f"    {b}")
        print(f"    {try_lerobot(d, a.repo_id_template.format(target=got['target']), a.lerobot_python)}")
    print("=" * 78)
    print(f"wrote {out_root}/<target>/ for {len(summary)} target(s)   "
          f"[{time.monotonic() - t0:.1f}s]")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
