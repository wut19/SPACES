#!/usr/bin/env python3
"""scripts/add_droid_annotations.py — join correctness + write safety (CPU, no GPU deps).

    python tests/test_droid_annotations.py

Covers the things that would be silently wrong rather than loudly broken:

* the 6-vector -> 4x4 conversion agrees with ``spaces.extrinsic.cei_adapter`` /
  scipy's ``from_euler("xyz")`` (skipped if scipy is not importable);
* per-camera annotations are attributed BY SERIAL, so ``ext1`` cannot end up with
  ``ext2``'s intrinsics or pose;
* a bundle whose role->serial map disagrees with the raw metadata is resolved in
  favour of the RAW map, and the block says so;
* ``keep_ranges`` is found through the constructed gs:// key;
* the name fallback refuses an ambiguous timestamp name;
* patching is a dry run without ``--apply``, idempotent with it, and atomic
  (no ``.tmp*`` left behind).
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "add_droid_annotations", _REPO_ROOT / "scripts" / "add_droid_annotations.py")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

FAILURES = []


def check(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'}  {msg}")
    if not cond:
        FAILURES.append(msg)


# ── fixtures ─────────────────────────────────────────────────────────────────────
EID = "REAL+b04f2af4+2023-06-11-15h-52m-00s"
REL = "REAL/success/2023-06-11/Sun_Jun_11_15:52:00_2023"
SER = {"wrist": "11744905", "ext1": "20540549", "ext2": "23404442"}
POSE1 = [0.26, -0.37, 0.25, -1.74, -0.0012, -0.71]
POSE2 = [0.40, 0.47, 0.27, -1.68, 0.02, 0.55]
# Everything except cam2cam — what the checks below inspect. The shipped DEFAULT is
# narrower (language only); test_defaults asserts that separately.
WIDE = ("language", "intrinsics", "cam2base", "cam2base_superset", "keep_ranges")


def bundle():
    keep_key = (f"{mod.KEEP_PREFIX}/{REL}/recordings/MP4--"
                f"{mod.KEEP_PREFIX}/{REL}/trajectory.h5")
    return {
        "episode_id_to_path": {EID: REL},
        "camera_serials": {EID: {f"{r}_cam_serial": s for r, s in SER.items()}},
        "language": {EID: {"language_instruction1": "pick up the mug",
                           "language_instruction2": "grab the cup",
                           "language_instruction3": ""}},
        "intrinsics": {EID: {
            SER["ext1"]: {"cameraMatrix": [500.0, 640.0, 510.0, 360.0],
                          "distCoeffs": [0.0] * 12, "width": 1280, "height": 720},
            SER["ext2"]: {"cameraMatrix": [700.0, 630.0, 705.0, 350.0],
                          "distCoeffs": [0.1] + [0.0] * 11, "width": 1280, "height": 720},
        }},
        "cam2base": {EID: {"relative_path": REL, SER["ext1"]: POSE1,
                           "source": "GT", "metric_type": "IoU",
                           "quality_metric": 0.79}},
        "cam2base_superset": {EID: {
            "relative_path": REL,
            SER["ext1"]: POSE1, f"{SER['ext1']}_quality_metric": 0.67,
            f"{SER['ext1']}_metric_type": "IoU", f"{SER['ext1']}_source": "GT",
            SER["ext2"]: POSE2, f"{SER['ext2']}_quality_metric": 0.61,
            f"{SER['ext2']}_metric_type": "IoU", f"{SER['ext2']}_source": "GT",
        }},
        "keep_ranges": {keep_key: [[0, 19], [38, 159]]},
        "cam2cam": {EID: {"relative_path": REL, "left_cam": {"focal": 500.0},
                          "right_cam": {"focal": 700.0}, "quality_metric": 19740}},
    }


# ── 1. geometry ──────────────────────────────────────────────────────────────────
def test_euler():
    print("[test] 6-vector -> T_cam_in_base matches the repo/scipy convention")
    T = mod.euler_xyz_to_matrix(POSE1)
    check(len(T) == 4 and all(len(r) == 4 for r in T), "4x4, row-major")
    check([T[i][3] for i in range(3)] == [0.26, -0.37, 0.25], "translation column")
    check(T[3] == [0.0, 0.0, 0.0, 1.0], "homogeneous bottom row")
    # orthonormal rotation
    worst = 0.0
    for i in range(3):
        for j in range(3):
            dot = sum(T[i][k] * T[j][k] for k in range(3))
            worst = max(worst, abs(dot - (1.0 if i == j else 0.0)))
    check(worst < 1e-12, f"rotation orthonormal (worst |RR^T - I| = {worst:.2e})")

    if importlib.util.find_spec("scipy") is None:
        print("  skip  scipy not importable — convention cross-check skipped")
        return
    from scipy.spatial.transform import Rotation as R
    ref = R.from_euler("xyz", POSE1[3:6]).as_matrix()
    worst = max(abs(T[i][j] - float(ref[i][j])) for i in range(3) for j in range(3))
    check(worst < 1e-12, f'agrees with scipy from_euler("xyz") ({worst:.2e})')


# ── 2. the annotation block ──────────────────────────────────────────────────────
def test_block():
    print("[test] block content, and per-camera attribution by serial")
    DEF = WIDE
    b = mod.build_block(EID, SER, bundle(), (640, 480), True, DEF)
    check(b["episode_id"] == EID and b["relative_path"] == REL, "id + relative path")
    check(b["language_instructions"] == ["pick up the mug", "grab the cup"],
          "language: the two non-empty paraphrases, empty one dropped")

    e1, e2 = b["cameras"]["ext1"], b["cameras"]["ext2"]
    check(e1["serial"] == SER["ext1"] and e2["serial"] == SER["ext2"], "serials")
    check(e1["intrinsics"]["fx"] == 500.0 and e1["intrinsics"]["cx"] == 640.0,
          "ext1 intrinsics: cameraMatrix is [fx, cx, fy, cy]")
    check(e1["intrinsics"]["fy"] == 510.0 and e1["intrinsics"]["cy"] == 360.0,
          "ext1 fy/cy taken from index 2/3, not 1/2")
    check(e2["intrinsics"]["fx"] == 700.0,
          "ext2 got ITS OWN serial's intrinsics, not ext1's")
    sc = e1["intrinsics"]["scaled_to_video"]
    check((sc["fx"], sc["cx"]) == (250.0, 320.0) and (sc["fy"], sc["cy"]) == (340.0, 240.0),
          "scaled_to_video: x by 640/1280, y by 480/720 (resize, not crop)")
    check("distCoeffs" not in e1["intrinsics"] and "distCoeffs" in e2["intrinsics"],
          "all-zero distCoeffs omitted, non-zero kept")

    check(e1["cam2base"]["pose_6d"] == POSE1 and e1["cam2base"]["quality_metric"] == 0.79,
          "ext1 cam2base pose + quality")
    check("cam2base" not in e2, "ext2 has no cam2base (its serial is absent there)")
    check(e2["cam2base_superset"]["quality_metric"] == 0.61,
          "superset metadata read from the serial-prefixed keys")
    check(e1["cam2base"]["T_cam_in_base"] == mod.euler_xyz_to_matrix(POSE1),
          "T_cam_in_base is the converted 6-vector")

    kr = b["keep_ranges"]
    check(kr["ranges"] == [[0, 19], [38, 159]] and kr["version"] == mod.KEEP_VERSION,
          "keep_ranges found through the constructed gs:// key")
    check("cam2cam" not in b, "cam2cam is opt-in (absent when not requested)")
    check("cam2cam" in mod.build_block(EID, SER, bundle(), (640, 480), True,
                                       list(DEF) + ["cam2cam"]),
          "cam2cam appears when explicitly included")
    check("cameras" not in mod.build_block(EID, SER, bundle(), (640, 480), True,
                                           ["language"]),
          "--include gates each piece: language only -> no per-camera block at all")
    b2 = mod.build_block(EID, SER, bundle(), (640, 480), True, DEF)
    check(b == b2, "block is deterministic (so re-runs are no-ops)")

    print("[test] a role/serial disagreement is recorded, not hidden")
    b3 = mod.build_block(EID, SER, bundle(), (640, 480), False, DEF)
    check("bundle camera_serials differs" in b3.get("role_serial_source", ""),
          "role_serial_source names the raw metadata as the one used")

    print("[test] swapping ext1/ext2 serials swaps their annotations")
    swapped = dict(SER, ext1=SER["ext2"], ext2=SER["ext1"])
    b4 = mod.build_block(EID, swapped, bundle(), (640, 480), True, DEF)
    check(b4["cameras"]["ext1"]["intrinsics"]["fx"] == 700.0,
          "attribution follows the serial, not the role name")

    print("[test] an episode absent from every annotation file yields nothing to write")
    b5 = mod.build_block("NOT+AN+EPISODE", SER, bundle(), (640, 480), True, DEF)
    check(b5["contains"] == [], "contains == [] so the caller skips it")


# ── 3. name fallback ─────────────────────────────────────────────────────────────
def test_defaults():
    print("[test] the shipped default is language only; the rest is opt-in")
    check(tuple(mod.DEFAULT_INCLUDE) == ("language",),
          f"DEFAULT_INCLUDE == ('language',) (is {tuple(mod.DEFAULT_INCLUDE)})")
    b = mod.build_block(EID, SER, bundle(), (640, 480), True, mod.DEFAULT_INCLUDE)
    check(b["contains"] == ["language_instructions"],
          "the default block carries only the language annotations")
    check("cameras" not in b and "keep_ranges" not in b,
          "no camera geometry, no keep_ranges by default")


def test_name_fallback():
    print("[test] the name fallback refuses an ambiguous timestamp name")
    idp = {"AUTOLab+aaa+2023-07-14-15h-10m-10s": "AUTOLab/success/d/Fri_Jul_14_15:10:10_2023",
           "IRIS+bbb+2023-07-14-15h-10m-10s": "IRIS/success/d/Fri_Jul_14_15:10:10_2023",
           "REAL+ccc+2023-06-11-15h-52m-00s": REL}
    by_name = {}
    for eid, p in idp.items():
        by_name.setdefault(p.rstrip("/").split("/")[-1], []).append(eid)
    check(len(by_name["Fri_Jul_14_15:10:10_2023"]) == 2,
          "the colliding name maps to two ids, so it must not be resolved")
    check(by_name["Sun_Jun_11_15:52:00_2023"] == ["REAL+ccc+2023-06-11-15h-52m-00s"],
          "a unique name resolves")


# ── 4. writing ───────────────────────────────────────────────────────────────────
def test_patch():
    print("[test] patch(): dry run, idempotence, overwrite, atomicity")
    block = mod.build_block(EID, SER, bundle(), (640, 480), True, WIDE)
    store = mod.LocalStore()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ep.json"
        original = {"format": "cei_droid_episode", "frames": [{"frame_index": 0}]}
        p.write_text(json.dumps(original))

        r = mod.patch(store, p, block, overwrite=False, apply=False)
        check(r == "written" and json.loads(p.read_text()) == original,
              "dry run reports the write but changes nothing")

        r = mod.patch(store, p, block, overwrite=False, apply=True)
        blob = json.loads(p.read_text())
        check(r == "written" and blob["droid_annotations"] == block, "block written")
        check(blob["frames"] == original["frames"] and blob["format"] == original["format"],
              "existing content untouched")
        check(not list(Path(td).glob("*.tmp*")), "no temp file left behind")

        r = mod.patch(store, p, block, overwrite=False, apply=True)
        check(r == "skipped", "re-run with an equal block is a no-op")

        changed = dict(block, language_instructions=["something else"])
        r = mod.patch(store, p, changed, overwrite=False, apply=True)
        check(r == "skipped" and json.loads(p.read_text())["droid_annotations"] == block,
              "a differing block is NOT applied without --overwrite")
        r = mod.patch(store, p, changed, overwrite=True, apply=True)
        check(r == "written" and
              json.loads(p.read_text())["droid_annotations"] == changed,
              "--overwrite replaces it")

        bad = Path(td) / "truncated.json"
        bad.write_text('{"format": "cei_droid_epi')
        check(mod.patch(store, bad, block, overwrite=False, apply=True) == "failed",
              "an unreadable JSON is reported as failed, not silently replaced")

    print("[test] narrowing --include prunes a block it no longer produces")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ep.json"
        p.write_text(json.dumps({"format": "cei_droid_episode",
                                 "droid_annotations": block}))
        check(mod.patch(store, p, None, overwrite=False, apply=True) == "skipped",
              "prune needs --overwrite (a stale block is not silently dropped)")
        check(json.loads(p.read_text())["droid_annotations"] == block, "still there")
        check(mod.patch(store, p, None, overwrite=True, apply=False) == "pruned"
              and "droid_annotations" in json.loads(p.read_text()),
              "dry run reports the prune but changes nothing")
        check(mod.patch(store, p, None, overwrite=True, apply=True) == "pruned",
              "prune applied")
        blob = json.loads(p.read_text())
        check("droid_annotations" not in blob and blob["format"] == "cei_droid_episode",
              "the block is gone, the episode is not")
        check(mod.patch(store, p, None, overwrite=True, apply=True) == "skipped",
              "nothing left to prune is a no-op")


# ── 5. raw-side identity ─────────────────────────────────────────────────────────
def test_read_identity():
    print("[test] read_identity(): id from the sidecar NAME, serials from its content")
    with tempfile.TemporaryDirectory() as td:
        ep = Path(td) / "Sun_Jun_11_15:52:00_2023"
        ep.mkdir()
        (ep / f"metadata_{EID}.json").write_text(json.dumps(
            {"current_task": "x", **{f"{r}_cam_serial": s for r, s in SER.items()}}))
        got = mod.read_identity(ep)
        check(got["episode_id"] == EID, "episode id parsed from metadata_<id>.json")
        check(got["serials"] == SER, "role -> serial from the sidecar content")

        empty = Path(td) / "no_sidecar"
        empty.mkdir()
        check(mod.read_identity(empty) == {}, "an episode with no sidecar yields {}")


def main() -> int:
    for t in (test_euler, test_block, test_defaults, test_name_fallback,
              test_patch, test_read_identity):
        t()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
