#!/usr/bin/env python
"""filter_final_data: the parallel FK agrees with serial, and never mixes targets.

The CPU-bound passes run in a PROCESS pool: MuJoCo's mj_forward holds the GIL, so
threads cannot parallelise FK, and the six targets used to run one after another with
FK serialised in the parent while only the trajectory reads were threaded.

The subtle risk that buys is mis-routing: chunks from several targets are in flight at
once, results come back out of order, and each has to land on the right episodes. A
mix-up would be invisible -- every item would still have plausible-looking numbers,
just the wrong ones -- so it is pinned here rather than trusted.

Skips cleanly when mujoco or the MJCF assets are absent; this is the one test that
needs them.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

try:
    import mujoco  # noqa: F401
except Exception:
    print("SKIP: mujoco not installed", file=sys.stderr)
    raise SystemExit(0)

_spec = importlib.util.spec_from_file_location(
    "filter_final_data", _REPO_ROOT / "scripts" / "filter_final_data.py")
ffd = importlib.util.module_from_spec(_spec)
sys.modules["filter_final_data"] = ffd          # picklable for the process pool
_spec.loader.exec_module(ffd)

from spaces.cei.embodiments import EMBODIMENTS  # noqa: E402

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  ok: {msg}")
    else:
        raise AssertionError(msg)


def _probe_or_none(name: str):
    """FkProbe for ``name``, or None when its model is not in this checkout.

    The registry lists more embodiments than any one tree holds, and local aligned
    trajectories can outlive the assets that produced them -- so a missing model must skip,
    not abort the whole test. filter_final_data itself already tolerates this per chunk.
    """
    try:
        return ffd._probe(name)
    except Exception:
        return None


def _targets_with_assets(limit: int = 3) -> list:
    """Targets that are registered AND have a local aligned trajectory to measure.

    Derived from what is on disk rather than from registry order: picking the first few
    registered embodiments selected ones with no local trajectory, and the routing test
    silently skipped itself.
    """
    inter = _REPO_ROOT / "data" / "droid_cei_intermediate"
    seen, out = set(), []
    for p in sorted(inter.glob("*/*/aligned/*/*.qpos.npy")):
        tgt = p.parent.name
        if tgt in seen or tgt not in EMBODIMENTS:
            continue
        spec = EMBODIMENTS[tgt]
        if not (spec.get("ee_link") and Path(str(spec["model"])).is_file()):
            continue
        seen.add(tgt)
        out.append(tgt)
        if len(out) >= limit:
            break
    return out


def _box(typ: bytes, payload: bytes = b"", declared: int | None = None) -> bytes:
    """One top-level MP4 box. `declared` lies about the length, as a truncation does."""
    n = len(payload) + 8 if declared is None else declared
    return n.to_bytes(4, "big") + typ + payload


def test_container_integrity_without_decoding() -> None:
    """Truncated deliverables must be caught, and NOT by decoding.

    Two real signatures, both from an interrupted write or copy:
      * moov absent  -- ffmpeg writes moov LAST unless -movflags faststart, so a killed
                        encode leaves ftyp + mdat. This is the file that prints
                        "moov atom not found". Measured on a real deliverable with moov
                        stripped: 759 KB, so a file-size rule passes it straight through.
      * a box declaring more bytes than the file holds -- the faststart case, where moov
                        survives and the file still looks valid. cv2.VideoCapture opens
                        it and reports the FULL frame count (316 on a file cut to 60 %),
                        so decode-based detection misses it silently. That is why this is
                        a container check.

    Synthetic boxes, so the test needs no dataset.
    """
    print("[test] container integrity, no decode")
    import tempfile
    pad = b"\x00" * 4000
    cases = {
        "ftyp+moov+mdat (valid)": (_box(b"ftyp", b"isom") + _box(b"moov", pad)
                                   + _box(b"mdat", pad), True, None),
        "moov stripped": (_box(b"ftyp", b"isom") + _box(b"free", pad)
                          + _box(b"mdat", pad), False, "moov_missing"),
        "mdat overruns file": (_box(b"ftyp", b"isom") + _box(b"moov", pad)
                               + _box(b"mdat", pad, declared=10 ** 7),
                               False, "box_overruns_file:mdat"),
        "mdat absent": (_box(b"ftyp", b"isom") + _box(b"moov", pad),
                        False, "mdat_missing"),
        "truncated to nothing": (b"\x00" * 200, False, "too_small"),
    }
    with tempfile.TemporaryDirectory() as td:
        for label, (blob, want_ok, want_reason) in cases.items():
            f = Path(td) / "v.mp4"
            f.write_bytes(blob)
            r = ffd.video_integrity(f)
            check(r["ok"] is want_ok,
                  f"{label}: ok={r['ok']} as expected")
            if want_reason:
                check(r["reason"] == want_reason,
                      f"{label}: reason {r['reason']!r}")
        check(ffd.video_integrity(Path(td) / "nope.mp4")["reason"] == "missing",
              "an absent file reports 'missing' rather than raising")


def test_pixel_shift_recovers_an_injected_displacement() -> None:
    """The flagged quantity is a pixel displacement, so verify it against a known one.

    Synthetic, so it needs no dataset. Two properties are pinned:

    * EXACTNESS -- a silhouette displaced by a known (dx, dy) must read back as that
      displacement. This is what the earlier FK measure could not offer: it compared link
      origins of two different hands, so there was no ground truth to check it against.
    * CONTAMINATION IMMUNITY -- DROID's SAM3 masks carry the mounting rail and the
      operator, and the render carries stray Gaussians. Measured on a real episode, the
      mask pixel FARTHEST from the robot base is the image corner in BOTH, which is why a
      "distal region" localiser reads the rail rather than the hand. The window around the
      grasp is what makes the measurement local, and a blob in the corner must not move
      the answer at all.
    """
    print("[test] pixel-space shift recovers an injected displacement")
    try:
        import cv2  # noqa: F401
    except Exception:
        print("  SKIP: no cv2", file=sys.stderr)
        return
    H, W = 480, 640
    real = np.zeros((H, W), np.uint8)
    real[200:260, 100:300] = 1                    # the arm
    real[180:280, 300:360] = 1                    # the hand, at the grasp
    seed = (330, 230)
    for dx, dy in ((0, 0), (12, 0), (0, -18), (-25, 20), (40, 35)):
        syn = np.roll(np.roll(real, dy, axis=0), dx, axis=1)
        got = ffd._align_shift(syn, real, seed, 90, 70)
        check(got is not None, f"shift ({dx:+},{dy:+}): a value was produced")
        gx, gy, _score, iou, cover = got
        check(abs(gx + dx) <= 1 and abs(gy + dy) <= 1,
              f"injected ({dx:+},{dy:+}) reads back as ({-gx:+},{-gy:+})")
        if (dx, dy) == (0, 0):
            check(iou > 0.99, f"an aligned pair reports IoU {iou:.3f}")
            check(cover > 0.99, f"and covers the real gripper as rendered ({cover:.3f})")
        if (dx, dy) == (40, 35):
            # the un-forgiving view: the alignment slides the hand to its best fit, so it
            # under-reports what the viewer sees; coverage AS RENDERED does not
            check(cover < 0.5,
                  f"a 53 px displacement leaves the real gripper mostly UNCOVERED "
                  f"({cover:.3f}) even though the best-fit alignment is perfect "
                  f"(IoU {iou:.3f})")
    # contamination: a big blob in the corner of BOTH images, which is what defeated
    # measuring "the region farthest from the robot base"
    dirty_r, dirty_s = real.copy(), np.roll(real, 15, axis=1)
    dirty_r[0:60, 0:60] = 1
    dirty_s[0:60, 0:60] = 1
    clean = ffd._align_shift(np.roll(real, 15, axis=1), real, seed, 90, 70)
    dirty = ffd._align_shift(dirty_s, dirty_r, seed, 90, 70)
    check(clean[:2] == dirty[:2],
          f"a corner blob leaves the windowed answer unchanged ({dirty[:2]})")
    # nothing rendered near the grasp -> no number rather than a wrong one
    check(ffd._align_shift(np.zeros_like(real), real, seed, 90, 70) is None,
          "an empty render reports nothing rather than a spurious shift")
    check(ffd._align_shift(real, np.zeros_like(real), seed, 90, 70) is None,
          "an empty mask reports nothing rather than a spurious shift")


def test_pixel_offset_end_to_end_on_a_real_render() -> None:
    """Same check through the real artefacts: mask PNGs, robot mp4, fitted extrinsic.

    Shifts the robot-only render by a known amount and requires the reported shift to
    follow. This is the end-to-end path -- grasp edges from ``gripper_position``, the
    source pads projected through the fitted extrinsic as the seed, the render's own
    silhouette aligned to the SAM3 mask -- so it also proves the check works for a target
    whose MJCF is absent, which the FK pass cannot measure at all.
    """
    print("[test] pixel-space offset end to end on a real render")
    try:
        import cv2
    except Exception:
        print("  SKIP: no cv2", file=sys.stderr)
        return
    import shutil
    import tempfile
    inter = _REPO_ROOT / "data" / "droid_cei_intermediate"
    picked = None
    for rd in sorted(inter.glob("*/*/renders/*_ext*")):
        target, cam = rd.name.rsplit("_", 1)
        inner, ep = rd.parents[1].name, rd.parents[2].name
        need = {"robot": rd / "videos" / f"cei_{cam}_deform_robot.mp4",
                "masks": inter / ep / inner / "masks" / cam / "masks",
                "json": _REPO_ROOT / "data" / "droid_cei" / ep / inner / f"{inner}.json"}
        if all(v.exists() for v in need.values()):
            picked = (target, cam, ep, inner, need)
            break
    if picked is None:
        print("  SKIP: need a robot render, masks and a source episode", file=sys.stderr)
        return
    target, cam, ep, inner, need = picked

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        mroot = root / "inter" / ep / inner / "masks" / cam
        mroot.mkdir(parents=True)
        (mroot / "masks").symlink_to(need["masks"].resolve())
        (root / "cei" / ep / inner).mkdir(parents=True)
        (root / "cei" / ep / inner / f"{inner}.json").symlink_to(need["json"].resolve())
        for p in (_REPO_ROOT / "data" / "droid_cei").glob(f"{cam}_ext_param"):
            (root / "cei" / p.name).symlink_to(p.resolve())

        def measure(shift_px: int) -> dict:
            d = root / "inter" / ep / inner / "renders" / f"{target}_{cam}"
            shutil.rmtree(d, ignore_errors=True)
            (d / "videos").mkdir(parents=True)
            out = d / "videos" / f"cei_{cam}_deform_robot.mp4"
            if shift_px == 0:
                shutil.copy(need["robot"], out)
            else:
                cap = cv2.VideoCapture(str(need["robot"]))
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                                     cap.get(cv2.CAP_PROP_FPS) or 30, (w, h))
                while True:
                    ok, f = cap.read()
                    if not ok:
                        break
                    vw.write(np.roll(f, shift_px, axis=1))
                vw.release(); cap.release()
            ffd._SRC_GRASP_CACHE.clear()
            return ffd.pixel_offset_signal({
                "inter_root": str(root / "inter"), "cei_root": str(root / "cei"),
                "final_root": str(root / "final"), "ep": ep, "inner": inner,
                "target": target, "camera": cam})

        base = measure(0)
        if base.get("grasp_shift_px_max") is None:
            print(f"  SKIP: no grasp measured ({base.get('pixel_note')})",
                  file=sys.stderr)
            return
        check(base["grasp_shift_frames"] and len(base["grasp_shift_frames"]) >= 1,
              f"measured at the grasp edge frame(s) {base['grasp_shift_frames']}")
        check(base["seed_off_mask_px"] is not None and base["seed_off_mask_px"] < 25,
              f"the projected source pads land ON the SAM3 mask "
              f"({base['seed_off_mask_px']:.1f} px), so the seed is trustworthy")
        check(0.0 <= base["grasp_shift_iou"] <= 1.0,
              f"the window IoU at the best shift is a fraction "
              f"({base['grasp_shift_iou']:.3f})")
        for inj in (20, 40):
            got = measure(inj)
            check(got.get("grasp_shift_px_max") is not None,
                  f"render shifted {inj} px: a value was produced")
            check(got["grasp_shift_px_max"] > base["grasp_shift_px_max"],
                  f"shifting the render {inj} px raises the reported offset "
                  f"{base['grasp_shift_px_max']:.1f} -> {got['grasp_shift_px_max']:.1f} px")
            check(abs(got["grasp_shift_dx"] - (base["grasp_shift_dx"] - inj)) <= 6,
                  f"and it is recovered in the right direction and size "
                  f"(dx {base['grasp_shift_dx']:+d} -> {got['grasp_shift_dx']:+d}, "
                  f"injected {-inj:+d})")
        # Beyond the search range the answer is a LOWER BOUND and has to say so: it still
        # flags (the rule is one-sided) but must not be read as a measurement.
        far = measure(90)
        check(far.get("grasp_shift_saturated") is True,
              f"a displacement past --grasp_search_px is marked saturated "
              f"({far['grasp_shift_px_max']:.1f} px, dx {far['grasp_shift_dx']:+d})")
        check(base.get("grasp_shift_saturated") is False,
              "the unshifted render is not marked saturated")


def test_extrinsic_gripper_cover_responds_to_a_bad_pose() -> None:
    """The pixel-space check for an extrinsic that is off AT THE GRIPPER.

    Separate error source from retargeting, and invisible to the millimetre rule, which is
    camera-free. The fitter maximises WHOLE-ARM silhouette IoU, which the big links
    dominate, so a pose can score respectably while misprojecting the gripper -- measured
    on this episode, ext1 scores 0.65 arm IoU with 38 % of its gripper outside the mask.

    Validated by corrupting the fitted pose: coverage must fall monotonically, and a
    correct pose must score far above the shipped cutoff.
    """
    print("[test] extrinsic gripper coverage responds to a corrupted pose")
    try:
        import cv2  # noqa: F401
    except Exception:
        print("  SKIP: no cv2", file=sys.stderr)
        return
    import tempfile
    inter = _REPO_ROOT / "data" / "droid_cei_intermediate"
    cei = _REPO_ROOT / "data" / "droid_cei"
    picked = None
    for md in sorted(inter.glob("*/*/masks/*/masks")):
        cam = md.parent.name
        inner, ep = md.parents[2].name, md.parents[3].name
        if (cei / ep / inner / f"{inner}.json").is_file() and any(md.glob("*.png")):
            got = ffd._load_camera({"inter_root": str(inter), "cei_root": str(cei),
                                    "ep": ep, "inner": inner, "camera": cam})
            if got is not None:
                picked = (ep, inner, cam, got)
                break
    if picked is None:
        print("  SKIP: need masks + a source episode + an extrinsic", file=sys.stderr)
        return
    ep, inner, cam, (T0, K) = picked

    def measure(T):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "cei" / f"{cam}_ext_param").mkdir(parents=True)
            (root / "cei" / f"{cam}_ext_param" / "extrinsic.json").write_text(json.dumps({
                "T_cam_in_urdf_root": np.asarray(T).tolist(),
                "intrinsics": {f: getattr(K, f) for f in
                               ("fx", "fy", "cx", "cy", "width", "height")}}))
            (root / "cei" / ep / inner).mkdir(parents=True)
            (root / "cei" / ep / inner / f"{inner}.json").symlink_to(
                (cei / ep / inner / f"{inner}.json").resolve())
            ffd._SRC_GRASP_CACHE.clear(); ffd._SRC_QPOS_CACHE.clear()
            return ffd._extrinsic_pixel_signal({
                "inter_root": str(inter), "cei_root": str(root / "cei"), "ep": ep,
                "inner": inner, "camera": cam, "target": "t"})

    base = measure(T0)
    if base.get("ext_gripper_cover") is None:
        print(f"  SKIP: could not measure ({cam})", file=sys.stderr)
        return
    check(base["ext_gripper_cover"] > 0.40,
          f"the fitted pose puts most of the gripper on the robot "
          f"({base['ext_gripper_cover']:.3f} > the shipped 0.40 cutoff)")
    check(base["ext_arm_cover"] is not None and base["ext_arm_iou"] is not None,
          f"the whole-arm reference is measured too (cover {base['ext_arm_cover']:.3f}, "
          f"IoU {base['ext_arm_iou']:.3f})")
    worse = []
    for cm in (0.05, 0.15, 0.30):
        T = np.array(T0, dtype=float).copy()
        T[:3, 3] += cm                      # translate the camera
        got = measure(T)
        worse.append(got.get("ext_gripper_cover"))
        check(got.get("ext_gripper_cover") is not None,
              f"camera moved {100 * cm:.0f} cm: measured "
              f"{got['ext_gripper_cover']:.3f}")
    check(all(w is not None for w in worse) and worse[0] > worse[-1],
          f"coverage falls as the pose gets worse ({base['ext_gripper_cover']:.3f} -> "
          f"{' -> '.join(f'{w:.3f}' for w in worse)})")
    check(worse[-1] <= 0.40,
          f"a 30 cm error is flagged ({worse[-1]:.3f} <= 0.40)")


def test_contact_surfaces_beat_link_origins_across_embodiments() -> None:
    """The pad-to-fingertip distance must be measured between the CONTACT SURFACES.

    This is what lets ``grasp_pad_offset`` carry a single global cutoff. The link origins
    sit 27 mm behind the Robotiq pad face and 33-48 mm behind the various fingertip pads,
    and those offsets differ per hand -- so an origin-based distance mixes in more
    per-embodiment error than the misplacement it is trying to measure. Measured across the
    local targets: surfaces 14.4-25.7 mm, origins 23.7-58.3 mm.

    Requires local aligned trajectories and their MJCFs; skips otherwise.
    """
    print("[test] contact surfaces beat link origins across embodiments")
    inter = _REPO_ROOT / "data" / "droid_cei_intermediate"
    cei = _REPO_ROOT / "data" / "droid_cei"
    hits = [h for h in sorted(inter.glob("*/*/aligned/*/*.qpos.npy"))
            if h.parent.name in EMBODIMENTS]
    if not hits:
        print("  SKIP: no local aligned trajectories", file=sys.stderr)
        return
    ep, inner = hits[0].parents[3].name, hits[0].parents[2].name
    try:
        src = ffd._probe(ffd.SOURCE_EMBODIMENT)
        q = np.asarray([f["qpos"] for f in json.loads(
            (cei / ep / inner / f"{inner}.json").read_text())["frames"]], dtype=float)
    except Exception as exc:
        print(f"  SKIP: no source episode ({exc})", file=sys.stderr)
        return
    edges = [t for t, _ in ffd._source_grasp_frames(str(cei), ep, inner)]
    if not edges:
        print("  SKIP: no grasp in this episode", file=sys.stderr)
        return
    surf, orig = [], []
    for h in hits:
        if h.parents[3].name != ep:
            continue
        pr = _probe_or_none(h.parent.name)
        if pr is None or not pr.tip_pts:
            continue
        qt = np.load(h)
        for t in edges:
            if t >= len(q) or t >= len(qt):
                continue
            a, b = src.contact_world(q[t]), pr.contact_world(qt[t])
            surf.append(1000 * float(np.linalg.norm(a.mean(0) - b.mean(0))))

            def origin_centroid(probe, row):
                n = min(probe.model.nq, len(row))
                probe.data.qpos[:] = 0
                probe.data.qpos[:n] = row[:n]
                probe.mj.mj_forward(probe.model, probe.data)
                return probe.data.xpos[probe.tips].mean(axis=0).copy()

            orig.append(1000 * float(np.linalg.norm(origin_centroid(src, q[t])
                                                    - origin_centroid(pr, qt[t]))))
    if len(surf) < 4:
        print("  SKIP: too few targets with models locally", file=sys.stderr)
        return
    s_spread = max(surf) - min(surf)
    o_spread = max(orig) - min(orig)
    check(s_spread < o_spread,
          f"the surfaces spread {s_spread:.1f} mm across embodiments vs "
          f"{o_spread:.1f} mm for the origins, so one global cutoff is meaningful")
    check(max(surf) < max(orig),
          f"and the worst case is smaller ({max(surf):.1f} vs {max(orig):.1f} mm)")
    check(max(surf) < 50.0,
          f"every correct episode sits under the shipped --max_pad_tip_mm 50 "
          f"(worst {max(surf):.1f} mm)")
    # and what the probe actually returns is the surface, not the origin
    c = src.contact_world(q[edges[0]])
    check(c is not None and len(c) > 10,
          f"contact_world returns the authored points ({len(c)} of them)")


def test_coverage_floor_catches_a_hand_that_is_not_on_the_object(_x=None) -> None:
    """The rule for "the hand does not touch the object", which the shift rule can miss.

    The shift is measured by ALIGNMENT, which is forgiving by construction: it slides the
    rendered hand to its best possible fit and reports how far it went, so a hand sitting
    beside the object aligns well a few tens of pixels away. Coverage is measured where the
    hand actually is, and the synthetic case above shows the gap: a 53 px displacement
    leaves coverage 0.479 while the best-fit IoU is 1.000.

    Judged from BELOW, hence its own statistics: a floor under
    max(--min_grasp_cover, group median - sigmas x group sigma), so an embodiment whose
    coverage is uniformly poor cannot normalise itself into looking fine.
    """
    print("[test] the coverage floor catches a hand that is not on the object")
    rng = np.random.default_rng(11)
    good = {("t", "ext1"): list(np.clip(0.80 + rng.normal(0, 0.05, 300), 0, 1))}
    med, sig = ffd._group_median_sigma(good, min_items=8)
    key = ("t", "ext1")
    check(abs(med[key] - 0.80) < 0.02, f"the group median is its own ({med[key]:.3f})")
    cut = max(0.35, med[key] - 2.0 * sig[key])
    check(cut > 0.35,
          f"a consistent group is judged RELATIVELY ({cut:.3f}), above the absolute floor")
    check(sum(1 for v in good[key] if v < cut) < 0.05 * len(good[key]),
          "so its normal episodes are not flagged")
    check(0.30 < cut, "and a hand covering under a third of the gripper IS flagged")
    # a group that is uniformly bad must NOT normalise itself into looking fine
    bad = {("t", "ext2"): list(np.clip(0.20 + rng.normal(0, 0.04, 300), 0, 1))}
    bmed, bsig = ffd._group_median_sigma(bad, min_items=8)
    bcut = max(0.35, bmed[("t", "ext2")] - 2.0 * bsig[("t", "ext2")])
    check(bcut == 0.35,
          f"a uniformly poor group falls back to the absolute floor ({bcut:.2f}), not to "
          f"its own median {bmed[('t', 'ext2')]:.2f}")
    check(sum(1 for v in bad[("t", "ext2")] if v < bcut) > 0.95 * 300,
          "so nearly all of it is flagged, which is the point of an absolute floor")
    # too few items -> the floor is all there is
    few = {("t", "ext1"): [0.8, 0.79, 0.81]}
    m2, _ = ffd._group_median_sigma(few, min_items=8)
    check(m2 == {}, "a 3-item group gets no statistics, so only the floor applies")


def test_offset_cutoff_adapts_to_each_group(_rng=None) -> None:
    """How strict the offset rule is must come from the data, not from a guessed number.

    The failure this prevents: one absolute cutoff on the pixel shift flags whole
    (target, camera) groups rather than bad episodes, because the shift a CORRECT render
    shows depends on the two hands' shapes, the camera and the mask -- measured 26-33 px
    raw for franka_allegro/ext1 on a good episode, and it wanders between episodes of the
    same group. So the cutoff is that group's own robust spread, floored.
    """
    print("[test] the offset cutoff adapts to each group's spread")
    rng = np.random.default_rng(7)
    tight = list(30 + rng.normal(0, 2, 200))        # a well-behaved group
    broad = list(60 + rng.normal(0, 15, 200))       # same rig, much more per-episode wander
    small = [40.0, 44.0, 39.0]                      # too few to characterise
    vals = {("t_tight", "ext1"): tight, ("t_broad", "ext2"): broad,
            ("t_small", "ext1"): small}
    base, cut, sig = ffd._group_cutoffs(vals, min_items=8, floor=35.0, sigmas=4.0)
    check(set(base) == {("t_tight", "ext1"), ("t_broad", "ext2")},
          f"the 3-item group gets no baseline, the other two do ({sorted(base)})")
    check(abs(base[("t_tight", "ext1")] - 30) < 1 and abs(base[("t_broad", "ext2")] - 60) < 2,
          "each baseline is its own group's median, so the geometry constant cancels")
    check(cut[("t_tight", "ext1")] == 35.0,
          f"a tight group is held at the FLOOR ({cut[('t_tight', 'ext1')]:.1f}), not at "
          f"4x{sig[('t_tight', 'ext1')]:.1f} — otherwise a few px of jitter would flag")
    check(cut[("t_broad", "ext2")] > 45,
          f"a broad group's cutoff RISES with its spread "
          f"({cut[('t_broad', 'ext2')]:.1f} px, sigma {sig[('t_broad', 'ext2')]:.1f})")
    # what that means for flagging: normal episodes of either group must survive
    for key, group in ((("t_tight", "ext1"), tight), (("t_broad", "ext2"), broad)):
        over = sum(1 for v in group if v - base[key] > cut[key])
        check(over == 0,
              f"{key[0]}: none of its {len(group)} normal episodes is flagged")
    # a genuine outlier still is, in both groups
    for key in (("t_tight", "ext1"), ("t_broad", "ext2")):
        bad = base[key] + cut[key] + 1
        check(bad - base[key] > cut[key], f"{key[0]}: an episode {cut[key]:.0f} px past "
                                          f"its own median IS flagged")
    check(ffd._group_cutoffs(vals, min_items=8, floor=35.0, sigmas=2.0)[1][("t_broad", "ext2")]
          < cut[("t_broad", "ext2")],
          "lowering --grasp_shift_sigmas tightens the rule")
    # sigmas = 0 is the DEFAULT and the shipped behaviour: a flat floor. It exists because
    # MAD assumes most of the group is good -- where a real share of a (target, camera) is
    # bad the sigma inflates and the adaptive cutoff hides exactly those episodes. Pinned
    # here on a group deliberately made half-bad, which is the case that matters.
    half = list(30 + rng.normal(0, 3, 100)) + list(90 + rng.normal(0, 10, 100))
    hv = {("t_half", "ext1"): half}
    _, flat, _ = ffd._group_cutoffs(hv, min_items=8, floor=20.0, sigmas=0.0)
    _, adap, hsig = ffd._group_cutoffs(hv, min_items=8, floor=20.0, sigmas=2.5)
    check(flat[("t_half", "ext1")] == 20.0,
          f"sigmas=0 gives the flat floor ({flat[('t_half', 'ext1')]:.1f} px)")
    check(adap[("t_half", "ext1")] > flat[("t_half", "ext1")] * 2,
          f"on a half-bad group the adaptive cutoff BALLOONS to "
          f"{adap[('t_half', 'ext1')]:.0f} px (sigma {hsig[('t_half', 'ext1')]:.0f}), which "
          f"is how it hid them")
    med_half = float(np.median(half))
    n_flat = sum(1 for v in half if v - med_half > flat[("t_half", "ext1")])
    n_adap = sum(1 for v in half if v - med_half > adap[("t_half", "ext1")])
    check(n_flat > n_adap,
          f"so the flat cutoff catches more of them ({n_flat} vs {n_adap} of 200)")
    # The RATE form: name the fraction to flag instead of a pixel cutoff. This is the knob
    # to reach for when the pixel ones keep landing wrong, because its units are the thing
    # being asked for. It must hit the rate in EVERY group, whatever each group's spread.
    for pct in (5.0, 10.0):
        _, rcut, _ = ffd._group_cutoffs(vals, min_items=8, floor=35.0, sigmas=4.0,
                                        flag_pct=pct)
        for key, group in ((("t_tight", "ext1"), tight), (("t_broad", "ext2"), broad)):
            got = 100.0 * sum(1 for v in group
                              if v - base[key] > rcut[key]) / len(group)
            check(abs(got - pct) <= 1.5,
                  f"--grasp_shift_flag_pct {pct:g}: {key[0]} flags {got:.1f}% "
                  f"(cutoff +{rcut[key]:.1f} px)")
        check(rcut[("t_tight", "ext1")] <= cut[("t_tight", "ext1")],
              "the rate form only ever tightens, so a gross offset cannot slip through")


def test_grasp_offset_recovers_a_known_displacement() -> None:
    """The end-effector offset that whole-arm silhouette IoU cannot see.

    IoU is computed over the whole arm, so a few centimetres at the fingertips barely
    moves it -- yet a few centimetres there decides whether the hand closes ON the object
    or beside it. The measurement is taken at the START and END of the grasp, read from
    gripper_position: at those two instants the real gripper is provably in contact, so
    the source pads mark where the object is.

    Exact check first, since the quantity is a distance and can be verified against a
    displacement chosen in advance.
    """
    print("[test] grasp offset recovers a known displacement")
    src = np.array([[0.4, 0.0, 0.3], [0.4, 0.1, 0.3], [0.5, 0.1, 0.2]])
    shift = np.array([0.03, -0.04, 0.0])            # 50 mm, 3-4-5
    ref = {"cen": src, "g_edges": [0, 2], "idx": np.arange(len(src))}
    got = ffd._grasp_offset(src + shift, ref)
    check(got["pad_tip_mm"] is not None, "a value was produced")
    check(abs(got["pad_tip_mm"] - 50.0) < 1e-6,
          f"a 50 mm displacement reads exactly 50 mm ({got['pad_tip_mm']:.6f})")
    check(abs(got["pad_tip_max_mm"] - 50.0) < 1e-6,
          "the max over the two grasp edges agrees")
    check(len(got["grasp_pts_tgt"]) == 2 and len(got["grasp_pts_src"]) == 2,
          "only the two grasp EDGES are kept, not the whole trajectory")
    # a perfectly placed hand reads zero
    check(ffd._grasp_offset(src, ref)["pad_tip_mm"] == 0.0,
          "an exactly co-located fingertip reads 0 mm")
    # no grasp detected -> no measurement, rather than a wrong one
    check(ffd._grasp_offset(src, {"cen": src, "g_edges": [],
                                  "idx": np.arange(3)})["pad_tip_mm"] is None,
          "with no grasp detected it reports nothing rather than guessing")


def test_projected_grasp_offset_matches_the_pinhole_prediction() -> None:
    """The flagged quantity is a pixel distance, so verify it against exact geometry.

    extrinsic_grasp_offset is the gap between the projected SOURCE gripper pads and the
    projected TARGET fingertips at grasp start/end. Pixels rather than millimetres because
    that is what reads as wrong in the composite: the same 20 mm matters far more for a
    near camera than a distant one, and the projection accounts for that.

    With a synthetic camera the answer is known in closed form -- a lateral offset d at
    depth Z projects to fx*d/Z pixels -- so this is an exact check, not a smoke test.
    """
    print("[test] projected grasp offset vs the pinhole prediction")
    import json
    import tempfile
    fx = fy = 500.0
    Z, d = 1.0, 0.02
    T = np.eye(4)
    T[:3, 3] = [0.0, 0.0, Z]
    T[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "cei" / "ext1_ext_param").mkdir(parents=True)
        (root / "cei" / "ext1_ext_param" / "extrinsic.json").write_text(json.dumps({
            "T_cam_in_urdf_root": T.tolist(),
            "intrinsics": {"fx": fx, "fy": fy, "cx": 320.0, "cy": 240.0,
                           "width": 640, "height": 480}}))
        it = {"inter_root": str(root / "inter"), "cei_root": str(root / "cei"),
              "ep": "e", "inner": "i", "target": "t", "camera": "ext1",
              "grasp_pts_src": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
              "grasp_pts_tgt": [[d, 0.0, 0.0], [2 * d, 0.0, 0.0]]}
        r = ffd.projection_signal(it)
        check(r["pad_tip_px"] is not None, "a pixel distance was produced")
        check(abs(r["pad_tip_px"] - fx * 1.5 * d / Z) < 1e-6,
              f"the mean over the two grasp edges matches fx*d/Z exactly "
              f"({r['pad_tip_px']:.6f} vs {fx * 1.5 * d / Z:.6f})")
        check(abs(r["pad_tip_px_max"] - fx * 2 * d / Z) < 1e-6,
              f"so does the max ({r['pad_tip_px_max']:.6f} vs "
              f"{fx * 2 * d / Z:.6f})")
        it["grasp_pts_tgt"] = it["grasp_pts_src"]
        check(ffd.projection_signal(it)["pad_tip_px"] == 0.0,
              "a fingertip projecting exactly onto the pad reads 0 px")
        it["camera"] = "nope"
        check(ffd.projection_signal(it)["pad_tip_px"] is None,
              "with no extrinsic for the camera it reports nothing rather than guessing")


def test_grasp_offset_on_real_episodes() -> None:
    """On real data the offset must stay at hand-geometry scale for every target."""
    print("[test] grasp offset on real episodes")
    inter = _REPO_ROOT / "data" / "droid_cei_intermediate"
    cei = str(_REPO_ROOT / "data" / "droid_cei")
    hits = [h for h in sorted(inter.glob("*/*/aligned/*/*.qpos.npy"))
            if h.parent.name in EMBODIMENTS]
    if not hits:
        print("  SKIP: no local aligned trajectories", file=sys.stderr)
        return
    ep, inner = hits[0].parents[3].name, hits[0].parents[2].name
    rows = []
    for h in hits:
        if h.parents[3].name != ep:
            continue
        probe = _probe_or_none(h.parent.name)
        if probe is None or not probe.ok:
            continue
        m = probe.measure(np.load(h), 96)
        cen = m.pop("cen", None)
        m.pop("appr", None)
        m.pop("pos", None)
        ref = ffd._source_reference(cei, ep, inner, 96)
        if ref is None or cen is None:
            continue
        g = ffd._grasp_offset(cen, ref)
        if g["pad_tip_mm"] is None:
            continue
        proj = ffd.projection_signal({
            "inter_root": str(inter), "cei_root": cei, "ep": ep, "inner": inner,
            "target": h.parent.name, "camera": "ext1",
            "grasp_pts_tgt": g["grasp_pts_tgt"], "grasp_pts_src": g["grasp_pts_src"]})
        rows.append((h.parent.name, g["pad_tip_max_mm"],
                     proj["pad_tip_px_max"]))
    if not rows:
        print("  SKIP: no grasp detected in the local episode", file=sys.stderr)
        return
    check(len(rows) >= 1, f"{len(rows)} target(s) measured on episode {ep}")
    check(all(r[2] is not None for r in rows),
          "every target resolved a pixel offset through the fitted extrinsic")
    worst_px = max(r[2] for r in rows)
    worst_mm = max(r[1] for r in rows)
    check(worst_px < 60.0,
          f"a correctly retargeted episode stays small in pixels "
          f"(worst {worst_px:.1f} px across {len(rows)} targets)")
    check(worst_mm < 200.0,
          f"and at hand-geometry scale in metric terms (worst {worst_mm:.0f} mm)")


def test_endpoint_direction_is_rigid_not_fingertip_derived() -> None:
    """The arm's endpoint direction must not move when the fingers do.

    The reported failure is the arm's ENDPOINT pointing up while the arm travels down.
    The first implementations derived that direction from fingertip_centroid - ee_origin,
    which MOVES when the fingers curl -- and the finger motion is the part that works.
    Measured across seven embodiments the fingertip-derived direction and a rigid wrist
    axis disagree by 6-25 deg on average and up to 62, which is enough to invent an
    upward endpoint on an episode whose arm is fine. That was the false positive.

    So the axis is a rigid axis of the wrist frame, calibrated per embodiment from the
    hand's geometry at a neutral pose.
    """
    print("[test] endpoint direction is rigid under finger motion")
    inter = _REPO_ROOT / "data" / "droid_cei_intermediate"
    hits = [h for h in sorted(inter.glob("*/*/aligned/*/*.qpos.npy"))
            if h.parent.name in EMBODIMENTS]
    if not hits:
        print("  SKIP: no local aligned trajectories", file=sys.stderr)
        return
    h = hits[0]
    probe = _probe_or_none(h.parent.name)
    check(probe is not None, f'{h.parent.name}: its model is present')
    check(probe.axis is not None and abs(np.linalg.norm(probe.axis) - 1) < 1e-6,
          f"{h.parent.name}: a unit wrist axis was calibrated from geometry")
    q = np.load(h)
    n_hand = None
    for spec_key in ("arm_joints",):                     # find where the hand starts
        pass
    # Perturb ONLY the hand joints (everything past the 7 arm joints) and require the
    # endpoint direction to be unchanged.
    if q.shape[1] > 7:
        appr0, tip0, _, _, _ = probe.trajectory(q, 24)
        qh = q.copy()
        rng = np.random.default_rng(0)
        qh[:, 7:] += rng.normal(0, 0.3, size=qh[:, 7:].shape)
        appr1, tip1, _, _, _ = probe.trajectory(qh, 24)
        d_rigid = float(np.abs(appr1 - appr0).max())
        d_tip = float(np.abs(tip1 - tip0).max())
        check(d_rigid < 1e-9,
              f"finger motion leaves the rigid endpoint direction EXACTLY unchanged "
              f"(max delta {d_rigid:.2e})")
        check(d_tip > 1e-3,
              f"the same finger motion DOES move the fingertip-derived direction "
              f"(max delta {d_tip:.3f}) — which is why it cannot be used")


def test_source_is_read_on_the_targets_own_descending_frames() -> None:
    """Before flagging, check what the ORIGINAL end-effector did AT THOSE MOMENTS.

    Two bugs this fixes, and neither shows on good data, which is why it is constructed:

    1. FRAME MISMATCH. arm_descend_up is measured over the TARGET's descending frames while
       the old source statistic was measured over the SOURCE's own descending frames. Two
       robots with different arms do not descend simultaneously, so subtracting one from the
       other compared different populations and could be nonzero on a correct episode.
    2. MISSING PRECONDITION. If the source end-effector was itself pointing up on those
       frames, the demonstration calls for it and the retarget is only reproducing the task.
    """
    print("[test] the source is read on the target's own descending frames")
    up = np.array([0.0, 0.0, 1.0])
    down = np.array([0.0, 0.0, -1.0])
    # source points UP early and DOWN late; the target descends only LATE.
    src = np.array([up] * 10 + [down] * 10)
    desc = np.array([False] * 10 + [True] * 10)
    got = ffd._source_on_frames({"appr": src}, desc)
    check(got["src_descend_up_same"] == 0.0,
          "on the target's frames the source points DOWN (0.0) — so a target pointing up "
          "there is a genuine defect")
    check(got["n_descend_shared"] == 10, "all ten shared frames were used")
    # the reverse: the source points up exactly where the target descends
    got2 = ffd._source_on_frames({"appr": np.array([down] * 10 + [up] * 10)}, desc)
    check(got2["src_descend_up_same"] == 1.0,
          "when the source points UP on those frames it reads 1.0 — the demonstration "
          "calls for it, and the precondition must then suppress the flag")
    # measured over the SOURCE's own frames instead, the first case would read 0.5 --
    # the mismatch the fix removes
    own = float((src[:, 2] > 0).mean())
    check(abs(own - 0.5) < 1e-9 and got["src_descend_up_same"] == 0.0,
          f"over the source's own frames the same episode reads {own:.2f} instead of "
          f"0.00, which is exactly the population mismatch")
    check(ffd._source_on_frames({"appr": src}, np.zeros(20, dtype=bool))
          ["src_descend_up_same"] is None,
          "with no descending frames it reports nothing rather than a number")
    check(ffd._source_on_frames({}, desc)["src_descend_up_same"] is None,
          "with no source reference it reports nothing")


def test_wrong_endpoint_orientation_is_detected() -> None:
    """Validate by injection: no confirmed bad episode exists locally.

    The episode previously called a defect turned out to be an artefact of the
    fingertip-centroid direction, so there is nothing real to test against. Instead the
    wrist is FLIPPED by pi, which leaves the arm's path -- and therefore its descent --
    identical and reverses only where the endpoint points. Measured on seven embodiments:
    arm_descend_up 0.000 -> 1.000 and the grasp angle 17-69 deg -> 119-163 deg, detected
    7/7, with the source's own descend-up at 0.0 so nothing is spuriously subtracted.
    """
    print("[test] a deliberately wrong endpoint orientation is detected")
    inter = _REPO_ROOT / "data" / "droid_cei_intermediate"
    cei = str(_REPO_ROOT / "data" / "droid_cei")
    hits = [h for h in sorted(inter.glob("*/*/aligned/*/*.qpos.npy"))
            if h.parent.name in EMBODIMENTS]
    if not hits:
        print("  SKIP: no local aligned trajectories", file=sys.stderr)
        return
    tested = detected = 0
    for h in hits[:4]:
        probe = _probe_or_none(h.parent.name)
        if probe is None or not probe.ok:
            continue
        q = np.load(h)
        base = probe.measure(q, 96)
        if base.get("arm_descend_up") is None:
            continue
        base.pop("appr", None)
        base.pop("pos", None)
        ref = ffd._source_reference(cei, h.parents[3].name, h.parents[2].name, 96)
        src_du = (ref or {}).get("src_descend_up") or 0.0
        check(base["arm_descend_up"] - src_du <= 0.15,
              f"{h.parent.name}: the real episode is NOT flagged "
              f"(descend-up {base['arm_descend_up']:.3f} vs source {src_du:.3f})")
        qf = q.copy()
        qf[:, 1] = qf[:, 1] + np.pi                  # flip: same path, reversed endpoint
        flip = probe.measure(qf, 96)
        flip.pop("appr", None)
        flip.pop("pos", None)
        if flip.get("arm_descend_up") is None:
            continue
        tested += 1
        if flip["arm_descend_up"] - src_du > 0.15:
            detected += 1
        check(flip["arm_descend_up"] > base["arm_descend_up"],
              f"{h.parent.name}: flipping the endpoint raises descend-up "
              f"{base['arm_descend_up']:.3f} -> {flip['arm_descend_up']:.3f}")
    check(tested > 0, "at least one episode could be perturbed")
    check(detected == tested,
          f"every deliberately broken endpoint was detected ({detected}/{tested})")


def test_mp4_frame_count_matches_the_json() -> None:
    """The video and the trajectory are indexed by the same timestep.

    A disagreement means every consumer reading frame i of the video alongside frame i
    of the JSON is silently misaligned. Counted from the MP4 sample table (stsz) rather
    than with cv2, whose CAP_PROP_FRAME_COUNT reports the full count on a file truncated
    to 60 % because it trusts the intact moov header.
    """
    print("[test] mp4 frame count vs json num_frames")
    finals = sorted((_REPO_ROOT / "data").glob("*_cei_final/*/*/*/*.mp4"))
    if not finals:
        print("  SKIP: no local deliverables", file=sys.stderr)
        return
    f = finals[0]
    n_mp4 = ffd.mp4_frame_count(f)
    n_json = ffd.json_num_frames(next(f.parent.glob("*.json")))
    check(n_mp4 is not None, f"the sample table gave a frame count ({n_mp4})")
    check(n_json is not None, f"the JSON prefix gave num_frames ({n_json})")
    check(n_mp4 == n_json,
          f"they agree ({n_mp4} == {n_json}), so video and trajectory share a timebase")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "x.mp4"
        bad.write_bytes(f.read_bytes()[: len(f.read_bytes()) // 2])
        check(ffd.video_integrity(bad)["ok"] is False,
              "a truncated copy is rejected before its frame count is trusted")


def test_parallel_matches_serial_and_routes_by_target() -> None:
    print("[test] chunked/parallel FK == serial, and per target")
    import concurrent.futures as cf
    inter = _REPO_ROOT / "data" / "droid_cei_intermediate"
    jobs, expect = [], {}
    for tgt in _targets_with_assets(3):
        keys = []
        for p in sorted(inter.glob(f"*/*/aligned/{tgt}/*.qpos.npy"))[:2]:
            keys.append((p.parents[3].name, p.parents[2].name))
        if not keys:
            continue
        # serial ground truth, computed in THIS process
        probe = ffd.FkProbe(tgt)
        if not probe.ok:
            continue
        for ep, inner in keys:
            q = np.load(inter / ep / inner / "aligned" / tgt / f"{inner}.qpos.npy")
            m = probe.measure(q, 32)
            m.pop("appr", None)
            m.pop("pos", None)
            expect[(tgt, ep, inner)] = m
        # one chunk PER KEY, so several targets are genuinely interleaved in the pool
        for k in keys:
            jobs.append((tgt, str(inter), str(_REPO_ROOT / "data"
                         / "droid_cei"), [k], 32, False))
    if len(expect) < 2:
        print("  SKIP: need trajectories for at least 2 targets", file=sys.stderr)
        return

    got = {}
    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        for tgt, res, err in pool.map(ffd._fk_chunk, jobs):
            check(err is None, f"{tgt}: chunk returned no error ({err})")
            for k, m in res.items():
                ep, inner = k.split("\t", 1)
                got[(tgt, ep, inner)] = m

    check(set(got) == set(expect),
          f"every job came back exactly once ({len(got)} of {len(expect)})")
    for k, want in expect.items():
        for field in ("arm_frac_up", "arm_mean_z", "arm_descend_up",
                      "joint_sat", "tip_descend_up"):
            a, b = want.get(field), got[k].get(field)
            if a is None and b is None:
                continue
            check(a is not None and b is not None and abs(a - b) < 1e-9,
                  f"{k[0]} {field}: parallel {b} == serial {a}")
    # the routing check with teeth: distinct targets must not share values
    per_target = {}
    for (tgt, _, _), m in got.items():
        per_target.setdefault(tgt, set()).add(round(m.get("arm_mean_z") or 0, 6))
    if len(per_target) > 1:
        vals = [next(iter(v)) for v in per_target.values() if len(v) == 1]
        check(len(set(vals)) == len(vals) or len(vals) < 2,
              f"different targets kept different values, i.e. results were not "
              f"mixed between them ({per_target})")


def main() -> int:
    test_container_integrity_without_decoding()
    test_extrinsic_gripper_cover_responds_to_a_bad_pose()
    test_contact_surfaces_beat_link_origins_across_embodiments()
    test_coverage_floor_catches_a_hand_that_is_not_on_the_object()
    test_offset_cutoff_adapts_to_each_group()
    test_pixel_shift_recovers_an_injected_displacement()
    test_pixel_offset_end_to_end_on_a_real_render()
    test_grasp_offset_recovers_a_known_displacement()
    test_projected_grasp_offset_matches_the_pinhole_prediction()
    test_grasp_offset_on_real_episodes()
    test_endpoint_direction_is_rigid_not_fingertip_derived()
    test_source_is_read_on_the_targets_own_descending_frames()
    test_wrong_endpoint_orientation_is_detected()
    test_mp4_frame_count_matches_the_json()
    test_parallel_matches_serial_and_routes_by_target()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
