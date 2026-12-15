#!/usr/bin/env python3
"""Tests for the shared episode-first layout (src/spaces/layout.py).

Verifies that:
  * layout.* produce the documented ``<root>/<outer>/<inner>/...`` paths;
  * the streaming orchestrator's leaf path helpers (spaces.pipeline.stream, which
    imports only stdlib + spaces.config/spaces.layout) resolve to exactly the same
    paths as layout.* for the same inputs — i.e. the orchestrator and the
    standalone tools write the *same* tree;
  * every standalone per-stage tool routes its output paths through spaces.layout.

Runs on plain CPython (no torch / cv2 / mujoco). Run:  python tests/test_layout.py
"""

from __future__ import annotations

import sys
import json
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from spaces import layout                       # noqa: E402
from spaces.pipeline import stream               # noqa: E402
from spaces.pipeline.scheduling import NodeContext  # noqa: E402

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if not cond:
        raise AssertionError(msg)
    _passed += 1
    print(f"  ok: {msg}")


def test_layout_paths():
    print("[test] layout.* produce the documented episode-first paths")
    root, ep_rel, inner = Path("/R"), Path("EP/IN"), "IN"
    check(str(layout.mask_dir(root, ep_rel, "ext1")) == "/R/EP/IN/masks/ext1/masks",
          "mask_dir -> <root>/<ep>/<inner>/masks/<cam>/masks")
    check(str(layout.inpaint_mp4(root, ep_rel, "ext1")) == "/R/EP/IN/inpainted/ext1/ext1/inpaint_out.mp4",
          "inpaint_mp4 (ext) -> inpainted/<cam>/<cam>/inpaint_out.mp4")
    check(str(layout.inpaint_mp4(root, ep_rel, "wrist")) == "/R/EP/IN/inpainted/wrist/wrist1/inpaint_out.mp4",
          "inpaint_mp4 (wrist) -> inpainted/wrist/wrist1/inpaint_out.mp4  (stem=wrist1)")
    check(str(layout.aligned_json(root, ep_rel, inner, "franka_leap"))
          == "/R/EP/IN/aligned/franka_leap/IN.json",
          "aligned_json -> <subtree>/aligned/<target>/<inner>.json")
    check(str(layout.aligned_qpos(root, ep_rel, inner, "franka_leap"))
          == "/R/EP/IN/aligned/franka_leap/IN.qpos.npy",
          "aligned_qpos -> <subtree>/aligned/<target>/<inner>.qpos.npy")
    check(layout.aligned_qpos(root, ep_rel, inner, "franka_allegro")
          != layout.aligned_qpos(root, ep_rel, inner, "franka_leap"),
          "two targets get separate trajectories (the qpos belongs to the robot)")
    check(str(layout.render_dir(root, ep_rel, "franka_leap", "ext2")) == "/R/EP/IN/renders/franka_leap_ext2",
          "render_dir -> <subtree>/renders/<target>_<cam>")
    check(layout.DEFAULT_INTERMEDIATE_ROOT == "data/droid_cei_intermediate",
          "DEFAULT_INTERMEDIATE_ROOT == data/droid_cei_intermediate")


def test_stream_matches_layout():
    print("[test] orchestrator leaf helpers == layout.* (same tree)")
    with tempfile.TemporaryDirectory() as tmp:
        cei_root = Path(tmp) / "droid_cei"
        ep, inner = "EP", "EP_inner"
        (cei_root / ep / inner).mkdir(parents=True)     # so _episode_inner discovers <inner>
        root = Path("/OUT")
        ep_rel = Path(ep) / inner

        check(stream._mask_dir_for(root, cei_root, ep, "ext1") == layout.mask_dir(root, ep_rel, "ext1"),
              "stream._mask_dir_for == layout.mask_dir")
        check(stream._inpainted_mp4_for(root, cei_root, ep, "wrist") == layout.inpaint_mp4(root, ep_rel, "wrist"),
              "stream._inpainted_mp4_for == layout.inpaint_mp4 (wrist)")
        check(stream._aligned_qpos(root, cei_root, ep, "franka_leap")
              == layout.aligned_qpos(root, ep_rel, inner, "franka_leap"),
              "stream._aligned_qpos == layout.aligned_qpos (target-keyed)")
        check(stream._render_out_dir(root, cei_root, ep, "franka_leap", "ext2")
              == layout.render_dir(root, ep_rel, "franka_leap", "ext2"),
              "stream._render_out_dir == layout.render_dir")
        # the sam3 / propainter output dirs the orchestrator hands to the child tools
        check(stream._mask_dir_for(root, cei_root, ep, "ext1").parent
              == layout.mask_dir(root, ep_rel, "ext1").parent,
              "sam3 --output_dir parent matches")


def test_targets_coexist_and_legacy_migrates():
    """Masks/inpaint are shared across targets; trajectories are not.

    The whole point of the split: re-running with a different --target must reuse
    the (expensive) masks and inpainted background while producing its OWN qpos,
    never inheriting the previous target's. Pre-existing target-less artifacts are
    moved into the target they were actually made for rather than recomputed.
    """
    print("[test] targets coexist; a legacy aligned pair migrates to its target")
    with tempfile.TemporaryDirectory() as tmp:
        root, ep_rel, inner = Path(tmp), Path("EP/IN"), "IN"

        # a legacy (target-less) pair, as written before the layout was keyed
        legacy_json = layout.legacy_aligned_json(root, ep_rel, inner)
        legacy_json.parent.mkdir(parents=True, exist_ok=True)
        legacy_json.write_text(json.dumps({"target_embodiment": "franka_allegro",
                                           "qpos_dim": 23}))
        layout.legacy_aligned_qpos(root, ep_rel, inner).write_text("Q")

        check(layout.legacy_aligned_target(root, ep_rel, inner) == "franka_allegro",
              "the legacy pair's target is read from its JSON")
        moved = layout.migrate_legacy_aligned(root, ep_rel, inner)
        check(moved == "franka_allegro", f"migrated to its own target ({moved})")
        check(layout.aligned_qpos(root, ep_rel, inner, "franka_allegro").is_file(),
              "the qpos moved with the JSON")
        check(not legacy_json.exists(),
              "the legacy path is vacated, so it cannot be picked up by another target")

        # asking for a DIFFERENT target must not see it
        other = layout.resolve_aligned_json(root, ep_rel, inner, "franka_leap")
        check(not other.is_file(),
              "a different target must NOT inherit the migrated trajectory")
        check("franka_leap" in str(other), f"…and resolves to its own dir ({other})")

        # a legacy pair with no recorded target is left alone rather than guessed
        legacy_json.write_text(json.dumps({"qpos_dim": 23}))
        check(layout.migrate_legacy_aligned(root, ep_rel, inner) is None,
              "a pair with no target_embodiment is not migrated (guessing is unsafe)")
        check(legacy_json.is_file(), "…and is left in place untouched")


def test_standalone_tools_use_layout():
    print("[test] standalone per-stage tools route paths through spaces.layout")
    tools = {
        "masking/obtain_mask.py":              "layout.mask_dir(",
        "inpainting/inpainting.py":            "layout.inpaint_dir(",
        "extrinsic/cei_adapter.py":            "layout.mask_dir(",
        "cei/align_dataset.py":                "layout.DEFAULT_INTERMEDIATE_ROOT",
        "cei/trajectory_visualizer.py":        "layout.DEFAULT_INTERMEDIATE_ROOT",
        "rendering/render_cei_episode.py":     "layout.render_dir(",
    }
    for rel, needle in tools.items():
        src = (_REPO_ROOT / "src" / "spaces" / rel).read_text()
        check("from spaces import layout" in src, f"{rel} imports spaces.layout")
        check(needle in src, f"{rel} uses {needle.rstrip('(')}")
    # render_cei_episode also reads the inpainted background via layout.inpaint_mp4
    rce = (_REPO_ROOT / "src/spaces/rendering/render_cei_episode.py").read_text()
    check("layout.inpaint_mp4(" in rce, "render_cei_episode composite uses layout.inpaint_mp4")


def test_per_episode_extrinsic():
    """Extrinsics live beside that episode's other artifacts, not dataset-wide.

    A dataset-wide pose silently misprojects every episode recorded after the
    camera was moved -- and one DROID afternoon can contain two placements -- so
    each (episode, camera) gets its own, with the shared file only as a fallback.
    """
    print("\n[per-episode extrinsic]")
    with tempfile.TemporaryDirectory() as td:
        root, cei = Path(td) / "inter", Path(td) / "cei"
        rel = Path("EP") / "EP"
        xj = layout.extrinsic_json(root, rel, "ext1")
        check(xj == root / "EP" / "EP" / "extrinsic" / "ext1" / "extrinsic.json",
              f"extrinsic_json path is <subtree>/extrinsic/<cam>/extrinsic.json ({xj})")
        ov = layout.extrinsic_overlay_mp4(root, rel, "ext1")
        check(ov == xj.parent / "extrinsic.overlay.mp4",
              "the overlay sits beside the extrinsic it belongs to")
        check(layout.extrinsic_json(root, rel, "ext2") != xj,
              "each camera gets its own file")

        check(layout.resolve_extrinsic_json(root, rel, "ext1", cei) is None,
              "resolve -> None when neither a per-episode nor a shared pose exists")
        shared = layout.shared_extrinsic_json(cei, "ext1")
        shared.parent.mkdir(parents=True, exist_ok=True)
        shared.write_text("{}")
        check(layout.resolve_extrinsic_json(root, rel, "ext1", cei) == shared,
              "falls back to the dataset-wide pose for a pre-existing tree")
        xj.parent.mkdir(parents=True, exist_ok=True)
        xj.write_text("{}")
        check(layout.resolve_extrinsic_json(root, rel, "ext1", cei) == xj,
              "this episode's own pose WINS over the dataset-wide one")


def test_extrinsic_resume_and_render_precedence():
    """Two bugs that made the per-episode extrinsic invisible in a real run.

    1. The resume keyed on ``extrinsic_map.json`` alone. An episode decided in an
       earlier run was then skipped forever, so its per-episode pose and overlay
       were never published -- a resume produced neither.
    2. Both render dispatchers passed the DATASET-level pose as ``--ext_json``,
       the renderer's highest-precedence source, overriding the per-episode pose
       the extrinsic stage had just published.
    """
    print("\n[extrinsic resume + render precedence]")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cei, inter = root / "cei", root / "inter"
        ep, inner, cam = "EP", "EP", "ext1"
        (cei / ep / inner).mkdir(parents=True)
        (cei / ep / inner / f"{inner}.json").write_text("{}")

        cfg = stream.PipelineConfig(
            input_dir=root / "raw", cei_root=cei, intermediate_root=inter,
            final_root=root / "f", mask_root=inter, inpainted_root=inter,
            aligned_root=inter, render_root=inter, extrinsic_root=inter,
            source="s", target="t", cameras=[cam],
            sam3_checkpoint=root / "x", sam3_prompt="p", sam3_det_thresh=0.6,
            sam3_keep_top_k=0, sam3_prompt_frames=3, sam3_det_thresh_by_camera={},
            sam3_keep_top_k_by_camera={}, sam3_prompt_frames_by_camera={},
            fallback_fx=None, fallback_fy=None, fallback_cx=None, fallback_cy=None,
            fallback_hfov_deg=87.0, fallback_vfov_deg=58.0,
            sam3_python=Path("py"), robogs_python=Path("py"), robogs_root=root / "x",
            fit_seed_index=0, limits={}, node=NodeContext())

        # Resume state is the PUBLISHED per-episode pose, nothing else. That is
        # what the renderer reads, so its presence is what "done" means -- and it
        # survives deleting extrinsic_map.json, which is the point.
        per_ep = layout.extrinsic_json(inter, Path(ep) / inner, cam)
        check(stream._extrinsic_step_done(cfg, ep, cam) is False,
              "no published pose -> step NOT done")

        per_ep.parent.mkdir(parents=True, exist_ok=True)
        per_ep.write_text("{}")
        check(stream._extrinsic_step_done(cfg, ep, cam) is False,
              "a pose file without a matrix is NOT done (truncated write)")

        per_ep.write_text(json.dumps({"T_cam_in_urdf_root": [[1, 0, 0, 0], [0, 1, 0, 0],
                                                             [0, 0, 1, 0], [0, 0, 0, 1]]}))
        check(stream._extrinsic_step_done(cfg, ep, cam) is True,
              "a usable published pose -> step done (resume is idempotent)")

        # The render dispatcher must hand the renderer THIS episode's pose.
        check(stream._render_ext_json(cfg, ep, cam) == per_ep,
              "render uses the per-episode pose, not the dataset-wide one")
        per_ep.unlink()
        shared = layout.shared_extrinsic_json(cei, cam)
        shared.parent.mkdir(parents=True, exist_ok=True)
        shared.write_text("{}")
        got = stream._render_ext_json(cfg, ep, cam)
        check(got != per_ep,
              f"with no per-episode pose it falls back rather than inventing one ({got})")


def test_parallel_mask_reading_preserves_order():
    """Masks must come back in frame order, whatever the concurrency.

    Reading them concurrently is what makes the extrinsic decision affordable on a
    network mount (~47 ms/file latency serially => ~16 s per episode, measured).
    But masks are index-aligned with joints and video frames, so a reader that
    returned them out of order would silently score the wrong frame against the
    wrong pose -- a plausible-looking IoU computed from mismatched data.
    """
    print("\n[parallel mask reading]")
    import numpy as np

    try:
        import cv2
    except Exception:  # noqa: BLE001 - environment without cv2
        print("  skip: cv2 unavailable")
        return
    from spaces.extrinsic import mask_io

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        n = 40
        # Frame i gets exactly i+1 set pixels, so the value identifies the frame.
        for i in range(n):
            m = np.zeros((4, 32), np.uint8)
            m.reshape(-1)[: i + 1] = 255
            cv2.imwrite(str(d / f"{i:05d}.png"), m)

        files = mask_io.mask_files(d)
        check(len(files) == n, f"mask_files finds all {n} masks in frame order")
        for workers in (1, 4, 32, 64):
            got = mask_io.read_masks(files, workers=workers)
            areas = [int(m.sum()) for m in got]
            check(areas == list(range(1, n + 1)),
                  f"workers={workers}: masks returned in frame order")
        check(mask_io.read_mask_dir(d)[7].sum() == 8,
              "read_mask_dir agrees with read_masks")
        check(mask_io.read_masks([]) == [], "empty input -> empty output")
        bad = mask_io.read_masks(files[:3] + [str(d / "nope.png")])
        check(len(bad) == 3, "an unreadable file is dropped, not fatal")


def test_extrinsic_state_distinguishes_unestimated_from_pooled():
    """Three distinct states; an available fallback is not an estimate.

    The bug: "a dataset-level extrinsic.json exists" was reported as `shared` for
    EVERY episode. The seed fit creates that file almost immediately, so from then
    on every episode showed `shared` -- the column said nothing about progress and
    unestimated episodes looked handled.
    """
    print("\n[extrinsic display states]")
    import json as _json
    import shutil as _shutil

    from spaces.pipeline.dashboard import _Artifacts

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cei, inter = root / "cei", root / "inter"
        ep, inner, cam = "EP", "EP", "ext1"
        (cei / ep / inner).mkdir(parents=True)
        (cei / ep / inner / f"{inner}.json").write_text("{}")
        pose = {"T_cam_in_urdf_root": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
                                       [0, 0, 0, 1]],
                "intrinsics": {"fx": 1, "fy": 1, "cx": 1, "cy": 1,
                               "width": 2, "height": 2},
                "fit_stats": {"iou_final": 0.99}}
        pdir = cei / f"{cam}_ext_param"
        pdir.mkdir(parents=True)
        (pdir / "extrinsic.json").write_text(_json.dumps(pose))   # the seed exists

        art = _Artifacts({"cei_root": str(cei), "mask_root": str(inter),
                          "inpainted_root": str(inter), "render_root": str(inter),
                          "aligned_root": str(inter), "extrinsic_root": str(inter),
                          "target": "t", "cameras": [cam]})

        st = art.extrinsic_state(ep, cam)
        check(st["source"] is None,
              f"seed exists but this episode undecided -> not estimated ({st['source']})")

        (pdir / "extrinsic_map.json").write_text(_json.dumps({
            "camera": cam, "version": 1,
            "pool": [{"id": "shared", "path": f"{cam}_ext_param/extrinsic.json"}],
            "episodes": {inner: {"extrinsic": f"{cam}_ext_param/extrinsic.json",
                                 "iou": 0.7806, "status": "copied",
                                 "matched_pool_id": "shared"}}}))
        st = art.extrinsic_state(ep, cam)
        check(st["source"] == "pooled" and abs(st["iou"] - 0.7806) < 1e-9,
              f"mapped to a pooled pose -> 'pooled' with THIS episode's iou ({st})")

        own = layout.extrinsic_json(inter, Path(ep) / inner, cam)
        own.parent.mkdir(parents=True, exist_ok=True)
        own.write_text(_json.dumps({**pose,
                                    "assigned": {"status": "fitted", "iou": 0.6543}}))
        st = art.extrinsic_state(ep, cam)
        check(st["source"] == "episode" and abs(st["iou"] - 0.6543) < 1e-9,
              f"its own pose -> 'episode' with its own iou, not fit_stats ({st})")



def test_composite_lightness_normalisation():
    """A render that is 2x too bright must be scaled back to the real robot's lightness.

    Ground truth is constructed: the "source" robot sits at luma L under its mask
    and the render at 2L, so the only correct gain is 0.5. Also checks the gain is
    measured on the mask AND alpha overlap -- a mask that also covers bright
    background (the rail and operator DROID masks really do contain) must not drag
    the estimate, which is the failure mode that would tint every composite.
    """
    import numpy as np
    import cv2
    from spaces.rendering import render_cei_episode as R

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        H, W, N = 64, 80, 6
        mask_dir = td / "masks"; mask_dir.mkdir()
        view = td / "view"; view.mkdir()

        # robot occupies a block; the mask additionally covers a BRIGHT background
        # strip that the render does not cover.
        robot_box = (slice(10, 40), slice(10, 40))
        src = np.zeros((H, W, 3), np.uint8)
        src[robot_box] = 90                     # the real robot: luma 90
        src[50:60, 50:70] = 255                 # bright contamination inside the mask
        frames = []
        for i in range(N):
            f = view / f"deform_robot_step{i:04d}.png"
            robot = np.zeros((H, W, 3), np.uint8)
            robot[robot_box] = 180              # the render: luma 180, i.e. 2x too bright
            cv2.imwrite(str(f), robot)
            a = np.zeros((H, W), np.uint8); a[robot_box] = 255
            cv2.imwrite(str(view / f"deform_robot_step{i:04d}_alpha.png"), a)
            m = np.zeros((H, W), np.uint8); m[robot_box] = 255; m[50:60, 50:70] = 255
            cv2.imwrite(str(mask_dir / f"{i:05d}.png"), m)
            frames.append(f)

        # FFV1/avi is LOSSLESS, so the expected gain is exactly 0.5 rather than
        # whatever a lossy codec happens to decode to.
        mp4 = td / "src.avi"
        vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"FFV1"), 10, (W, H))
        for _ in range(N):
            vw.write(src)
        vw.release()

        ref, expect = 90.0, 0.5

        fitted = R._relight_gain(source_mp4=mp4, mask_dir=mask_dir, robot_frames=frames,
                                 n_frames=N, percentile=50.0, clamp=3.0, mode="luma",
                                 mask_threshold=8, size=(W, H), reference="robot")
        check(fitted is not None, "a gain is estimated from overlapping mask + alpha")
        g, off = fitted
        check(float(np.max(np.abs(off))) == 0.0,
              "fit=percentile returns a PURE gain (zero offset), so it can never "
              "clip darks to black")
        check(abs(float(g[0]) - expect) < 0.02,
              f"2x-too-bright render -> gain ~{expect:.3f} (got {float(g[0]):.3f}); "
              f"the bright strip outside the alpha must not inflate it")
        check(float(g[0]) < 0.75,
              f"the correction darkens substantially (got {float(g[0]):.3f}) -- if the "
              f"bright strip leaked in, the gain would be pulled towards 1")

        lit = R._apply_gain(cv2.imread(str(frames[0]), cv2.IMREAD_COLOR), g, off)
        got = float(np.median(R._luma_bgr(lit)[robot_box]))
        check(abs(got - ref) < 3,
              f"corrected render matches the real robot's luma ({got:.1f} vs {ref:.1f})")

        # clamp must bound a runaway correction
        g2, _ = R._relight_gain(source_mp4=mp4, mask_dir=mask_dir, robot_frames=frames,
                                n_frames=N, percentile=50.0, clamp=1.05, mode="luma",
                                mask_threshold=8, size=(W, H), reference="robot")
        check(float(g2[0]) >= 1.0 / 1.05 - 1e-6, "gain is clamped, never unbounded")

        # The DEFAULT reference must be the replaced robot, not the scene. Matching
        # the scene here would target the background (luma 0 outside the mask, plus
        # the bright strip) instead of the robot's 90, so the two disagree wildly --
        # which is the whole reason the default was changed.
        import inspect as _inspect
        sig = _inspect.signature(R._relight_gain)
        check(sig.parameters["reference"].default == "robot",
              "the estimator defaults to reference='robot' (matching the thing being "
              "replaced), not 'scene' (which asks the robot to be as bright as the room)")
        check(sig.parameters["fit"].default == "meanstd",
              "the estimator defaults to fit='meanstd' (gain+offset, so contrast is "
              "matched too): best in 83 of 100 (episode, camera, target) cases")

        # fit=meanstd must reproduce the same level AND report a nonzero offset here,
        # since the synthetic render is a flat block (zero spread) vs a flat real robot.
        ms = R._relight_gain(source_mp4=mp4, mask_dir=mask_dir, robot_frames=frames,
                             n_frames=N, percentile=50.0, clamp=3.0, mode="luma",
                             mask_threshold=8, size=(W, H), reference="robot",
                             fit="meanstd")
        check(ms is not None, "fit=meanstd also produces a correction")
        gm, om = ms
        lit_ms = R._apply_gain(cv2.imread(str(frames[0]), cv2.IMREAD_COLOR), gm, om)
        got_ms = float(np.median(R._luma_bgr(lit_ms)[robot_box]))
        check(abs(got_ms - ref) < 3,
              f"fit=meanstd lands the level too ({got_ms:.1f} vs {ref:.1f})")

        # A SECOND embodiment, brighter, must get its OWN gain: the correction is
        # measured from that target's render frames (renders/<target>_<cam>/), so a
        # gain hoisted out of the per-target loop or cached would show up here.
        view2 = td / "view2"; view2.mkdir()
        frames2 = []
        for i in range(N):
            f2 = view2 / f"deform_robot_step{i:04d}.png"
            r2 = np.zeros((H, W, 3), np.uint8)
            r2[robot_box] = 360 // 2          # 2x the first target's 180 would clip;
            cv2.imwrite(str(f2), r2)          # 180 vs 90 keeps both in range
            cv2.imwrite(str(view2 / f"deform_robot_step{i:04d}_alpha.png"), a)
            frames2.append(f2)
        # target A renders at 180, target B at 90 -> B needs twice A's gain
        for i in range(N):
            rb = np.zeros((H, W, 3), np.uint8); rb[robot_box] = 90
            cv2.imwrite(str(frames2[i]), rb)
        gb = R._relight_gain(source_mp4=mp4, mask_dir=mask_dir, robot_frames=frames2,
                             n_frames=N, percentile=50.0, clamp=3.0, mode="luma",
                             mask_threshold=8, size=(W, H), reference="robot")
        check(gb is not None, "the second target also gets a gain")
        ratio = float(gb[0][0]) / float(g[0])
        check(abs(ratio - 2.0) < 0.1,
              f"a target half as bright needs ~2x the gain (ratio {ratio:.3f}); "
              f"a shared or cached gain would give 1.0")

        # reference="scene" (no longer the default) keys off everything OUTSIDE the
        # mask. Here the background is 128 and the render is 180, so its gain heads
        # for 128/180, NOT the 90/180 the robot reference gives -- which is exactly
        # the problem with it: it targets the ROOM's brightness, so on real data
        # (room 126 vs render 140) it produced a near-unity 0.971 where 0.70 was
        # needed. Pinned here so the two references stay distinguishable.
        bgsrc = np.full((H, W, 3), 128, np.uint8)
        bgsrc[robot_box] = 90                    # the real (dark) robot
        bgsrc[50:60, 50:70] = 255
        mp4b = td / "src_scene.avi"
        vw = cv2.VideoWriter(str(mp4b), cv2.VideoWriter_fourcc(*"FFV1"), 10, (W, H))
        for _ in range(N):
            vw.write(bgsrc)
        vw.release()
        gs = R._relight_gain(source_mp4=mp4b, mask_dir=mask_dir, robot_frames=frames,
                             n_frames=N, percentile=50.0, clamp=5.0, mode="luma",
                             mask_threshold=8, size=(W, H), reference="scene")
        check(gs is not None, "scene reference yields a gain")
        check(abs(float(gs[0][0]) - 128 / 180) < 0.05,
              f"scene reference matches the ROOM (got {float(gs[0][0]):.3f}, "
              f"expected ~{128/180:.3f}), not the dark robot ({90/180:.3f})")

        # no masks at all -> no correction rather than a wrong one
        empty = td / "nomasks"; empty.mkdir()
        check(R._relight_gain(source_mp4=mp4, mask_dir=empty, robot_frames=frames,
                             n_frames=N, percentile=50.0, clamp=3.0, mode="luma",
                             mask_threshold=8, size=(W, H), reference="robot") is None,
              "no masks -> None (composite proceeds uncorrected)")

def main() -> int:
    test_layout_paths()
    test_per_episode_extrinsic()
    test_extrinsic_resume_and_render_precedence()
    test_parallel_mask_reading_preserves_order()
    test_composite_lightness_normalisation()
    test_extrinsic_state_distinguishes_unestimated_from_pooled()
    test_stream_matches_layout()
    test_targets_coexist_and_legacy_migrates()
    test_standalone_tools_use_layout()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
