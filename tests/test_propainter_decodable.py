#!/usr/bin/env python
"""ProPainter skips clips its reader cannot decode (CPU, no GPU deps).

Regression target. A handful of (episode, camera) pairs failed inpainting within
seconds, on BOTH cameras, and the SAME episodes failed across datasets and across
every run:

    av.error.BlockingIOError: [Errno 11] Resource temporarily unavailable
    [swscaler] Failed initializing scaling graph (Resource temporarily unavailable)

The traceback puts the crash in read_frame_from_videos -> torchvision.io.read_video,
decoding the INPUT video before any ProPainter model is built. read_video decodes the
whole clip into ONE in-memory tensor, so two shapes of clip break it, both properties
of the recording rather than of the machine:

  * very long ones -- measured at the 99.7-100th percentile of episode length
    (2,649-3,245 frames against a median of ~200), failing at ~19s;
  * degenerate 1-frame ones, failing at ~7s.

--max_episode_frames (4000) admits both, because it is sized for SAM3's VRAM, which
chunks. Retrying never helps, so the orchestrator must skip them ONCE with a note
instead of burning two GPU slots per episode on every restart forever.

Note this replaced an earlier wrong fix of mine (a per-job CPU thread cap), which
bounded thread COUNT and could not affect the size of a single allocation.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

import spaces.pipeline.stream as st  # noqa: E402

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  ok: {msg}")
    else:
        raise AssertionError(msg)


def _cfg(tmp: Path, lengths: dict, cap: int = 2000):
    """A CEI root whose frame-count cache says each episode has N frames."""
    from spaces.pipeline.scheduling import NodeContext
    cei = tmp / "cei"
    frames = {}
    for ep, n in lengths.items():
        inner = cei / ep / ep
        inner.mkdir(parents=True, exist_ok=True)
        (inner / f"{ep}.json").write_text(json.dumps({"format": "cei_droid_episode"}))
        frames[f"{ep}/{ep}"] = n
    (cei / "cei_frame_counts.json").write_text(json.dumps(
        {"format": "cei_frame_counts", "frames": frames}))
    st._CEI_FRAMES_CACHE.clear()
    root = Path("/nonexistent")
    return st.PipelineConfig(
        input_dir=root, cei_root=cei, intermediate_root=tmp, final_root=tmp,
        mask_root=tmp, inpainted_root=tmp, aligned_root=tmp, render_root=tmp,
        source="franka_robotiq", target="franka_leap", cameras=["ext1", "ext2"],
        sam3_checkpoint=root, sam3_prompt="robotic arm", sam3_det_thresh=0.6,
        sam3_keep_top_k=0, sam3_prompt_frames=3, sam3_det_thresh_by_camera={},
        sam3_keep_top_k_by_camera={}, sam3_prompt_frames_by_camera={},
        fallback_fx=None, fallback_fy=None, fallback_cx=None, fallback_cy=None,
        fallback_hfov_deg=87.0, fallback_vfov_deg=58.0,
        sam3_python=Path(sys.executable), robogs_python=Path(sys.executable),
        robogs_root=root, fit_seed_index=0,
        limits={n: 1 for n in ("droid2cei", "sam3", "propainter", "fit_cei",
                               "extrinsic", "align", "render")},
        order="stage", ensure_extrinsics=False, dashboard=False, node=NodeContext(),
        propainter_max_decode_frames=cap,
    )


def test_skips_long_and_degenerate() -> None:
    print("[test] over-cap and 1-frame clips are skipped; normal ones are kept")
    with tempfile.TemporaryDirectory() as t:
        cfg = _cfg(Path(t), {
            "Normal": 231,          # the dataset median
            "Long": 3211,           # the measured batch5 failure
            "OneFrame": 1,          # the measured 7s failure
            "JustUnder": 1999,      # boundary: must be attempted
        }, cap=2000)
        pairs = [(ep, cam) for ep in ("Normal", "Long", "OneFrame", "JustUnder")
                 for cam in ("ext1", "ext2")]
        keep, skip = st._drop_undecodable(cfg, pairs)
        kept_eps = {ep for ep, _ in keep}
        skipped_eps = {ep for ep, _, _ in skip}
        check(kept_eps == {"Normal", "JustUnder"},
              f"kept the decodable episodes ({sorted(kept_eps)})")
        check(skipped_eps == {"Long", "OneFrame"},
              f"skipped the long and 1-frame ones ({sorted(skipped_eps)})")
        check(len(skip) == 4, f"BOTH cameras of each skipped, not just one ({len(skip)})")


def test_cap_zero_disables_length_check() -> None:
    print("[test] cap=0 disables the length check but still skips 1-frame clips")
    with tempfile.TemporaryDirectory() as t:
        cfg = _cfg(Path(t), {"Long": 3211, "OneFrame": 1}, cap=0)
        keep, skip = st._drop_undecodable(cfg, [("Long", "ext1"), ("OneFrame", "ext1")])
        check(("Long", "ext1") in keep, "cap=0 lets a long clip through")
        check([s[0] for s in skip] == ["OneFrame"],
              "a 1-frame clip is skipped regardless of the cap -- it is undecodable, "
              "not merely large")


def test_unknown_length_is_attempted() -> None:
    """An episode with no cached count must not be silently skipped."""
    print("[test] unknown frame count is attempted, not skipped")
    with tempfile.TemporaryDirectory() as t:
        cfg = _cfg(Path(t), {"Known": 231}, cap=2000)
        keep, skip = st._drop_undecodable(cfg, [("Unmeasured", "ext1")])
        check(keep == [("Unmeasured", "ext1")] and not skip,
              "no cached count (-1) -> attempted, so a cache gap cannot silently "
              "drop work")


def test_pipeline_guard_rejects_before_running() -> None:
    """The subprocess-side guard: it must refuse without invoking ProPainter."""
    print("[test] propainter_pipeline refuses undecodable clips up front")
    import spaces.inpainting.propainter_pipeline as pp
    src = Path(pp.__file__).read_text()
    check("max_decode_frames" in src,
          "the wrapper takes a max_decode_frames bound")
    check("single frame" in src and "too long to decode" in src,
          "it names both causes distinctly, so a log says which one applied")
    # the guard must sit BEFORE subprocess.run, or it cannot prevent the crash
    check(src.index("too long to decode") < src.index("subprocess.run(cmd"),
          "the check runs before ProPainter is invoked")


def main() -> int:
    test_skips_long_and_degenerate()
    test_cap_zero_disables_length_check()
    test_unknown_length_is_attempted()
    test_pipeline_guard_rejects_before_running()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
