#!/usr/bin/env python
"""cei_to_lerobot: the converted tree is a valid LeRobot v2.1 dataset, and it is FILTERED.

Two classes of bug this pins, both of which would be discovered late and expensively --
the first by a trainer that silently learns from data the filter rejected, the second by
lerobot refusing to load the dataset after hours of conversion:

  * the filter's verdict must be honoured. A flagged (episode, target, camera) must not
    reach the dataset, an episode whose second camera was flagged must not be admitted
    with a half-empty feature set, and a tree with NO filter report must be refused
    rather than converted wholesale.
  * the format must be exactly what openpi's pinned lerobot reads: the v2.1 file layout,
    parquet dtypes that match the declared features (lerobot takes dtypes from the file,
    not from info.json), a globally contiguous ``index`` across episodes, pooled
    ``tasks.jsonl``, and per-episode statistics.

Synthetic deliverables, so this needs no dataset -- only ffmpeg for a real h264 clip.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

_spec = importlib.util.spec_from_file_location(
    "cei_to_lerobot", _REPO / "scripts" / "cei_to_lerobot.py")
c2l = importlib.util.module_from_spec(_spec)
sys.modules["cei_to_lerobot"] = c2l              # picklable for the process pool
_spec.loader.exec_module(c2l)

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  ok: {msg}")
    else:
        raise AssertionError(msg)


def _clip(path: Path, frames: int) -> bool:
    """A real h264 clip, so the video path is exercised end to end."""
    path.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", f"testsrc=size=64x48:rate=30:duration={frames / 30:.3f}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-frames:v", str(frames), str(path)],
        capture_output=True)
    return r.returncode == 0 and path.is_file()


def _episode(root: Path, target: str, ep: str, n: int, cams: list,
             qdim: int = 23, task: str | None = "wipe the pan") -> bool:
    d = root / target / ep / ep
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(ep)) % 2**31)
    frames = []
    for i in range(n):
        q = (0.1 * i + rng.normal(0, 0.01, qdim)).astype(float)
        frames.append({"frame_index": i, "action_index": i,
                       # ~15 Hz, which is what DROID actually records -- the JSON's fps
                       # field says 30 because droid2cei re-encoded at 30
                       "master_timestamp": 1000 + 67 * i,
                       "action_timestamp": 1000 + 67 * i,
                       "gripper_position": float(i) / max(n - 1, 1),
                       "qpos": q.tolist(), "arm_positions": q[:7].tolist(),
                       "hand_positions": q[7:].tolist()})
    blob = {"format": "cei_droid_episode", "episode_name": ep, "fps": 30.0,
            "num_frames": n, "qpos_dim": qdim, "source_embodiment": "franka_robotiq",
            "target_embodiment": target, "frames": frames}
    if task:
        blob["droid_annotations"] = {"language_instructions": [task]}
    (d / f"{ep}.json").write_text(json.dumps(blob))
    return all(_clip(d / f"{cam}.mp4", n) for cam in cams)


def _report(root: Path, items: list) -> None:
    (root / "_filter_report.json").write_text(json.dumps(
        {"format": "cei_filter_report", "n_items": len(items), "items": items}))


def _item(ep: str, target: str, cam: str, reasons: list) -> dict:
    return {"dataset": root_name, "target": target, "ep": ep, "inner": ep,
            "camera": cam, "reasons": reasons}


root_name = "synthetic"


def test_filter_verdict_is_honoured() -> None:
    print("[test] the filter's verdict decides what is converted")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "synthetic_cei_final"
        ok = True
        for ep in ("good", "flagged_one_cam", "flagged_both"):
            ok &= _episode(root, "tgt", ep, 8, ["ext1", "ext2"])
        if not ok:
            print("  SKIP: ffmpeg unavailable", file=sys.stderr)
            return
        _report(root, [
            _item("good", "tgt", "ext1", []), _item("good", "tgt", "ext2", []),
            _item("flagged_one_cam", "tgt", "ext1", []),
            _item("flagged_one_cam", "tgt", "ext2", ["extrinsic_grasp_offset"]),
            _item("flagged_both", "tgt", "ext1", ["grasp_no_contact"]),
            _item("flagged_both", "tgt", "ext2", ["grasp_no_contact"]),
        ])
        # episode_unit="episode" on purpose: this is the COUPLED admission rule, where
        # both views belong to one episode. The per-camera default is covered above.
        got, stats = c2l.discover([root], ["ext1", "ext2"], False, False,
                                  episode_unit="episode")
        eps = sorted(r["ep"] for r in got.get("tgt", []))
        check(eps == ["good"],
              f"only the clean episode is admitted ({eps}); one flagged camera drops the "
              f"episode because a LeRobot dataset has ONE feature set")
        check(stats["flagged"] == 3, f"3 flagged (episode, camera) counted "
                                     f"({stats['flagged']})")
        check(stats["incomplete"] == 1,
              "the half-flagged episode is reported as incomplete, not silently dropped")
        got2, _ = c2l.discover([root], ["ext1", "ext2"], False, True,
                               episode_unit="episode")
        eps2 = sorted(r["ep"] for r in got2.get("tgt", []))
        check(eps2 == ["flagged_one_cam", "good"],
              f"--allow_missing_camera admits it with the surviving camera ({eps2})")
        rec = next(r for r in got2["tgt"] if r["ep"] == "flagged_one_cam")
        check(rec["cameras"] == ["ext1"],
              "and carries only the camera that survived the filter")
        # a tree that was never filtered must not convert silently
        (root / "_filter_report.json").unlink()
        try:
            c2l.discover([root], ["ext1"], False, False)
            raised = False
        except SystemExit:
            raised = True
        check(raised, "a missing filter report is fatal, not treated as 'nothing flagged'")
        got3, _ = c2l.discover([root], ["ext1"], True, False)
        check(len(got3["tgt"]) == 3, "--no_filter converts everything, explicitly")
        # "not flagged" is not "judged and clean". An item rendered AFTER the last filter
        # pass is mentioned nowhere in the report, and converting it would put unchecked
        # data in a dataset labelled filtered -- the state a tree is in whenever the
        # pipeline is still catching up, so this is the common case, not a corner one.
        _report(root, [_item("good", "tgt", "ext1", [])])       # judges ext1 of one ep
        got4, st4 = c2l.discover([root], ["ext1"], False, False)
        check(sorted(r["ep"] for r in got4.get("tgt", [])) == ["good"],
              "only the judged, unflagged item is admitted")
        check(st4["unjudged"] == 2,
              f"the two unmentioned items are counted as UNJUDGED ({st4['unjudged']}), "
              f"not silently admitted")
        check(st4["unjudged_examples"],
              f"and named, so a stale report is actionable ({st4['unjudged_examples'][0]})")
        got5, _ = c2l.discover([root], ["ext1"], False, False, allow_unreported=True)
        check(len(got5["tgt"]) == 3,
              "--allow_unreported admits them, which has to be asked for explicitly")
        # a camera that was never rendered is ABSENT, not unjudged: conflating the two
        # would warn about every view the pipeline has not produced. Judge EVERY existing
        # camera, then delete one file -- anything still counted as unjudged can only come
        # from the missing file, which is the property under test.
        (root / "tgt" / "good" / "good" / "ext2.mp4").unlink()
        _report(root, [_item(ep, "tgt", cam, [])
                       for ep in ("good", "flagged_one_cam", "flagged_both")
                       for cam in ("ext1", "ext2")])
        got6, st6 = c2l.discover([root], ["ext1", "ext2"], False, True)
        check(st6["unjudged"] == 0,
              f"an unrendered camera is not reported as unjudged ({st6['unjudged']})")
        rec6 = next(r for r in got6["tgt"] if r["ep"] == "good")
        check(rec6["cameras"] == ["ext1"],
              "and the episode is admitted with the camera that does exist")


def test_each_camera_can_be_its_own_episode() -> None:
    """--episode_unit camera: the two exterior views become two single-view episodes.

    Why the mode exists: the filter judges cameras separately, so coupling them means a
    flagged ext2 costs a perfectly good ext1. Split, each view is admitted on its own and
    the dataset carries ONE image feature -- which is also what openpi's DROID configs
    expect. The key must be the same whichever camera it came from, or the feature set
    would depend on the view and could not be one dataset.
    """
    print("[test] each camera can be its own episode")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "synthetic_cei_final"
        if not _episode(root, "tgt", "a", 5, ["ext1", "ext2"]):
            print("  SKIP: ffmpeg unavailable", file=sys.stderr)
            return
        _report(root, [_item("a", "tgt", "ext1", []),
                       _item("a", "tgt", "ext2", ["grasp_no_contact"])])
        cam, _ = c2l.discover([root], ["ext1", "ext2"], False, False,
                              episode_unit="camera")
        recs = cam["tgt"]
        check(len(recs) == 1 and recs[0]["camera"] == "ext1",
              "the flagged view is dropped and the clean one still becomes an episode — "
              "which the coupled mode cannot do")
        coupled, st = c2l.discover([root], ["ext1", "ext2"], False, False,
                                   episode_unit="episode")
        check(not coupled and st["incomplete"] == 1,
              "coupled, the same episode is lost entirely")
        # both clean: two episodes out of one deliverable
        _report(root, [_item("a", "tgt", c, []) for c in ("ext1", "ext2")])
        cam2, _ = c2l.discover([root], ["ext1", "ext2"], False, False,
                               episode_unit="camera")
        check(len(cam2["tgt"]) == 2, "two views -> two episodes")
        check([r["camera"] for r in cam2["tgt"]] == ["ext1", "ext2"],
              "ordered deterministically, so episode indices are stable across runs")
        check(all(len(r["cameras"]) == 1 for r in cam2["tgt"]),
              "each carries exactly one view")


def test_schemas_carry_the_right_arrays() -> None:
    print("[test] both openpi schemas produce the arrays they promise")
    blob = {"fps": 30.0, "frames": [
        {"qpos": [float(i)] * 5, "arm_positions": [float(i)] * 7,
         "hand_positions": [0.0], "gripper_position": 0.5 * i} for i in range(4)]}
    full = c2l.frame_arrays(blob, "full", 1)
    check(sorted(full) == ["actions", "state"], "full: state + actions")
    check(full["state"].shape == (4, 5) and full["actions"].shape == (4, 5),
          f"full: the target's own dim is kept ({full['state'].shape})")
    check(np.allclose(full["actions"][:-1], full["state"][1:]),
          "full: actions[t] is the NEXT state, so the policy predicts where to go")
    check(np.allclose(full["actions"][-1], full["state"][-1]),
          "full: the last action repeats the final state, keeping the arrays aligned "
          "with the video")
    dr = c2l.frame_arrays(blob, "droid", 1)
    check(sorted(dr) == ["actions", "gripper_position", "joint_position"],
          "droid: openpi's DROID key names")
    check(dr["joint_position"].shape == (4, 7) and dr["actions"].shape == (4, 8),
          f"droid: 7 joints and 8-D actions ({dr['joint_position'].shape}, "
          f"{dr['actions'].shape})")
    check(np.allclose(dr["actions"][0, :7], 30.0),
          "droid: actions are joint VELOCITIES (1 rad/frame x 30 fps = 30), which is "
          "what pi05-droid was pre-trained on")
    check(np.allclose(dr["actions"][:, 7], dr["gripper_position"][:, 0]),
          "droid: the 8th action is the gripper position, absolute")
    # a 6-DoF arm must be padded, not silently truncated or mis-shaped
    six = {"fps": 30.0, "frames": [{"qpos": [0.0] * 4, "arm_positions": [0.0] * 6,
                                    "gripper_position": 0.0} for _ in range(3)]}
    check(c2l.frame_arrays(six, "droid", 1)["joint_position"].shape == (3, 7),
          "droid: a 6-joint arm (the ur7e targets) is zero-padded to 7")
    # subsampling halves the frames and scales the velocity by the new fps
    half = c2l.frame_arrays(blob, "droid", 2)
    check(half["joint_position"].shape[0] == 2,
          "--subsample 2 keeps every other frame")
    check(np.allclose(half["actions"][0, :7], 2 * 15.0),
          "and the velocity uses the SUBSAMPLED fps, so it stays in rad/s")


def test_measured_fps_retimes_the_video_to_match() -> None:
    """Declaring the real rate is only safe if the VIDEO is retimed with it.

    The composites say 30 fps but hold ~15 Hz captures. LeRobot decodes by TIMESTAMP, so
    declaring 15 while the container still says 30 would fetch frame 2i for state i --
    images silently stopping matching states, the worst kind of bug in a training set. So
    --fps_mode measured retimes each video by stream copy (no re-encode, every frame kept)
    and only then declares the lower rate.
    """
    print("[test] --fps_mode measured retimes the video")
    import argparse
    import shutil
    if not shutil.which("ffprobe"):
        print("  SKIP: no ffprobe", file=sys.stderr)
        return
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "synthetic_cei_final"
        if not _episode(root, "tgt", "a", 12, ["ext1"]):
            print("  SKIP: ffmpeg unavailable", file=sys.stderr)
            return
        _report(root, [_item("a", "tgt", "ext1", [])])
        got, _ = c2l.discover([root], ["ext1"], False, False)

        def build(mode):
            out = Path(td) / mode
            a = argparse.Namespace(
                schema="full", subsample=1, cameras=["ext1"], video_mode="auto",
                episode_unit="camera", wrist_from="none",
                default_prompt="do something", no_image_stats=True, workers=1,
                no_filter=False, fps_mode=mode, rate_sample=5)
            c2l.write_dataset("tgt", got["tgt"], out, a)
            info = json.loads((out / "meta" / "info.json").read_text())
            v = out / "videos/chunk-000/exterior_image_1_left/episode_000000.mp4"
            r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=r_frame_rate,nb_frames",
                                "-of", "csv=p=0", str(v)],
                               capture_output=True, text=True).stdout.strip()
            return info, r.split(","), out

        c_info, c_probe, _ = build("container")
        check(c_info["fps"] == 30 and c_probe[0] == "30/1",
              f"container mode declares 30 and leaves the video at 30 ({c_probe[0]})")
        check(c_info["cei"]["video_retimed"] is False,
              "and does not rewrite the video, so it can stay hardlinked")

        m_info, m_probe, m_out = build("measured")
        check(m_info["fps"] == 15,
              f"measured mode declares the CONTROL rate, 15, not the mean-interval 14 "
              f"({m_info['fps']})")
        check(m_probe[0] == "15/1",
              f"and the video's container rate moves with it ({m_probe[0]}), which is "
              f"what keeps decode-by-timestamp on the right frame")
        check(int(m_probe[1]) == 12,
              f"every frame is kept ({m_probe[1]} of 12), so no data is lost to retiming")
        check(m_info["cei"]["video_retimed"] is True
              and m_info["cei"]["measured_fps"] is not None,
              f"and it is recorded (measured_fps {m_info['cei']['measured_fps']})")
        # the timestamps in the parquet must agree with the declared rate
        import pyarrow.parquet as pq
        ts = pq.read_table(m_out / "data/chunk-000/episode_000000.parquet"
                           ).column("timestamp").to_pylist()
        check(abs(ts[1] - 1 / 15) < 1e-6,
              f"parquet timestamps step at 1/15 s ({ts[1]:.4f}), matching the container")


def test_written_dataset_is_valid_v21() -> None:
    print("[test] the written tree is a valid LeRobot v2.1 dataset")
    try:
        import pyarrow.parquet as pq
    except Exception:
        print("  SKIP: no pyarrow", file=sys.stderr)
        return
    import argparse
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "synthetic_cei_final"
        lengths = {"a": 6, "b": 9}
        ok = True
        for ep, n in lengths.items():
            ok &= _episode(root, "tgt", ep, n, ["ext1"],
                           task="wipe the pan" if ep == "a" else "open the drawer")
        if not ok:
            print("  SKIP: ffmpeg unavailable", file=sys.stderr)
            return
        _report(root, [_item(ep, "tgt", "ext1", []) for ep in lengths])
        got, _ = c2l.discover([root], ["ext1"], False, False)
        a = argparse.Namespace(
            schema="full", subsample=1, cameras=["ext1"], video_mode="auto",
            episode_unit="camera", fps_mode="container", rate_sample=5,
            wrist_from="none", default_prompt="do something", no_image_stats=False,
            workers=2, no_filter=False)
        out = Path(td) / "lerobot" / "tgt"
        res = c2l.write_dataset("tgt", got["tgt"], out, a)
        check(res["episodes"] == 2 and res["frames"] == sum(lengths.values()),
              f"{res['episodes']} episode(s), {res['frames']} frame(s) written")
        check(res["tasks"] == 2, "the two distinct instructions became two tasks")
        problems = c2l.validate(out)
        check(not problems, f"validate() reports no problems ({problems[:3]})")
        info = json.loads((out / "meta" / "info.json").read_text())
        check(info["codebase_version"] == "v2.1", "info.json declares v2.1")
        check(info["data_path"] ==
              "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
              "the v2.1 data path template")
        check(info["video_path"] == ("videos/chunk-{episode_chunk:03d}/{video_key}/"
                                    "episode_{episode_index:06d}.mp4"),
              "the v2.1 video path template")
        check(info["chunks_size"] == 1000 and info["fps"] == 30,
              "chunk size 1000 and an INTEGER fps, as lerobot writes them")
        # dtypes must match the declared features: lerobot reads them from the file
        t0 = pq.read_table(out / "data" / "chunk-000" / "episode_000000.parquet")
        check(str(t0.schema.field("state").type) == "list<element: float>",
              f"state is list<float32> ({t0.schema.field('state').type})")
        check(str(t0.schema.field("timestamp").type) == "float",
              "timestamp is float32, matching info.json")
        check(str(t0.schema.field("index").type) == "int64", "index is int64")
        # index must be globally contiguous, which is what lets a sampler address frames
        t1 = pq.read_table(out / "data" / "chunk-000" / "episode_000001.parquet")
        idx = t0.column("index").to_pylist() + t1.column("index").to_pylist()
        check(idx == list(range(sum(lengths.values()))),
              "index runs 0..N-1 across episode boundaries")
        check(set(t0.column("episode_index").to_pylist()) == {0}
              and set(t1.column("episode_index").to_pylist()) == {1},
              "episode_index is per episode")
        check(len({tuple(t0.column("task_index").to_pylist())[0],
                   tuple(t1.column("task_index").to_pylist())[0]}) == 2,
              "the two episodes point at different tasks")
        stats = [json.loads(x) for x in
                 (out / "meta" / "episodes_stats.jsonl").read_text().splitlines() if x]
        check(len(stats) == 2 and {"state", "actions"} <= set(stats[0]["stats"]),
              "per-episode statistics exist for the numeric features")
        check("exterior_image_1_left" in stats[0]["stats"],
              "and for the video, sampled rather than fully decoded")
        prov = [json.loads(x) for x in
                (out / "meta" / "cei_episodes.jsonl").read_text().splitlines() if x]
        check(len(prov) == 2 and prov[0]["ep"] in lengths,
              "provenance maps every episode index back to its deliverable")
        # a corrupted dataset must be caught rather than shipped
        (out / "data" / "chunk-000" / "episode_000001.parquet").unlink()
        check(c2l.validate(out), "validate() catches a missing parquet")


def main() -> int:
    test_filter_verdict_is_honoured()
    test_each_camera_can_be_its_own_episode()
    test_schemas_carry_the_right_arrays()
    test_measured_fps_retimes_the_video_to_match()
    test_written_dataset_is_valid_v21()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
