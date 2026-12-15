#!/usr/bin/env python3
"""Render the simulation variant of an existing rendered dataset -- step 6 only.

WHY ONLY STEP 6
    The simulation dataset differs from the RoboGS one in exactly one respect: how the
    robot is drawn. The SAM 3 masks, the ProPainter background, the fitted extrinsics and
    the retargeted qpos are all upstream of the renderer and are reused byte-for-byte, so
    re-running them would cost days of compute to reproduce identical inputs. Even the
    deliverable json is identical -- the ACTIONS are the same retargeted trajectory -- so it
    is hardlinked rather than rewritten, which also guarantees the two datasets cannot
    drift in their labels.

    What that buys: the comparison isolates the renderer. Anything else differing between
    the two datasets would be a confound, and reusing the inputs makes that impossible
    rather than merely unlikely.

WHICH EPISODES
    Exactly the (episode, camera) pairs of the reference LeRobot dataset, read from its
    ``meta/cei_episodes.jsonl``. Not "all episodes that happen to have inputs" -- the
    reference set was admitted by the filter, and reproducing it exactly is what makes the
    two datasets comparable at a fixed 112 container-hours.

OUTPUT
    ``<out_root>/<target>/<ep>/<inner>/{<inner>.json, <cam>.mp4}`` -- the deliverable
    layout ``scripts/cei_to_lerobot.py`` already reads, so export needs no new code.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

# EGL before MuJoCo is imported anywhere in the worker
os.environ.setdefault("MUJOCO_GL", "egl")


def read_reference(ref: Path) -> list:
    """[(root, ep, inner, camera, length)] from the reference dataset's own provenance."""
    meta = ref / "meta"
    prov, eps = meta / "cei_episodes.jsonl", meta / "episodes.jsonl"
    for p in (prov, eps):
        if not p.is_file():
            raise SystemExit(f"FATAL: {p} not found -- is {ref} a LeRobot dataset?")
    lengths = {}
    for line in eps.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            lengths[r["episode_index"]] = int(r["length"])
    out = []
    for line in prov.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cams = r.get("cameras") or ([r["camera"]] if r.get("camera") else [])
        if len(cams) != 1:
            raise SystemExit("FATAL: reference must be exported with --episode_unit camera")
        out.append((r["root"], r["ep"], r["inner"], cams[0], lengths[r["episode_index"]]))
    return out


def intermediate_root(deliverable_root: str) -> str:
    """``data/droid_cei_final`` -> ``data/droid_cei_intermediate``."""
    name = Path(deliverable_root).name
    if not name.endswith("_final"):
        raise SystemExit(f"FATAL: cannot infer the intermediate root from {deliverable_root!r}")
    return str(Path(deliverable_root).parent / (name[: -len("_final")] + "_intermediate"))


def render_one(job: tuple) -> dict:
    (repo, root, ep, inner, cam, length, target, out_root, gpu, limit, out_target) = job
    out_target = out_target or target
    res = {"ep": ep, "cam": cam, "frames": 0, "status": "ok"}
    t0 = time.time()
    try:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        import numpy as np

        from spaces.rendering import render_cei_episode as R
        from spaces.rendering.render_sim import render_episode_frames

        repo = Path(repo)
        inter = repo / intermediate_root(root) / ep / inner
        ext_json = inter / "extrinsic" / cam / "extrinsic.json"
        aligned_npy = inter / "aligned" / target / f"{inner}.qpos.npy"
        aligned_json = inter / "aligned" / target / f"{inner}.json"
        inpaint = inter / "inpainted" / cam / cam / "inpaint_out.mp4"
        src_json = repo / root / target / ep / inner / f"{inner}.json"
        for p in (ext_json, aligned_npy, aligned_json, inpaint, src_json):
            if not p.is_file():
                res["status"] = f"missing input: {p}"
                return res

        dst_dir = Path(out_root) / out_target / ep / inner
        dst_mp4 = dst_dir / f"{cam}.mp4"
        dst_json = dst_dir / f"{inner}.json"
        if dst_mp4.is_file() and dst_json.is_file():
            res["status"] = "skip (exists)"
            return res
        dst_dir.mkdir(parents=True, exist_ok=True)

        ext = json.loads(ext_json.read_text())
        T = np.asarray(ext["T_cam_in_urdf_root"], dtype=float).reshape(4, 4)
        intr = ext["intrinsics"]
        K = np.asarray([[intr["fx"], 0, intr["cx"]],
                        [0, intr["fy"], intr["cy"]], [0, 0, 1]], dtype=float)
        W, H = int(intr["width"]), int(intr["height"])
        qpos = np.load(aligned_npy)
        joints = json.loads(aligned_json.read_text()).get("qpos_joints")

        mjcf = repo / "assets" / target / "mjcf" / f"{target}.xml"
        stage = Path(os.environ.get("SPACES_SIM_STAGE", "/tmp/spaces_sim")) / f"{ep}_{inner}_{cam}"
        view_dir = stage / f"cei_{cam}"
        n = render_episode_frames(mjcf_path=mjcf, T_cam_in_root=T, K=K, width=W, height=H,
                                  qpos=qpos, joint_names=joints, out_dir=view_dir,
                                  limit=limit)
        # relight is OFF for the simulation condition: a sim render should not be
        # photometrically matched to the real robot it replaces, so its own appearance is
        # what reaches the dataset.
        # Write to a private path and rename. The compositor invokes
        # `ffmpeg -y <out_mp4>` directly, so two workers racing on one view -- which
        # happens as soon as more than one job covers overlapping shards -- would have two
        # ffmpeg processes writing the same file and leave a truncated mp4 behind. os.replace
        # is atomic on POSIX, so a reader sees either the old file or a complete new one.
        tmp_mp4 = dst_dir / f".{cam}.{os.getpid()}.mp4"
        R._composite_over_inpainted(
            episode_rel=Path(ep) / inner / f"{inner}.json", camera=cam,
            out_dir=stage, view=f"cei_{cam}", out_mp4=tmp_mp4,
            inpainted_root=inter, inpainted_mp4=inpaint, fps=30,
            mask_source="alpha", mask_threshold=6, mask_hard=False, mask_dilate=0,
            target=target, aligned_npy=aligned_npy, ext_json=ext_json, device="cpu",
            source_mp4=None, mask_root=None, relight=False)
        if not tmp_mp4.is_file():
            res["status"] = "composite produced no mp4"
            return res
        os.replace(tmp_mp4, dst_mp4)
        # the json is the same retargeted trajectory, so share the inode rather than copy:
        # the two datasets then cannot disagree about the actions
        if not dst_json.exists():
            # Atomic, because the two cameras of one trajectory can land in different
            # shards and would otherwise race on this file: link to a private name, then
            # rename over the target, which is atomic on POSIX. A torn json would be far
            # worse than a duplicated link -- it is the episode's ACTIONS.
            tmp = dst_dir / f".{inner}.{os.getpid()}.json"
            try:
                os.link(src_json, tmp)
            except OSError:
                tmp.write_bytes(src_json.read_bytes())
            try:
                os.replace(tmp, dst_json)
            except OSError:
                tmp.unlink(missing_ok=True)
        res["frames"] = n
        res["seconds"] = round(time.time() - t0, 1)
    except Exception as exc:                                          # noqa: BLE001
        res["status"] = f"{type(exc).__name__}: {exc}"
        res["traceback"] = traceback.format_exc(limit=4)
    finally:
        try:
            import shutil

            shutil.rmtree(stage, ignore_errors=True)
        except Exception:                                             # noqa: BLE001
            pass
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="reference LeRobot dataset to mirror")
    ap.add_argument("--out_root", required=True, help="deliverable root to write")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--target", default="ur7e_xhand",
                    help="the embodiment whose aligned qpos and assets are READ")
    ap.add_argument("--out_target", default=None,
                    help="the target directory WRITTEN, if it differs from --target. The "
                         "simulation deliverables live under ur7e_xhand_sim so their norm "
                         "stats cannot collide with the baseline's, while their inputs are "
                         "still the ur7e_xhand retargeting.")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--workers_per_gpu", type=int, default=2)
    ap.add_argument("--limit_episodes", type=int, default=0)
    ap.add_argument("--limit_frames", type=int, default=0,
                    help="render only the first N frames of each episode (smoke tests)")
    ap.add_argument("--verify", action="store_true",
                    help="check every written mp4 against the reference length and DELETE "
                         "any that disagree, so a later run re-renders them")
    ap.add_argument("--only_indices", type=str, default=None,
                    help="comma-separated episode_index values IN THE REFERENCE's ordering. "
                         "Beware: a dataset exported from a different set of roots has a "
                         "different ordering, so indices are not portable between datasets "
                         "-- use --only_keys when repairing from another dataset's report.")
    ap.add_argument("--only_keys", type=str, default=None,
                    help="'ep|inner|cam' triples, semicolon separated. Portable across "
                         "datasets, unlike episode indices.")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    a = ap.parse_args()

    items = read_reference(Path(a.ref))
    print(f"[sim-render] reference holds {len(items)} (episode, camera) pairs")
    if a.only_keys:
        want = {tuple(k.split("|")) for k in a.only_keys.split(";") if k.strip()}
        items = [it for it in items if (it[1], it[2], it[3]) in want]
        print(f"[sim-render] restricted to {len(items)} of {len(want)} requested key(s)")
    if a.only_indices:
        want = {int(x) for x in a.only_indices.split(",") if x.strip()}
        items = [it for i, it in enumerate(items) if i in want]
        print(f"[sim-render] restricted to {len(items)} requested episode(s)")
    if a.num_shards > 1:
        items = [it for i, it in enumerate(items) if i % a.num_shards == a.shard]
        print(f"[sim-render] shard {a.shard}/{a.num_shards}: {len(items)} pairs")
    if a.limit_episodes:
        items = items[: a.limit_episodes]
        print(f"[sim-render] limited to {len(items)} pairs")

    if a.verify:
        # DECODE, do not just read the header. An earlier version compared
        # cv2's CAP_PROP_FRAME_COUNT against the reference length and passed all 34,345
        # files -- yet norm stats then died on "Could not push packet to decoder: Invalid
        # data found when processing input". That property is read from the container
        # header, so a file whose header is intact but whose packets are damaged looks
        # perfectly fine. ffprobe -count_frames actually walks the stream.
        import subprocess
        from concurrent.futures import ThreadPoolExecutor

        def check(item):
            root, ep, inner, cam, length = item
            f = Path(a.out_root) / (a.out_target or a.target) / ep / inner / f"{cam}.mp4"
            if not f.is_file():
                return ("missing", f, 0, length)
            try:
                out = subprocess.run(
                    ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                     "-show_entries", "stream=nb_read_frames", "-of",
                     "default=nokey=1:noprint_wrappers=1", str(f)],
                    capture_output=True, text=True, timeout=300)
            except subprocess.TimeoutExpired:
                return ("timeout", f, -1, length)
            if out.returncode != 0 or out.stderr.strip():
                return ("undecodable", f, -1, length)
            try:
                n = int((out.stdout or "0").strip())
            except ValueError:
                return ("unreadable", f, -1, length)
            return ("ok" if n == length else "wrong_length", f, n, length)

        counts = Counter()
        removed = 0
        with ThreadPoolExecutor(max_workers=max(8, a.gpus * a.workers_per_gpu)) as pool:
            for i, (verdict, f, n, length) in enumerate(pool.map(check, items), 1):
                counts[verdict] += 1
                if verdict not in ("ok", "missing"):
                    f.unlink(missing_ok=True)
                    removed += 1
                    if removed <= 10:
                        print(f"    removed {f.parent.name}/{f.name}: {verdict} "
                              f"({n} frames, expected {length})", flush=True)
                if i % 2000 == 0:
                    print(f"  verified {i}/{len(items)}  {dict(counts)}", flush=True)
        print(f"[verify] {len(items)} expected: {dict(counts)}; {removed} removed")
        print("VERIFY_DONE")
        return 0

    n_workers = max(1, a.gpus * a.workers_per_gpu)
    jobs = [(a.repo, root, ep, inner, cam, length, a.target, a.out_root,
             i % max(1, a.gpus), a.limit_frames, a.out_target)
            for i, (root, ep, inner, cam, length) in enumerate(items)]
    print(f"[sim-render] {n_workers} worker(s) over {a.gpus} GPU(s)")

    ok = frames = 0
    bad: list[str] = []
    t0 = time.time()
    done = 0
    # A FRESH POOL PER CHUNK, and futures rather than map. One corrupt input is enough to
    # kill a worker -- seen in the wild as "[h264] Error splitting the input into NAL
    # units" -- and a dead worker leaves ProcessPoolExecutor broken, at which point
    # pool.map simply hangs: the previous run stopped producing output for 85 minutes while
    # still reporting itself healthy. Chunking bounds the damage to one chunk, and the
    # BrokenProcessPool handler lets the run continue instead of stalling.
    chunk = max(n_workers * 4, 32)
    for start in range(0, len(jobs), chunk):
        batch = jobs[start:start + chunk]
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = {pool.submit(render_one, j): j for j in batch}
                for fut in as_completed(futures):
                    try:
                        res = fut.result()
                    except Exception as exc:                          # noqa: BLE001
                        j = futures[fut]
                        res = {"ep": j[2], "cam": j[4],
                               "status": f"worker died: {type(exc).__name__}: {exc}",
                               "frames": 0}
                    done += 1
                    if res["status"] in ("ok", "skip (exists)"):
                        ok += 1
                        frames += res["frames"]
                    elif len(bad) < 20:
                        bad.append(f"{res['ep']}/{res['cam']}: {res['status']}")
                    if done % 50 == 0 or done == len(jobs):
                        el = time.time() - t0
                        print(f"  {done}/{len(jobs)} pairs  {ok} ok  {frames} frames  "
                              f"{frames/el if el else 0:.0f} fps  "
                              f"elapsed {el/60:.1f} min", flush=True)
        except BrokenProcessPool as exc:
            done += len(batch)
            msg = f"chunk at {start} lost a pool: {exc}"
            if len(bad) < 20:
                bad.append(msg)
            print(f"  WARNING {msg} -- continuing with a new pool", flush=True)

    print(f"[sim-render] done: {ok}/{len(jobs)} pairs, {frames} frames, "
          f"{(time.time()-t0)/60:.1f} min")
    if bad:
        print(f"[sim-render] FAILURES ({len(jobs)-ok} total, first {len(bad)}):")
        for b in bad:
            print(f"    {b}")
    print("SIM_RENDER_DONE" if ok == len(jobs) else "SIM_RENDER_INCOMPLETE")
    return 0 if ok == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
