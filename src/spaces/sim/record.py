"""Target-robot demonstrations by replay: the sim analogue of data recorded on the real robot.

Each retargeted trajectory (the SPACES aligned/<target> output) is executed open loop on the
simulated target robot in the evaluation scene, exactly as ``spaces.sim.eval --mode replay``
does, and recorded as a demonstration of that robot: the camera's own render at every
control step (no compositing), the MEASURED joint state, and the COMMANDED joint targets.
Only replays that complete the task are kept, as a teleoperator keeps only good demos.

Selection: per task, episodes in seed order after the first ``--skip_first`` (the demos
whose SPACES output is the training set), until ``--per_task`` successes. Successes beyond
that are kept aside under ``<out>/_extra`` (not exported).

Output: deliverables in the CEI final layout, ``<out>/<target>/<ep>/<ep>/{<ep>.json,
<camera>.mp4}``, which ``scripts/cei_to_lerobot.py`` exports. Per frame, ``qpos`` is the
measured state and ``action`` the target commanded after that frame (the next point of
the trajectory), so the policy is trained on the commands the robot executed.

    python -m spaces.sim.record --cei_root data/sim_real_cei --out data/sim_real_cei_final \\
        --per_task 200 --skip_first 200 --workers 16
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from .collect import DEFAULT_TASKS, egl_devices, init_render_worker  # noqa: E402
from .eval import JointMap, _scene, gripper_state  # noqa: E402
from .scene import SCENE, check_scene  # noqa: E402
from .robots import get_robot  # noqa: E402


def candidates(cei: Path, inter: Path, target: str, tasks, skip_first: int) -> dict:
    """{task: [episode record, ...]} in seed order, without the first skip_first per task."""
    from spaces import layout

    out = {t: [] for t in tasks}
    for d in sorted(p for p in cei.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        js = d / d.name / f"{d.name}.json"
        if not js.is_file():
            continue
        blob = json.loads(js.read_text())
        sim = blob.get("sim") or {}
        if sim.get("task") not in out:
            continue
        al = layout.aligned_json(inter, Path(d.name) / d.name, d.name, target)
        out[sim["task"]].append({"name": d.name, "task": sim["task"], "seed": int(sim["seed"]),
                                 "aligned": str(al), "source": str(js),
                                 "prompt": blob.get("task_instruction") or sim.get("prompt"),
                                 "sim": sim, "fps": float(blob.get("fps", 15)),
                                 "has_aligned": al.is_file()})
    for t in out:
        out[t].sort(key=lambda e: e["seed"])
        out[t] = out[t][skip_first:]
    return out


def record_one(job: dict) -> dict:
    """Replay one trajectory; on success write the deliverable. Returns a result row."""
    from .recorder import VideoWriter

    ep = job["episode"]
    res = {"episode": ep["name"], "task": ep["task"], "seed": ep["seed"], "success": False}
    t0 = time.time()
    staging = Path(job["out"]) / ".staging" / ep["name"]
    try:
        al = json.loads(Path(ep["aligned"]).read_text())
        joints = list(al["qpos_joints"])
        q_data = np.asarray([f["qpos"] for f in al["frames"]], dtype=float)
        # the simulated robot's own state: a parallel gripper's 2F-85 linkage -> arm + one
        # opening, a coupled hand's full finger set -> arm + actuated joints (no-op otherwise)
        joints, q_data = gripper_state(job["target"], joints, q_data)
        n_arm = len(get_robot(job["target"]).arm_joints)
        arm_joints = (al.get("arm_joints") if joints == list(al["qpos_joints"])
                      else joints[:n_arm])
        hand_joints = (al.get("hand_joints") if joints == list(al["qpos_joints"])
                       else joints[n_arm:])
        check_scene(ep["sim"])
        scene = _scene(job["target"], ep["task"])
        if abs(ep["fps"] - scene.control_hz) > 1e-6:
            raise ValueError(f"trajectory at {ep['fps']} fps, control loop at {scene.control_hz} Hz")
        jm = JointMap(joints, scene.robot.state_joints)
        q = jm.to_scene(q_data)
        scene.reset(ep["seed"], init_state=q[0])
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        cam = job["camera"]
        vw = VideoWriter(staging / f"{cam}.mp4", scene.width, scene.height, scene.control_hz) \
            if job["render"] else None
        states = []
        for t in range(len(q)):
            if t:
                scene.step(q[t])
            states.append(jm.to_data(scene.robot_state()))
            if vw is not None:
                vw.write(scene.render(cam))
        if vw is not None:
            vw.close()
        for _ in range(int(round(job["hold_s"] * scene.control_hz))):
            scene.step(q[-1])
        info = scene.task.success(scene)
        res.update(success=bool(info["success"]), success_info=info, frames=len(q))
        if not res["success"]:
            return res
        n_arm = len(arm_joints or [])
        frames = []
        for i in range(len(q)):
            frames.append({"frame_index": i, "master_timestamp": round(i / scene.control_hz, 6),
                           "qpos": [float(v) for v in states[i]],
                           "action": [float(v) for v in q_data[min(i + 1, len(q) - 1)]],
                           "arm_positions": [float(v) for v in states[i][:n_arm]],
                           "hand_positions": [float(v) for v in states[i][n_arm:]]})
        blob = {"format": "cei_droid_episode", "version": 2, "episode_name": ep["name"],
                "fps": float(scene.control_hz), "num_frames": len(q), "master_camera": cam,
                "kind": "target_robot_replay", "source_embodiment": job["target"],
                "target_embodiment": job["target"], "qpos_dim": len(joints),
                "qpos_joints": joints, "arm_joints": arm_joints,
                "hand_joints": hand_joints, "frames": frames,
                "task_instruction": ep["prompt"], "sim": {**ep["sim"], "shadows": False, "scene": SCENE},
                "source_episode": ep["source"], "aligned_from": ep["aligned"],
                "replay": {k: res[k] for k in ("success", "success_info", "frames")}}
        (staging / f"{ep['name']}.json").write_text(json.dumps(blob))
        res["staged"] = str(staging)
    except Exception as exc:                                         # noqa: BLE001
        import traceback

        res.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(limit=4))
    finally:
        res["seconds"] = round(time.time() - t0, 1)
        if not res.get("staged"):
            shutil.rmtree(staging, ignore_errors=True)
    return res


def main(argv=None) -> int:
    import multiprocessing as mp

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cei_root", required=True, help="<name>_cei holding the source demos")
    ap.add_argument("--out", required=True, help="output root, e.g. data/<name>_real_cei_final")
    ap.add_argument("--target", default="ur7e_xhand")
    ap.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    ap.add_argument("--per_task", type=int, default=200, help="successful demonstrations to keep")
    ap.add_argument("--skip_first", type=int, default=200,
                    help="per task, leave out the first N demos in seed order (the SPACES training set)")
    ap.add_argument("--camera", default="ext1", choices=("ext1", "ext2"))
    ap.add_argument("--hold_s", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)

    cei = Path(a.cei_root).resolve()
    inter = cei.with_name(cei.name + "_intermediate")
    out = Path(a.out).resolve()
    (out / a.target).mkdir(parents=True, exist_ok=True)
    cands = candidates(cei, inter, a.target, a.tasks, a.skip_first)
    manifest = out / "_record_manifest.jsonl"
    done = {}
    if manifest.is_file():
        for line in manifest.read_text().splitlines():
            r = json.loads(line)
            done[r["episode"]] = r
    jobs = []
    for t, eps in cands.items():
        missing = [e["name"] for e in eps if not e["has_aligned"]]
        if missing:
            raise SystemExit(f"FATAL: {len(missing)} {t} demo(s) have no retargeted trajectory "
                             f"(run convert --stages align first), e.g. {missing[:3]}")
        for e in eps:
            if e["name"] not in done:
                jobs.append({"episode": e, "target": a.target, "camera": a.camera,
                             "hold_s": a.hold_s, "out": str(out), "render": True})
    print(f"[record] candidates after the first {a.skip_first}/task: "
          f"{ {t: len(v) for t, v in cands.items()} }; to replay now: {len(jobs)}", flush=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, a.workers), mp_context=ctx,
                             initializer=init_render_worker,
                             initargs=(ctx.Value("i", 0), egl_devices())) as pool, manifest.open("a") as mf:
        for k, r in enumerate(pool.map(record_one, jobs, chunksize=1), 1):
            done[r["episode"]] = r
            mf.write(json.dumps({x: v for x, v in r.items() if x != "traceback"}, default=float) + "\n")
            mf.flush()
            if "error" in r or k % 25 == 0 or k == len(jobs):
                print(f"[record] {k}/{len(jobs)} {r['episode']} {'OK ' if r['success'] else 'no '}"
                      f"{r.get('error', '')} {r.get('seconds')}s", flush=True)
            if "traceback" in r:
                print(r["traceback"], file=sys.stderr)

    # Keep the first per_task successes in seed order; later successes go to _extra.
    summary = {"per_task": {}, "skip_first": a.skip_first, "camera": a.camera, "target": a.target}
    short = {}
    for t, eps in cands.items():
        ok = [e for e in eps if done.get(e["name"], {}).get("success")]
        keep, extra = ok[: a.per_task], ok[a.per_task:]
        for group, base in ((keep, out / a.target), (extra, out / "_extra" / a.target)):
            for e in group:
                dst = base / e["name"] / e["name"]
                if dst.is_dir():
                    continue
                st = out / ".staging" / e["name"]
                if not st.is_dir():
                    raise SystemExit(f"FATAL: {e['name']} succeeded but its staged recording is gone")
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(st, dst)
        tried = sum(1 for e in eps if e["name"] in done)
        summary["per_task"][t] = {"candidates": len(eps), "replayed": tried, "success": len(ok),
                                  "kept": len(keep), "extra": len(extra),
                                  "errors": sum(1 for e in eps if "error" in done.get(e["name"], {}))}
        if len(keep) < a.per_task:
            short[t] = a.per_task - len(keep)
    summary["short"] = short
    (out / "_record_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[record] {json.dumps(summary)}", flush=True)
    if short:
        print(f"[record] SHORT of {a.per_task}/task: {short} -- collect and align more demos, "
              f"then rerun (replayed episodes are not repeated)", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
