"""Collect scripted Franka + Robotiq pick-and-place demonstrations as CEI episodes.

    python -m spaces.sim.collect --out data/sim_cei --episodes_per_task 200
    python -m spaces.sim.collect --out data/sim_cei --tasks stack_cubes --episodes_per_task 5

Episodes are named ``<task>_<seed>`` and are fully determined by that pair: the seed
fixes the object layout, the start pose noise and the expert's own variation. Only
successful demonstrations are kept; every attempt, kept or not, is logged to
``<out>/_sim_manifest.jsonl``, so a rerun resumes where the last one stopped and never
retries a seed that already failed.

Seeds start at ``--seed0 + 100000 * task_index``. Evaluation draws its layouts from
``spaces.sim.eval.EVAL_SEED0`` (5,000,000) up, which no collection run reaches by default.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

DEFAULT_TASKS = ("cube_in_bowl", "stack_cubes", "can_on_plate")
# Fixed, so a task's seed range never moves when the task list of a run changes.
TASK_INDEX = {t: i for i, t in enumerate(DEFAULT_TASKS)}
SEED_STRIDE = 100_000

_SCENES: dict = {}


def episode_name(task: str, seed: int) -> str:
    return f"{task}_{seed:07d}"


def _scene(task: str):
    from spaces.sim.scene import SimScene

    if task not in _SCENES:
        _SCENES[task] = SimScene("franka_robotiq", task)
    return _SCENES[task]


def init_render_worker(counter, n_devices: int) -> None:
    """Pool initializer: put this worker's EGL context on device ``k % n_devices``.

    MuJoCo picks the EGL device when a process makes its first renderer, so this runs
    before any rendering. Without it every worker renders on device 0, which on Hopper
    nodes (few graphics units per GPU) made rendering the bottleneck.
    """
    if n_devices > 0 and "MUJOCO_EGL_DEVICE_ID" not in os.environ:
        with counter.get_lock():
            k = counter.value
            counter.value += 1
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(k % n_devices)


def egl_devices() -> int:
    """How many EGL devices to spread workers over (``SPACES_SIM_EGL_DEVICES``; 0 = default)."""
    v = os.environ.get("SPACES_SIM_EGL_DEVICES", "")
    return int(v) if v.isdigit() else 0


def run_attempt(job: dict) -> dict:
    """One seed: run the expert, record while running, keep the episode only on success."""
    from spaces.sim.expert import PickPlaceExpert
    from spaces.sim.recorder import EpisodeWriter

    t0 = time.time()
    task, seed = job["task"], int(job["seed"])
    name = episode_name(task, seed)
    rec = {"task": task, "seed": seed, "episode": name, "success": False}
    writer = None
    try:
        scene = _scene(task)
        rng = scene.reset(seed, home_noise=job["home_noise"])
        expert = PickPlaceExpert(scene, rng)
        writer = EpisodeWriter(Path(job["out"]), name, scene, write_gt=job["write_gt"])
        n = 0
        table_contact = 0
        while True:
            state = scene.robot_state()
            target = expert.act()
            if target is None:
                writer.add(state, None)
                break
            writer.add(state, target)
            scene.step(target)
            n += 1
            table_contact += int(scene.robot_table_contact())
            if n > 40 * scene.control_hz:
                expert.failure = "timeout"
                break
        info = scene.task.success(scene)
        ok = bool(info["success"]) and expert.failure is None
        rec.update(success=ok, frames=len(writer.frames), speed=round(expert.speed, 3),
                   max_ik_err_mm=round(expert.max_ik_err * 1e3, 3),
                   robot_table_contact_steps=table_contact,
                   reason=None if ok else (expert.failure or
                                           ",".join(k for k, v in info.items() if v is False)))
        if ok:
            meta = {
                "generator": "spaces.sim.collect",
                "robot": scene.robot.name, "task": task, "seed": seed,
                "prompt": scene.task.prompt, "layout": scene.layout,
                "home_noise": job["home_noise"],
                "shadows": False,                  # the scene casts none (spaces.sim.scene)
                "scene": scene.scene_name,
                "control_hz": scene.control_hz, "substeps": scene.substeps,
                "timestep": float(scene.model.opt.timestep),
                "expert": {"speed": expert.speed, "max_ik_err_mm": rec["max_ik_err_mm"]},
                "success_info": info,
            }
            writer.finish(meta)
        else:
            writer.abort()
    except Exception as exc:                                         # noqa: BLE001
        if writer is not None:
            writer.abort()
        rec.update(success=False, reason=f"error: {type(exc).__name__}: {exc}")
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def _read_manifest(path: Path) -> dict:
    done = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["task"], int(r["seed"]))] = r
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="CEI root to write (e.g. data/sim_cei)")
    ap.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    ap.add_argument("--episodes_per_task", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--max_attempts_factor", type=float, default=3.0,
                    help="give up on a task after this many attempts per wanted episode")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 4)))
    ap.add_argument("--home_noise", type=float, default=0.03,
                    help="std (rad) of the start-pose noise on the arm joints")
    ap.add_argument("--no_gt", dest="write_gt", action="store_false",
                    help="skip the ground-truth robot masks and robot-free backgrounds")
    a = ap.parse_args(argv)

    from spaces.sim.recorder import write_shared_extrinsics
    from spaces.sim.scene import SimScene
    from spaces.sim.tasks import TASKS

    for t in a.tasks:
        if t not in TASKS:
            raise SystemExit(f"unknown task {t!r}; known: {sorted(TASKS)}")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out / ".staging", ignore_errors=True)
    # Camera poses do not depend on the task; one scene writes them for the whole root.
    probe = SimScene("franka_robotiq", a.tasks[0])
    for p in write_shared_extrinsics(out, probe):
        print(f"[collect] ground-truth extrinsic -> {p.relative_to(out)}")
    del probe

    manifest = out / "_sim_manifest.jsonl"
    attempts = _read_manifest(manifest)
    have = Counter(r["task"] for r in attempts.values()
                   if r["success"] and (out / r["episode"] / r["episode"]).is_dir())
    next_seed = {}
    for t in a.tasks:
        base = a.seed0 + SEED_STRIDE * TASK_INDEX[t]
        tried = [s for (tt, s) in attempts if tt == t]
        next_seed[t] = max([base - 1, *tried]) + 1
        print(f"[collect] {t}: {have[t]} episode(s) present, next seed {next_seed[t]}")

    common = {"out": str(out), "home_noise": a.home_noise, "write_gt": a.write_gt}
    budget = {t: int(math.ceil(a.episodes_per_task * a.max_attempts_factor)) for t in a.tasks}
    used = Counter(r["task"] for r in attempts.values())
    t_start = time.time()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx,
                             initializer=init_render_worker,
                             initargs=(ctx.Value("i", 0), egl_devices())) as pool, \
            manifest.open("a") as mf:
        while True:
            jobs = []
            for t in a.tasks:
                need = a.episodes_per_task - have[t]
                left = budget[t] - used[t]
                k = min(max(0, need), left)
                if k <= 0:
                    continue
                # a little headroom so one failure does not cost a whole extra round
                k = min(left, k + max(1, k // 10))
                for _ in range(k):
                    jobs.append({**common, "task": t, "seed": next_seed[t]})
                    next_seed[t] += 1
                    used[t] += 1
            if not jobs:
                break
            for rec in pool.map(run_attempt, jobs):
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
                t = rec["task"]
                if rec["success"]:
                    if have[t] >= a.episodes_per_task:
                        # headroom overshot: keep exactly the requested count
                        shutil.rmtree(out / rec["episode"], ignore_errors=True)
                        continue
                    have[t] += 1
                status = "ok  " if rec["success"] else "FAIL"
                print(f"[collect] {status} {rec['episode']}  frames={rec.get('frames', 0):4d}  "
                      f"{rec['seconds']:5.1f}s  ({have[t]}/{a.episodes_per_task})"
                      + ("" if rec["success"] else f"  reason={rec.get('reason')}"), flush=True)

    attempts = _read_manifest(manifest)
    summary = defaultdict(lambda: {"attempts": 0, "successes": 0})
    for r in attempts.values():
        summary[r["task"]]["attempts"] += 1
        summary[r["task"]]["successes"] += int(bool(r["success"]))
    for t, s in summary.items():
        s["success_rate"] = round(s["successes"] / max(1, s["attempts"]), 3)
        s["kept"] = sum(1 for d in out.glob(f"{t}_*") if d.is_dir())
    (out / "_sim_collect_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[collect] done in {(time.time() - t_start) / 60:.1f} min")
    for t, s in sorted(summary.items()):
        print(f"[collect]   {t:14s} kept {s['kept']:4d}   expert success "
              f"{s['successes']}/{s['attempts']} ({100 * s['success_rate']:.0f}%)")
    short = [t for t in a.tasks if have[t] < a.episodes_per_task]
    if short:
        print(f"[collect] WARNING: short of the target for {short}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
