"""High-resolution films of recorded demonstrations (``<name>_cei``, e.g. the Franka's scripted demos).

Each episode is replayed exactly: the scene is reset from the episode's own seed and home noise (the layout and
start pose it was collected with), and the commands it recorded (``action_joint_targets`` +
``action_gripper_command`` per frame) are stepped again; MuJoCo is deterministic, so the replay retraces the
recorded motion, which is checked frame by frame against the recorded joint positions. Every camera in
``--cameras`` is filmed at ``--size`` (the same field of view as the 640x480 data views for a 4:3 size) at
``--fps`` (frames also between control steps), with ``--tail_s`` more at the end, the robot holding still.
Needs a renderer (EGL). The scene variant is the episodes' own
(``sim.scene``; SPACES_SIM_SCENE must match).

    python -m spaces.sim.film_demos --cei_root data/sim_floor_cei --out data/sim_floor_films --per_task 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def replay_film(ep_json: Path, out_dir: Path, *, size, cameras, fps: int, tail_s: float) -> dict:
    from .eval import HDFilm
    from .scene import SimScene, check_scene

    blob = json.loads(ep_json.read_text())
    sim = blob["sim"]
    check_scene(sim)
    scene = SimScene(sim["robot"], sim["task"], wrist_camera=False)
    scene.reset(int(sim["seed"]), home_noise=float(sim.get("home_noise", 0.0)))
    name = blob["episode_name"]
    film = HDFilm(scene, {c: out_dir / f"{name}_{c}.mp4" for c in cameras}, size, fps)
    worst = 0.0
    try:
        film.frame()
        last = None
        for fr in blob["frames"]:
            q = scene.robot_state()
            worst = max(worst, float(np.abs(q[:7] - np.asarray(fr["joint_positions"])).max()))
            if "action_joint_targets" not in fr:
                break
            last = np.r_[fr["action_joint_targets"], fr["action_gripper_command"]]
            scene.step(last, on_substep=film.on_substep)
        if last is not None:
            for _ in range(int(round(tail_s * scene.control_hz))):
                scene.step(last, on_substep=film.on_substep)
        info = scene.task.success(scene)
        clean = scene.task.clean(scene)
        film.close()
    except Exception:
        film.discard()
        raise
    finally:
        scene.close()
    return {"episode": name, "task": sim["task"], "seed": int(sim["seed"]), "frames": len(blob["frames"]),
            "max_joint_deviation_rad": round(worst, 6), "success": bool(info["success"]),
            "clean": bool(clean["success"]),
            "films": [f"{name}_{c}.mp4" for c in cameras]}


def main(argv=None) -> int:
    from .eval import parse_size

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cei_root", required=True, help="<name>_cei: one <ep>/<ep>/<ep>.json per demonstration")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=["cube_in_bowl", "stack_cubes", "can_on_plate"])
    ap.add_argument("--per_task", type=int, default=3, help="the first N episodes of each task, by seed")
    ap.add_argument("--episodes", nargs="+", default=None, help="these episodes instead (all tasks), in this order")
    ap.add_argument("--size", default="1920x1440")
    ap.add_argument("--cameras", nargs="+", default=["ext1", "ext2"])
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--tail_s", type=float, default=1.0)
    a = ap.parse_args(argv)
    size = parse_size(a.size)
    root, out = Path(a.cei_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in a.tasks:
        if a.episodes:
            eps = [root / n / n / f"{n}.json" for n in a.episodes if n.startswith(f"{task}_")]
        else:
            eps = sorted(p for p in root.glob(f"{task}_*/*/*.json") if p.stem == p.parent.name)[: a.per_task]
        for j in eps:
            t0 = time.time()
            r = replay_film(j, out / task, size=size, cameras=a.cameras, fps=a.fps, tail_s=a.tail_s)
            r["seconds"] = round(time.time() - t0, 1)
            rows.append(r)
            print(f"[film_demos] {r['episode']}: replay {'success' if r['success'] else 'FAILED'}, "
                  f"largest joint deviation from the recording {r['max_joint_deviation_rad']:.2e} rad, "
                  f"{r['seconds']} s", flush=True)
    summary = {"cei_root": str(root.resolve()), "size": list(size), "cameras": a.cameras, "fps": a.fps,
               "tail_s": a.tail_s, "episodes": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    bad = [r["episode"] for r in rows if not r["success"] or r["max_joint_deviation_rad"] > 1e-3]
    print(f"[film_demos] {len(rows)} episode(s) -> {out}; not reproduced: {bad or 'none'}", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
