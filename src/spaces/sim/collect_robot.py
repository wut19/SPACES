"""Native demonstrations on a dexterous robot in the simulator (no SPACES involved).

A scripted expert drives the robot itself, as spaces.sim.collect does for the Franka: the
same phase machine (spaces.sim.expert.PickPlaceExpert -- minimum-jerk TCP segments, inverse
kinematics at every 15 Hz step, physical grasps), with the gripper opening replaced by a
hand synergy: the scalar grip command interpolates the hand joints between an open and a
closed pose. Only successful episodes are kept. Each is written in the deliverable layout
that scripts/cei_to_lerobot.py exports,

    <out>/<robot>/<ep>/<ep>/{<ep>.json, ext1.mp4, ext2.mp4}

with, per frame, the MEASURED joint state (``qpos``, the robot's own joint order) and the
COMMANDED target sent after that frame (``action``). Episodes are named ``<task>_<seed>``
with the Franka collector's seed ranges, so seed k gives the same object layout as the
Franka demonstration with that seed.

``--layout cei`` writes the same demonstrations as a SPACES SOURCE dataset instead, in
spaces.sim.collect's layout (spaces.sim.recorder: ``<out>/<ep>/<ep>/{<ep>.json, ext1.mp4,
ext2.mp4, _gt/}`` with the exact robot masks and robot-free backgrounds, and
``<out>/<cam>_ext_param/``), for converting them to another robot with spaces.sim.convert
--source <robot>. ``qpos`` is the full joint vector, named by ``qpos_joints``, and
``gripper_position`` the hand's measured closure from its pad gap (Aperture: 0 open .. 1
closed), which is what DROID's gripper_position is for a parallel gripper. The expert, the seeds
and the physics are the same as in the deliverable layout, so seed k is the same
demonstration in both.

    python -m spaces.sim.collect_robot --robot xarm7_dex3-1 --out data/sim_xarm7_native_cei_final \\
        --episodes_per_task 200 --workers 16
    python -m spaces.sim.collect_robot --robot ur7e_xhand --out data/sim_ur7e_native_cei_final \\
        --episodes_per_task 200 --workers 16
    python -m spaces.sim.collect_robot --robot xarm7_dex3-1 --layout cei --out data/sim_xarm7_cei \\
        --episodes_per_task 200 --workers 16
    # CPU check of the expert (physics only: no rendering, nothing written)
    python -m spaces.sim.collect_robot --robot xarm7_dex3-1 --out /tmp/x --episodes_per_task 5 --no_render
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import multiprocessing as mp
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from .collect import (DEFAULT_TASKS, SEED_STRIDE, TASK_INDEX, _read_manifest,  # noqa: E402
                      egl_devices, episode_name, init_render_worker)
from .expert import Phase, PickPlaceExpert, tcp_rotation, yaw_of  # noqa: E402
from .ik import DlsIK  # noqa: E402
from .recorder import EpisodeWriter  # noqa: E402

CAMERAS = ("ext1", "ext2")
# The Franka collector's ready pose: TCP 0.36 m in front of the base, 0.34 m up, pointing
# down (measured on its scene). The closing axis's yaw is per robot, where its wrist is
# comfortable: the xArm7 turned half a turn (its wrist near the middle of its range); the
# UR7e at -75 deg, the yaw whose IK solution is nearest its home posture (1.40 rad; 15 deg
# steps compared).
READY_TCP = (0.3597, 0.0, 0.3399)
READY_YAW = {"xarm7_dex3-1": -2.356 + math.pi, "ur7e_xhand": math.radians(-75.0)}

# Hand synergies: joint -> (open, closed) target. The grip command g in [0, 1] interpolates
# linearly. xarm7_dex3-1: thumb_0 = 0 (the thumb opposes the gap between index and middle);
# the other joints at 0.45 (open: ~97 mm between the thumb and finger pads) and 1.3
# (closed: past contact with a 45 mm cube at ~0.77, so the fingers squeeze; the 1.4 N m
# joint force limit caps the grip) of half their closing range.
_DEX3_HALF = {"thumb_1": -0.5236, "thumb_2": -0.8727, "index_0": 0.7854, "index_1": 0.8727,
              "middle_0": 0.7854, "middle_1": 0.8727}
# ur7e_xhand: the thumb pad against the index + middle pads, ring and little finger curling
# with them. The closed pose is the XHand's median hand pose while holding a cube in the
# SPACES conversion of the Franka demos (whose cube replays all succeed); the open
# pose extends the median pose before the grasp by 30% further from it. The thumb's
# opposition joint is held at 1.25 throughout, so the pads close along one axis (their
# midpoint moves < 10 mm): pad gap 93.5 mm open, 32.4 mm closed, a 45 mm cube met at
# g = 0.80, the 56 mm can at 0.62 (FK on configs/cei/ur7e_xhand/contact_points.json).
_XHAND = {  # joint suffix: (open, closed)
    "thumb_bend_joint": (1.25, 1.25), "thumb_rota_joint1": (0.417, 0.807),
    "thumb_rota_joint2": (0.57, 0.18), "index_bend_joint": (-0.065, 0.116),
    "index_joint1": (0.41, 0.947), "index_joint2": (0.616, 0.548),
    "mid_joint1": (0.452, 0.928), "mid_joint2": (0.734, 0.898),
    "ring_joint1": (0.525, 1.031), "ring_joint2": (0.885, 0.531),
    "pinky_joint1": (0.609, 0.938), "pinky_joint2": (0.869, 0.631),
}
SYNERGIES = {
    "xarm7_dex3-1": {f"dex3_right_hand_{k}_joint": (0.45 * v, 1.3 * v) for k, v in _DEX3_HALF.items()}
    | {"dex3_right_hand_thumb_0_joint": (0.0, 0.0)},
    "ur7e_xhand": {f"xhand_right_hand_{k}": v for k, v in _XHAND.items()},
}
# The pads each synergy closes on each other (thumb links, finger links): what the measured
# closure (Aperture) is the opening between. The XHand's ring and little finger curl along
# but do not hold the object, so they are not part of it.
GRASP_PADS = {
    "xarm7_dex3-1": (["dex3_right_hand_thumb_2_link"],
                     ["dex3_right_hand_index_1_link", "dex3_right_hand_middle_1_link"]),
    "ur7e_xhand": (["xhand_right_hand_thumb_rota_link2"],
                   ["xhand_right_hand_index_rota_link2", "xhand_right_hand_mid_link2"]),
}


def synergy(robot) -> tuple[np.ndarray, np.ndarray]:
    """(open, closed) hand targets in the robot's hand-joint order."""
    if robot.name not in SYNERGIES:
        raise SystemExit(f"FATAL: no hand synergy for {robot.name}; known: {sorted(SYNERGIES)}")
    s = SYNERGIES[robot.name]
    missing = [j for j in robot.hand_joints if j not in s]
    if missing:
        raise SystemExit(f"FATAL: synergy for {robot.name} misses {missing}")
    return (np.array([s[j][0] for j in robot.hand_joints]), np.array([s[j][1] for j in robot.hand_joints]))


class HandPickPlaceExpert(PickPlaceExpert):
    """PickPlaceExpert for a hand: the same phases and grip command, mapped to hand joints."""

    def __init__(self, scene, rng: np.random.Generator, *, speed: float | None = None):
        # PickPlaceExpert.__init__ without its parallel-gripper check (same draws from
        # ``rng``, in the same order).
        self.scene = scene
        self.task = scene.task
        self.rng = rng
        self.hz = scene.control_hz
        self.speed = float(speed) if speed else float(rng.uniform(0.85, 1.2))
        home = np.asarray(scene.robot.home, dtype=float)
        self.ik = DlsIK(scene.model, "tcp", scene.robot.arm_joints, q_ref=home)
        self.q = scene.robot_state()[: len(scene.robot.arm_joints)].copy()
        p, R = scene.tcp_pose()
        self.p_cmd = p
        self.yaw_cmd = yaw_of(R)
        self.g_cmd = 0.0
        self.failure: str | None = None
        self.max_ik_err = 0.0
        from collections import deque

        self.phases = deque()
        self.current = None
        self.t = 0
        self._grasp = None
        self._d_tcp_bottom = None
        self._start_bottom = None
        self.phases.append(Phase("idle", self._secs(rng.uniform(0.2, 0.5), scale=False)))
        self.phases.append(Phase("approach", 0))
        self.open, self.closed = synergy(scene.robot)
        self.grip = 0.0

    def hand(self, g: float) -> np.ndarray:
        return self.open + float(np.clip(g, 0.0, 1.0)) * (self.closed - self.open)

    def act(self) -> np.ndarray | None:
        """Next target (arm joints + hand joints), or None when finished."""
        t = super().act()
        if t is None:
            return None
        self.grip = float(t[-1])
        return np.r_[t[:-1], self.hand(self.grip)]


def synergy_closure(hand: np.ndarray, open_pose: np.ndarray, closed_pose: np.ndarray) -> float:
    """Hand joints projected onto the synergy's open -> closed line, clipped to [0, 1]
    (recorded as ``synergy_closure``, for diagnostics). Not the gripper_position analogue:
    the closed pose lies past contact, so a hand holding a 45 mm cube reads ~0.78 here
    while the Robotiq reads 0.52 -- see Aperture."""
    span = np.asarray(closed_pose, float) - np.asarray(open_pose, float)
    g = (np.asarray(hand, float) - np.asarray(open_pose, float)) @ span / float(span @ span)
    return float(np.clip(g, 0.0, 1.0))


class Aperture:
    """A hand's measured closure from its pad gap: ``1 - gap / gap_open``, clipped to [0, 1],
    where gap is the distance between the centroids of the pads the synergy closes on each
    other (GRASP_PADS, authored contact points) and gap_open is that gap at the open synergy
    pose. The same quantity as DROID's gripper_position for the Robotiq (its measured
    opening, 0 open .. 1 closed): holding the 45 mm cube it reads 0.54 (xArm7-Dex3-1) /
    0.49 (UR7e-XHand) against the Robotiq's 0.52, the 56 mm can 0.44 / 0.38 against 0.39."""

    def __init__(self, scene, open_pose):
        import mujoco

        from spaces.cei.embodiments import contact_points_path

        self.mj, m = mujoco, scene.model
        if scene.robot.name not in GRASP_PADS:
            raise SystemExit(f"FATAL: no grasp pads for {scene.robot.name}; known: {sorted(GRASP_PADS)}")
        cp = json.loads(contact_points_path(scene.robot.name).read_text())
        thumb, fingers = GRASP_PADS[scene.robot.name]
        self.links = {g: [(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ln), np.asarray(cp[ln], float))
                          for ln in links] for g, links in (("thumb", thumb), ("fingers", fingers))}
        self.model, self.d = m, mujoco.MjData(m)
        self.d.qpos[:] = scene.data.qpos
        self.d.qpos[scene.hand_qadr] = open_pose
        mujoco.mj_kinematics(m, self.d)
        self.gap_open = self._gap()

    def _gap(self) -> float:
        d = self.d
        c = {g: np.mean([(P @ d.xmat[b].reshape(3, 3).T + d.xpos[b]).mean(0) for b, P in items], axis=0)
             for g, items in self.links.items()}
        return float(np.linalg.norm(c["thumb"] - c["fingers"]))

    def closure(self, scene) -> float:
        self.d.qpos[:] = scene.data.qpos
        self.mj.mj_kinematics(self.model, self.d)
        return float(np.clip(1.0 - self._gap() / self.gap_open, 0.0, 1.0))


class HandEpisodeWriter(EpisodeWriter):
    """spaces.sim.recorder's CEI source episode for a hand robot: the same videos, exact
    robot masks and robot-free backgrounds, with the full joint vector as ``qpos`` (named
    by ``qpos_joints``, the robot model's joint order) and the measured closure
    (:class:`Aperture`) as ``gripper_position``; per frame also the commanded target
    (``action``), the grip command and the synergy closure."""

    def __init__(self, cei_root: Path, name: str, scene, *, open_pose, closed_pose,
                 write_gt: bool = True):
        super().__init__(cei_root, name, scene, write_gt=write_gt)
        self.master_camera = self.exterior[0]
        self.arm_joints = list(scene.robot.arm_joints)
        self.hand_joints = list(scene.robot.hand_joints)
        self.open_pose, self.closed_pose = np.asarray(open_pose), np.asarray(closed_pose)
        self.aperture = Aperture(scene, open_pose)
        self._grip = None
        self._closure = None

    def add(self, state, target, grip: float | None = None) -> None:
        self._grip = grip
        self._closure = self.aperture.closure(self.scene)
        super().add(state, target)

    def frame_record(self, i, state, target) -> dict:
        n = len(self.arm_joints)
        ts = int(round(i * 1000.0 / self.scene.control_hz))
        fr = {"frame_index": i, "master_timestamp": ts, "action_index": i, "action_timestamp": ts,
              "action_delta_ms": 0,
              "joint_positions": [float(v) for v in state[:n]],
              "hand_positions": [float(v) for v in state[n:]],
              "gripper_position": float(self._closure),
              "synergy_closure": synergy_closure(state[n:], self.open_pose, self.closed_pose),
              "qpos": [float(v) for v in state]}
        if target is not None:
            fr["action"] = [float(v) for v in target]
            fr["grip_command"] = round(float(self._grip), 4)
        return fr

    def layout_fields(self) -> dict:
        n, h = len(self.arm_joints), len(self.hand_joints)
        return {"joint_positions_dim": n, "hand_positions_dim": h, "gripper_position_dim": 1,
                "qpos_dim": n + h, "qpos_joints": self.arm_joints + self.hand_joints,
                "qpos_layout": [f"joint_positions[0:{n}]", f"hand_positions[0:{h}]"],
                "arm_joints": self.arm_joints, "hand_joints": self.hand_joints,
                "gripper_position_source": "measured hand closure 1 - gap / gap_open, gap = distance "
                                           "between the thumb and finger pad centroids, gap_open = "
                                           f"{1000 * self.aperture.gap_open:.1f} mm at the open synergy "
                                           "pose (spaces.sim.collect_robot.Aperture)"}


def ready_home(scene) -> np.ndarray:
    """Arm joints putting the TCP at READY_TCP pointing down (IK from the spec's home)."""
    ik = DlsIK(scene.model, "tcp", scene.robot.arm_joints, q_ref=np.asarray(scene.robot.home))
    q, ep, er = ik.solve(np.asarray(READY_TCP), tcp_rotation(READY_YAW[scene.robot.name]), np.asarray(scene.robot.home),
                         iters=500)
    if ep > 2e-3 or er > 0.01:
        raise SystemExit(f"FATAL: {scene.robot.name} cannot reach the ready pose ({ep * 1e3:.1f} mm, "
                         f"{math.degrees(er):.2f} deg)")
    return q


_SCENES: dict = {}


def _scene(robot: str, task: str):
    """The robot's scene, its home replaced by the ready pose (cached per worker)."""
    from .robots import get_robot
    from .scene import SimScene

    key = (robot, task)
    if key not in _SCENES:
        s = SimScene(get_robot(robot), task, wrist_camera=False)
        s.robot = dataclasses.replace(s.robot, home=tuple(float(v) for v in ready_home(s)))
        _SCENES[key] = s
    return _SCENES[key]


def run_attempt(job: dict) -> dict:
    """One seed: run the expert, record while running, keep the episode only on success."""
    from .recorder import VideoWriter

    t0 = time.time()
    robot, task, seed = job["robot"], job["task"], int(job["seed"])
    name = episode_name(task, seed)
    rec = {"task": task, "seed": seed, "episode": name, "success": False}
    out = Path(job["out"])
    staging = out / ".staging" / name
    writers = {}
    cei = None                                  # HandEpisodeWriter for --layout cei
    try:
        scene = _scene(robot, task)
        rng = scene.reset(seed, home_noise=job["home_noise"])
        n_arm = len(scene.robot.arm_joints)
        expert = HandPickPlaceExpert(scene, rng)
        # the hand starts in the open synergy pose, settled, before the first frame
        scene.set_robot_state(np.r_[scene.robot_state()[:n_arm], expert.open],
                              settle_steps=int(round(0.2 / scene.model.opt.timestep)))
        if job["render"] and job.get("layout") == "cei":
            cei = HandEpisodeWriter(out, name, scene, open_pose=expert.open, closed_pose=expert.closed)
        elif job["render"]:
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
            writers = {c: VideoWriter(staging / f"{c}.mp4", scene.width, scene.height, scene.control_hz)
                       for c in CAMERAS}
        frames = []
        table = 0
        while True:
            state = scene.robot_state()
            target = expert.act()
            if target is None:
                if cei is not None:             # spaces.sim.collect's layout ends on the final state
                    cei.add(state, None)
                break
            if cei is not None:
                cei.add(state, target, grip=expert.grip)
            for c, w in writers.items():
                w.write(scene.render(c))
            frames.append({"frame_index": len(frames), "master_timestamp": round(len(frames) / scene.control_hz, 6),
                           "qpos": [float(v) for v in state], "action": [float(v) for v in target],
                           "arm_positions": [float(v) for v in state[:n_arm]],
                           "hand_positions": [float(v) for v in state[n_arm:]],
                           "grip_command": round(expert.grip, 4)})
            scene.step(target)
            table += int(scene.robot_table_contact())
            if len(frames) > 40 * scene.control_hz:
                expert.failure = "timeout"
                break
        for w in writers.values():
            w.close()
        info = scene.task.success(scene)
        ok = bool(info["success"]) and expert.failure is None
        rec.update(success=ok, frames=len(frames), speed=round(expert.speed, 3),
                   max_ik_err_mm=round(expert.max_ik_err * 1e3, 3), robot_table_contact_steps=table,
                   peak_lift_mm=None,
                   reason=None if ok else (expert.failure or ",".join(k for k, v in info.items() if v is False)))
        sim_meta = {"generator": "spaces.sim.collect_robot", "robot": robot, "task": task, "seed": seed,
                    "prompt": scene.task.prompt, "layout": scene.layout, "home_noise": job["home_noise"],
                    "shadows": False, "control_hz": scene.control_hz,
                    "expert": {"speed": expert.speed, "max_ik_err_mm": rec["max_ik_err_mm"]},
                    "success_info": info}
        if cei is not None:
            if ok:
                cei.finish({**sim_meta, "substeps": scene.substeps,
                            "timestep": float(scene.model.opt.timestep)})
            else:
                cei.abort()
            cei = None
        elif ok and job["render"]:
            joints = [*scene.robot.arm_joints, *scene.robot.hand_joints]
            blob = {"format": "cei_droid_episode", "version": 2, "episode_name": name,
                    "fps": float(scene.control_hz), "num_frames": len(frames), "master_camera": "ext1",
                    "kind": "native_robot_demo", "source_embodiment": robot, "target_embodiment": robot,
                    "qpos_dim": len(joints), "qpos_joints": joints, "arm_joints": list(scene.robot.arm_joints),
                    "hand_joints": list(scene.robot.hand_joints), "frames": frames,
                    "task_instruction": scene.task.prompt,
                    "sim": sim_meta}
            (staging / f"{name}.json").write_text(json.dumps(blob))
            dst = out / robot / name / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(dst, ignore_errors=True)
            os.replace(staging, dst)
    except Exception as exc:                                         # noqa: BLE001
        rec.update(success=False, reason=f"error: {type(exc).__name__}: {exc}")
        if cei is not None:
            cei.abort()
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def _dirs(out: Path, robot: str, layout: str) -> tuple[Path, Path]:
    """(where kept episodes live, where spare successes go) for a layout."""
    if layout == "cei":
        return out, out / "_extra"
    return out / robot, out / "_extra" / robot


def move_extras(out: Path, robot: str, attempts: dict, n: int, tasks, *, layout: str = "final") -> int:
    """Keep the first ``n`` successes per task (by seed) in the dataset (``<out>/<robot>``, or
    ``<out>`` for the CEI layout); move later ones (the collector runs a few spare attempts per
    round) to ``<out>/_extra/...``, and move earlier spares back when a run keeps more."""
    main, extra = _dirs(out, robot, layout)
    moved = 0
    for t in tasks:
        # only successes present here: a root whose episodes were linked from another root has
        # that root's manifest, whose spare successes were not linked
        ok = sorted((r for r in attempts.values() if r["task"] == t and r["success"]
                     and ((main / r["episode"]).is_dir() or (extra / r["episode"]).is_dir())),
                    key=lambda r: r["seed"])
        for r in ok[n:]:
            src = main / r["episode"]
            if src.is_dir():
                dst = extra / r["episode"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.rmtree(dst, ignore_errors=True)
                os.replace(src, dst)
                moved += 1
        for r in ok[:n]:
            src, dst = extra / r["episode"], main / r["episode"]
            if src.is_dir() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
    return moved


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="xarm7_dex3-1", choices=sorted(SYNERGIES))
    ap.add_argument("--out", required=True, help="deliverable root, e.g. data/<name>_cei_final")
    ap.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    ap.add_argument("--episodes_per_task", type=int, default=200, help="successful demonstrations to keep")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--max_attempts_factor", type=float, default=3.0,
                    help="give up on a task after this many attempts per wanted episode")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 4)))
    ap.add_argument("--home_noise", type=float, default=0.03, help="rad of start-pose noise per arm joint")
    ap.add_argument("--no_render", dest="render", action="store_false",
                    help="physics only: run the expert and report, write nothing (CPU check)")
    ap.add_argument("--layout", choices=("final", "cei"), default="final",
                    help="final: deliverables <out>/<robot>/<ep>/<ep> (default); cei: a SPACES source "
                         "dataset <out>/<ep>/<ep> with ground truth, as spaces.sim.collect writes, for "
                         "spaces.sim.convert --source <robot>")
    a = ap.parse_args(argv)

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not a.render:
        manifest = out / "_collect_manifest_norender.jsonl"
    else:
        # the CEI layout uses spaces.sim.collect's manifest name, which a linked copy of the root
        # carries over, so an extended copy resumes after the last seed tried
        manifest = out / ("_sim_manifest.jsonl" if a.layout == "cei" else "_collect_manifest.jsonl")
    if a.render and a.layout == "cei":
        from .recorder import write_shared_extrinsics
        from .robots import get_robot
        from .scene import SimScene

        probe = SimScene(get_robot(a.robot), a.tasks[0], wrist_camera=False)
        for p in write_shared_extrinsics(out, probe, root_link=probe.robot.root_body):
            print(f"[collect_robot] ground-truth extrinsic -> {p.relative_to(out)}", flush=True)
        del probe
    attempts = _read_manifest(manifest)
    main_dir, extra_dir = _dirs(out, a.robot, a.layout)
    have = Counter(r["task"] for r in attempts.values()
                   if r["success"] and (not a.render or (main_dir / r["episode"] / r["episode"]).is_dir()
                                        or (extra_dir / r["episode"] / r["episode"]).is_dir()))
    next_seed = {}
    for t in a.tasks:
        base = a.seed0 + SEED_STRIDE * TASK_INDEX[t]
        tried = [s for (tt, s) in attempts if tt == t]
        next_seed[t] = max([base - 1, *tried]) + 1
        print(f"[collect_robot] {a.robot} {t}: {have[t]} episode(s) present, next seed {next_seed[t]}", flush=True)
    budget = {t: int(math.ceil(a.episodes_per_task * a.max_attempts_factor)) for t in a.tasks}
    used = Counter(r["task"] for r in attempts.values())
    common = {"out": str(out), "robot": a.robot, "home_noise": a.home_noise,
              "render": a.render, "layout": a.layout}
    t_start = time.time()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx, initializer=init_render_worker,
                             initargs=(ctx.Value("i", 0), egl_devices())) as pool, manifest.open("a") as mf:
        while True:
            jobs = []
            for t in a.tasks:
                k = min(max(0, a.episodes_per_task - have[t]), budget[t] - used[t])
                if k <= 0:
                    continue
                k = min(budget[t] - used[t], k + max(1, k // 10))
                for _ in range(k):
                    jobs.append({**common, "task": t, "seed": next_seed[t]})
                    next_seed[t] += 1
                    used[t] += 1
            if not jobs:
                break
            for r in pool.map(run_attempt, jobs, chunksize=1):
                mf.write(json.dumps(r) + "\n")
                mf.flush()
                attempts[(r["task"], r["seed"])] = r
                if r["success"]:
                    have[r["task"]] += 1
                n = sum(1 for x in attempts.values() if x["task"] == r["task"])
                if not r["success"] or n % 25 == 0:
                    print(f"[collect_robot] {r['episode']} {'OK ' if r['success'] else 'no '} {r.get('reason') or ''} "
                          f"({have[r['task']]}/{a.episodes_per_task} kept, {n} tried) {r['seconds']}s", flush=True)
    summary = {"robot": a.robot, "rendered": a.render, "layout": a.layout,
               "minutes": round((time.time() - t_start) / 60, 1), "per_task": {}}
    if a.render:
        summary["extra_moved"] = move_extras(out, a.robot, attempts, a.episodes_per_task, a.tasks,
                                             layout=a.layout)
    for t in a.tasks:
        rs = [r for r in attempts.values() if r["task"] == t]
        reasons = Counter(r["reason"] for r in rs if not r["success"])
        summary["per_task"][t] = {"tried": len(rs), "success": sum(r["success"] for r in rs),
                                  "kept": min(have[t], a.episodes_per_task), "failures": dict(reasons.most_common(6))}
    (out / ("_collect_summary.json" if a.render else "_collect_summary_norender.json")).write_text(
        json.dumps(summary, indent=1))
    print(f"[collect_robot] {json.dumps(summary)}", flush=True)
    short = {t: a.episodes_per_task - v["kept"] for t, v in summary["per_task"].items() if v["kept"] < a.episodes_per_task}
    if short:
        print(f"[collect_robot] SHORT: {short} (attempt budget {a.max_attempts_factor}x per wanted episode)")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
