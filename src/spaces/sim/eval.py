"""Closed-loop evaluation on the simulated target robot (ur7e_xhand by default).

``--mode replay``
    Drives every retargeted trajectory of a converted dataset through the physics, from
    its source episode's own layout (the seed in ``sim``), and scores the task. It asks
    whether what SPACES delivers is physically executable on the target: the ceiling for
    any policy trained on it.

``--mode policy``
    Runs a trained policy closed-loop on layouts no demonstration used (seeds from
    ``EVAL_SEED0`` up), each starting from a start pose taken from the training data, so
    the first observation is in distribution. The policy sees one exterior camera, the
    18-d joint state and the task prompt, and returns a chunk of absolute joint targets;
    the first ``--replan`` of them are executed at the control rate before it is queried
    again.

    python -m spaces.sim.eval --mode replay --final_root data/sim_franka_cei_final \\
        --out data/sim_eval/replay
    python -m spaces.sim.eval --mode policy --final_root data/sim_franka_cei_final \\
        --policy openpi:spaces_pi05_simpp_ur7e_xhand_absq:<checkpoint step dir> \\
        --camera ext1 --episodes_per_task 50 --out data/sim_eval/policy_ext1
    ... --policy ws://HOST:PORT        # an openpi policy server (scripts/serve_policy.py)

States and actions are exchanged in the dataset's joint order (``qpos_joints`` of the
aligned episodes) and mapped by joint NAME to the simulator's, never by position.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from .collect import (DEFAULT_TASKS, SEED_STRIDE, TASK_INDEX, egl_devices,  # noqa: E402
                      init_render_worker)

EVAL_SEED0 = 5_000_000


def eval_seed(task: str, k: int) -> int:
    return EVAL_SEED0 + SEED_STRIDE * TASK_INDEX[task] + int(k)


# ── data ─────────────────────────────────────────────────────────────────────
def load_deliverables(final_root: Path, target: str, any_scene: bool = False) -> list[dict]:
    """The aligned episodes of ``<final_root>/<target>``: joint order, trajectory, sim meta. ``any_scene``:
    accept episodes recorded in the other scene variant (the floor scene keeps every coordinate of the
    table scene, so a trajectory made for one replays in the other)."""
    out = []
    base = Path(final_root) / target
    for j in sorted(base.glob("*/*/*.json")):
        if j.stem != j.parent.name:
            continue
        blob = json.loads(j.read_text())
        sim = blob.get("sim") or {}
        if "task" in sim and not any_scene:
            from .scene import check_scene

            check_scene(sim)
        if "seed" not in sim or "task" not in sim:
            continue
        q = np.asarray([f["qpos"] for f in blob["frames"]], dtype=float)
        joints = list(blob["qpos_joints"])
        joints, q = gripper_state(target, joints, q)
        out.append({"name": j.stem, "joints": joints, "qpos": q,
                    "task": sim["task"], "seed": int(sim["seed"]), "fps": float(blob.get("fps", 15))})
    return out


def gripper_state(target: str, joints: list[str], q: np.ndarray) -> tuple[list[str], np.ndarray]:
    """A retargeted trajectory in the simulated robot's own state (what SimScene.robot_state
    reports and a policy for it reads and commands):

    * a parallel-gripper robot: the trajectory names the Robotiq's linkage joints (the SPACES
      model of the 2F-85); the state is the arm plus one measured opening. Converted by the
      left driver angle, as SimScene.robot_state measures the opening (align_dataset leaves
      the linkage on the gripper's closing motion).
    * a hand with coupled joints (h1_2_inspire): the trajectory names every finger joint
      (the SPACES model treats them as free; align_dataset puts the followers back on the
      couplings); the state is the arm plus the actuated hand joints, the followers dropped.

    Anything else is returned unchanged."""
    from .robots import get_robot, opening_from_driver

    robot = get_robot(target)
    if not robot.is_gripper:
        want = list(robot.state_joints)
        if len(joints) > len(want) and all(n in joints for n in want):
            return want, np.asarray(q)[:, [joints.index(n) for n in want]]
        return joints, q
    if "gripper_position" in joints or "left_driver_joint" not in joints:
        return joints, q
    arm = [joints.index(n) for n in robot.arm_joints]
    drv = joints.index("left_driver_joint")
    opening = np.array([opening_from_driver(float(a)) for a in q[:, drv]])
    return [*robot.arm_joints, "gripper_position"], np.c_[q[:, arm], opening]


class JointMap:
    """Dataset joint order <-> simulator state order, by name."""

    def __init__(self, data_joints: list[str], scene_joints: tuple[str, ...]):
        missing = [n for n in scene_joints if n not in data_joints]
        if missing or len(data_joints) != len(scene_joints):
            raise ValueError(f"joint sets differ: simulator {list(scene_joints)} vs data "
                             f"{data_joints} (missing in data: {missing})")
        self.to_scene_idx = np.array([data_joints.index(n) for n in scene_joints])
        self.to_data_idx = np.argsort(self.to_scene_idx)

    def to_scene(self, q_data: np.ndarray) -> np.ndarray:
        return np.asarray(q_data, dtype=float)[..., self.to_scene_idx]

    def to_data(self, q_scene: np.ndarray) -> np.ndarray:
        return np.asarray(q_scene, dtype=float)[..., self.to_data_idx]


_SCENES: dict = {}


def _scene(target: str, task: str):
    from .scene import SimScene

    key = (target, task)
    if key not in _SCENES:
        _SCENES[key] = SimScene(target, task, wrist_camera=False)
    return _SCENES[key]


def _video(path: Path, scene, camera: str):
    from .recorder import VideoWriter

    return VideoWriter(path, scene.width, scene.height, scene.control_hz)


# ── replay ───────────────────────────────────────────────────────────────────
def replay_one(job: dict) -> dict:
    """One retargeted trajectory, open loop, from its own layout."""
    ep = job["episode"]
    res = {"episode": ep["name"], "task": ep["task"], "seed": ep["seed"], "success": False}
    t0 = time.time()
    film = None
    try:
        scene = _scene(job["target"], ep["task"])
        jm = JointMap(ep["joints"], scene.robot.state_joints)
        if abs(ep["fps"] - scene.control_hz) > 1e-6:
            raise ValueError(f"trajectory at {ep['fps']} fps, control loop at "
                             f"{scene.control_hz} Hz: replay would run at the wrong speed")
        q = jm.to_scene(ep["qpos"])
        scene.reset(ep["seed"], init_state=q[0])
        vw = _video(Path(job["video"]), scene, job["camera"]) if job.get("video") else None
        fj = job.get("film")
        if fj:
            film = HDFilm(scene, {c: Path(fj["dir"]) / f"replay_{ep['name']}_{c}.mp4" for c in fj["cameras"]},
                          tuple(fj["size"]), int(fj["fps"]))
            film.frame()
        hook = film.on_substep if film is not None else None
        n_arm = len(scene.robot.arm_joints)
        err_arm, err_hand, first_success = [], [], None
        # Grip diagnostics: how high the picked object got, and for how many steps the
        # robot touched it -- which tells "never grasped" from "grasped, then lost".
        pick = scene.task.pick
        z0 = float(scene.body_pose(pick)[0][2])
        max_lift, contact_steps = 0.0, 0
        hold = int(round(job["hold_s"] * scene.control_hz))
        for t in range(1, len(q) + hold):
            target = q[min(t, len(q) - 1)]
            scene.step(target, on_substep=hook)
            s = scene.robot_state()
            if t < len(q):
                err_arm.append(np.abs(s[:n_arm] - target[:n_arm]).mean())
                err_hand.append(np.abs(s[n_arm:] - target[n_arm:]).mean())
            max_lift = max(max_lift, float(scene.body_pose(pick)[0][2]) - z0)
            contact_steps += int(scene.robot_touches(pick))
            if first_success is None and scene.task.success(scene)["success"]:
                first_success = t
            if vw is not None:
                vw.write(scene.render(job["camera"]))
        if vw is not None:
            vw.close()
        info = scene.task.success(scene)
        if film is not None:
            # a film is kept for a success that is also clean at the end of the hold (Task.clean)
            clean = scene.task.clean(scene)
            film.close()
            res["clean"] = bool(clean["success"])
            if info["success"] and clean["success"]:
                res["hd_videos"] = [str(p) for p in film.paths.values()]
            else:
                film.discard()
            film = None
        res.update(success=bool(info["success"]), success_info=info, frames=len(q),
                   first_success_step=first_success,
                   max_lift_mm=round(1e3 * max_lift, 1), contact_steps=contact_steps,
                   track_err_arm_rad=round(float(np.mean(err_arm)), 4),
                   track_err_hand_rad=round(float(np.mean(err_hand)), 4))
    except Exception as exc:                                         # noqa: BLE001
        import traceback

        if film is not None:
            film.discard()
        res.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(limit=4))
    res["seconds"] = round(time.time() - t0, 1)
    return res


def run_replay(a, eps: list[dict], out: Path) -> list[dict]:
    import multiprocessing as mp

    per_task_videos: dict = {}
    film = None
    if getattr(a, "hd_size", ""):
        w, h = parse_size(a.hd_size)
        film = {"dir": str(out / f"videos_{w}x{h}"), "size": [w, h], "fps": a.hd_fps,
                "cameras": list(a.hd_cameras or [a.camera])}
        print(f"[eval] replay films {w}x{h} of {film['cameras']}, kept for clean successes"
              + (f", the first {a.hd_keep} per task" if a.hd_keep > 0 else ""), flush=True)
    jobs = []
    for ep in eps:
        k = per_task_videos.get(ep["task"], 0)
        video = str(out / "videos" / f"replay_{ep['name']}_{a.camera}.mp4") if k < a.videos else None
        per_task_videos[ep["task"]] = k + 1
        jobs.append({"episode": ep, "target": a.target, "camera": a.camera, "video": video,
                     "hold_s": a.hold_s, "film": film})
    rows = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, a.workers), mp_context=ctx,
                             initializer=init_render_worker,
                             initargs=(ctx.Value("i", 0), egl_devices())) as pool:
        for k, r in enumerate(pool.map(replay_one, jobs, chunksize=1), 1):
            rows.append(r)
            if "error" in r or k % 25 == 0 or k == len(jobs) or film:
                print(f"[eval] replay {k}/{len(jobs)} {r['episode']} "
                      f"{'OK ' if r['success'] else 'no '}{r.get('error', '')}"
                      f"{' [film kept]' if r.get('hd_videos') else ''}", flush=True)
    if film:
        kept: dict = {}
        for r in rows:
            if not r.get("hd_videos"):
                continue
            kept[r["task"]] = kept.get(r["task"], 0) + 1
            if a.hd_keep > 0 and kept[r["task"]] > a.hd_keep:
                for v in r.pop("hd_videos"):
                    Path(v).unlink(missing_ok=True)
            else:
                r["hd_videos"] = [str(Path(v).relative_to(out)) for v in r["hd_videos"]]
    return rows


# ── policies ─────────────────────────────────────────────────────────────────
class OpenpiPolicy:
    """A trained openpi checkpoint, loaded in this process (JAX params or PyTorch)."""

    def __init__(self, config: str, checkpoint: str, *, openpi_src: str = "/opt/openpi/src"):
        try:
            import openpi  # noqa: F401
        except ImportError:
            sys.path.insert(0, openpi_src)
        from openpi.policies import policy_config
        from openpi.training import config as _config

        self._policy = policy_config.create_trained_policy(_config.get_config(config), checkpoint)
        self.name = f"openpi:{config}:{checkpoint}"

    def infer(self, obs: dict) -> np.ndarray:
        return np.asarray(self._policy.infer(obs)["actions"])


class WebsocketPolicy:
    """Client for an openpi policy server; the wire format is openpi_client's msgpack-numpy."""

    def __init__(self, uri: str, *, wait_s: float = 1800.0):
        import msgpack
        import websockets.sync.client

        def pack(o):
            if isinstance(o, np.ndarray):
                return {b"__ndarray__": True, b"data": o.tobytes(), b"dtype": o.dtype.str,
                        b"shape": o.shape}
            if isinstance(o, np.generic):
                return {b"__npgeneric__": True, b"data": o.item(), b"dtype": o.dtype.str}
            return o

        def unpack(o):
            if b"__ndarray__" in o:
                return np.ndarray(buffer=o[b"data"], dtype=np.dtype(o[b"dtype"]), shape=o[b"shape"])
            if b"__npgeneric__" in o:
                return np.dtype(o[b"dtype"]).type(o[b"data"])
            return o

        self._packb = lambda x: msgpack.packb(x, default=pack)
        self._unpackb = lambda b: msgpack.unpackb(b, object_hook=unpack)
        deadline = time.time() + wait_s
        while True:
            try:
                self._ws = websockets.sync.client.connect(uri, compression=None, max_size=None)
                self.metadata = self._unpackb(self._ws.recv())
                break
            except (ConnectionRefusedError, OSError):
                if time.time() > deadline:
                    raise
                time.sleep(5)
        self.name = uri

    def infer(self, obs: dict) -> np.ndarray:
        self._ws.send(self._packb(obs))
        r = self._ws.recv()
        if isinstance(r, str):
            raise RuntimeError(f"policy server error:\n{r}")
        return np.asarray(self._unpackb(r)["actions"])


def make_policy(spec: str):
    if spec.startswith(("ws://", "wss://")):
        return WebsocketPolicy(spec)
    if spec.startswith("openpi:"):
        _, config, ckpt = spec.split(":", 2)
        return OpenpiPolicy(config, ckpt)
    raise SystemExit(f"--policy {spec!r}: expected ws://HOST:PORT or openpi:<config>:<ckpt>")


# ── policy rollouts ──────────────────────────────────────────────────────────
class GraspBoost:
    """Firmer grasps at evaluation time (``--grasp_boost K``).

    Once the policy's commanded closure passes the range where the fingers meet the object,
    the hand targets are pushed further along the closing direction, by up to K of the
    open -> closed span, so the position servos squeeze harder; below that range (approach,
    release) the command is unchanged. Dexterous hands: closure = projection on the synergy
    line of spaces.sim.collect_robot.SYNERGIES (XHand: cube met at 0.80, can at 0.62); the
    boost ramps in from ``on`` to ``full``. A parallel gripper: the commanded
    gripper_position (1 = closed), pushed toward 1 the same way. Only the policy's own
    command is used (no simulator state), so it is the same rule a real robot could apply.
    """

    def __init__(self, target: str, data_joints: list[str], k: float, on: float = 0.55, full: float = 0.75):
        from .collect_robot import SYNERGIES

        self.k, self.on, self.full = float(k), float(on), float(full)
        self.idx, self.open, self.span, self.steps, self.boosted = None, None, None, 0, 0
        syn = SYNERGIES.get(target)
        if syn:
            names = [n for n in syn if n in data_joints]
            self.idx = np.array([data_joints.index(n) for n in names])
            self.open = np.array([syn[n][0] for n in names], dtype=float)
            self.span = np.array([syn[n][1] - syn[n][0] for n in names], dtype=float)
        elif "gripper_position" in data_joints:
            self.idx = np.array([data_joints.index("gripper_position")])
            self.open, self.span = np.zeros(1), np.ones(1)
        if self.idx is None or not len(self.idx):
            raise ValueError(f"--grasp_boost: no hand synergy or gripper_position for {target}")

    def closure(self, q: np.ndarray) -> float:
        return float((q[self.idx] - self.open) @ self.span / float(self.span @ self.span))

    def __call__(self, chunk: np.ndarray) -> np.ndarray:
        out = np.array(chunk, dtype=float, copy=True)
        for row in out:
            self.steps += 1
            w = float(np.clip((self.closure(row) - self.on) / max(1e-6, self.full - self.on), 0.0, 1.0))
            if w > 0:
                self.boosted += 1
                row[self.idx] += self.k * w * self.span
        return out


class FailureTrack:
    """Per-step facts about the pick object for the failure analysis (body poses and robot
    contacts only): when the robot first touches it and first lifts it 2 cm, how far it was
    pushed before that, how upright it stayed, how often it fell back to the table, and
    where it ended relative to the place target."""

    def __init__(self, scene):
        self.s = scene
        self.pick = scene.task.pick
        p, R = scene.body_pose(self.pick)
        self.z0, self.xy0 = float(p[2]), np.asarray(p[:2], dtype=float).copy()
        self.t, self.touch_step, self.lift_step, self.drops, self._up = 0, None, None, 0, False
        self.max_lift, self.push, self.min_up, self.min_tcp = 0.0, 0.0, float(R[2, 2]), None

    def step(self) -> None:
        s = self.s
        self.t += 1
        p, R = s.body_pose(self.pick)
        lift = float(p[2]) - self.z0
        self.max_lift = max(self.max_lift, lift)
        self.min_up = min(self.min_up, float(R[2, 2]))
        if self.touch_step is None and s.robot_touches(self.pick):
            self.touch_step = self.t
        if lift > 0.02:
            if self.lift_step is None:
                self.lift_step = self.t
            self._up = True
        elif self._up and lift < 0.005:
            self._up, self.drops = False, self.drops + 1
        if self.lift_step is None:
            self.push = max(self.push, float(np.linalg.norm(np.asarray(p[:2]) - self.xy0)))
            if s.tcp_site >= 0:
                d = float(np.linalg.norm(s.data.site_xpos[s.tcp_site] - p))
                self.min_tcp = d if self.min_tcp is None else min(self.min_tcp, d)

    def summary(self) -> dict:
        p, _ = self.s.body_pose(self.pick)
        pl = self.s.task.place(self.s)
        mm = lambda x: None if x is None else round(1e3 * float(x), 1)  # noqa: E731
        return {"touch_step": self.touch_step, "lift_step": self.lift_step, "max_lift_mm": mm(self.max_lift),
                "push_before_lift_mm": mm(self.push), "min_tcp_before_lift_mm": mm(self.min_tcp),
                "drops_to_table": self.drops, "min_upright": round(self.min_up, 3),
                "final_dist_to_target_mm": mm(np.linalg.norm(np.asarray(p[:2]) - pl.xy)),
                "final_over_surface_mm": mm(float(p[2]) - pl.surface_z)}


def parse_size(text: str) -> tuple[int, int]:
    """"1920x1440" -> (1920, 1440); even sizes (the videos are yuv420p)."""
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise SystemExit(f"FATAL: size {text!r}, expected WIDTHxHEIGHT, e.g. 1920x1440") from None
    if w <= 0 or h <= 0 or w % 2 or h % 2:
        raise SystemExit(f"FATAL: size {text!r}: width and height must be positive and even")
    return w, h


def film_rate(scene, fps: int) -> tuple[int, int]:
    """(substeps between frames, frames per second) for a film at about ``fps``: a whole
    number of frames per control step that divides the physics substeps (15 Hz control,
    34 substeps: 30 fps = every 17th substep)."""
    per = max(1, min(scene.substeps, int(round(fps / scene.control_hz))))
    while scene.substeps % per:
        per -= 1
    return scene.substeps // per, scene.control_hz * per


class HDFilm:
    """A high-resolution video of one policy episode, beside the policy's own view
    (--hd_size): each camera rendered at ``size`` with the same field of view, with frames
    also between control steps (film_rate). Filming only reads the simulation, so the
    episode is the same with or without it. run_policy keeps it (close) or drops it
    (discard)."""

    def __init__(self, scene, paths: dict, size: tuple[int, int], fps: int):
        from .recorder import VideoWriter

        self.scene, self.size, self.paths = scene, tuple(size), {c: Path(p) for c, p in paths.items()}
        self.every, self.fps = film_rate(scene, fps)
        self.writers = {c: VideoWriter(p, self.size[0], self.size[1], self.fps)
                        for c, p in self.paths.items()}

    def frame(self) -> None:
        for c, w in self.writers.items():
            w.write(self.scene.render(c, size=self.size))

    def on_substep(self, k: int) -> None:
        if k % self.every == 0:
            self.frame()

    def close(self) -> None:
        for w in self.writers.values():
            w.close()

    def discard(self) -> None:
        for w in self.writers.values():
            w.kill()
        for p in self.paths.values():
            p.unlink(missing_ok=True)


def policy_episode(policy, scene, jm: JointMap, *, seed: int, init_state: np.ndarray,
                   camera: str, replan: int, max_steps: int, video: Path | None,
                   boost: GraspBoost | None = None, film: HDFilm | None = None,
                   tail_s: float = 0.0, confirm_s: float = 0.0) -> dict:
    """One closed-loop episode; ends at the first step the task's success check passes.

    After a success (and after the result is taken) the robot can stay where it is a while
    longer (its current joint positions as targets, so a hand that was still closing does
    not close on the object again): ``confirm_s`` > 0 repeats the task's checks at the end of
    that hold, ``held_success`` (the success check: still there, or was the success a passing
    moment, e.g. a cube sliding off the other one) and ``held_clean`` (Task.clean, stricter:
    e.g. the red cube lying flat); with ``film`` the hold lasts at least ``tail_s`` and is
    filmed."""
    scene.reset(seed, init_state=jm.to_scene(init_state))
    vw = _video(video, scene, camera) if video else None
    hook = film.on_substep if film is not None else None
    track = FailureTrack(scene)
    prompt = scene.task.prompt
    steps, queries, t_infer, first_success, last = 0, 0, 0.0, None, None
    try:
        if film is not None:
            film.frame()
        while steps < max_steps and first_success is None:
            img = scene.render(camera)
            obs = {"image": img, "state": jm.to_data(scene.robot_state()).astype(np.float32),
                   "prompt": prompt}
            t0 = time.time()
            chunk = policy.infer(obs)
            t_infer += time.time() - t0
            queries += 1
            todo = chunk[:replan] if boost is None else boost(chunk[:replan])
            for target in jm.to_scene(todo):
                scene.step(target, on_substep=hook)
                last = target
                track.step()
                steps += 1
                if vw is not None:
                    vw.write(scene.render(camera))
                if scene.task.success(scene)["success"]:
                    first_success = steps
                    break
                if steps >= max_steps:
                    break
    finally:
        if vw is not None:
            vw.close()
    info = scene.task.success(scene)
    res = {"success": first_success is not None, "first_success_step": first_success,
           "steps": steps, "queries": queries,
           "infer_ms": round(1e3 * t_infer / max(1, queries), 1), "final_info": info,
           "track": track.summary()}
    hold_s = max(confirm_s, tail_s if film is not None else 0.0)
    if first_success is not None and last is not None and hold_s > 0:
        stay = scene.robot_state()
        for _ in range(int(round(hold_s * scene.control_hz))):
            scene.step(stay, on_substep=hook)
    if confirm_s > 0:
        if first_success is not None:
            held, clean = scene.task.success(scene), scene.task.clean(scene)
            res["held_info"] = clean
        else:
            held = clean = {"success": False}
        res["held_success"], res["held_clean"] = bool(held["success"]), bool(clean["success"])
    return res


def _seed_sampling(seed: int) -> None:
    """Seed the policy's sampling noise (openpi draws its flow-matching noise from numpy /
    torch / jax RNGs), so a repetition with the same --seed draws the same noise."""
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def run_policy(a, eps: list[dict], out: Path) -> list[dict]:
    if not eps:
        raise SystemExit("FATAL: policy mode needs --final_root deliverables for the start "
                         "poses and the dataset's joint order")
    joints = eps[0]["joints"]
    starts = np.stack([e["qpos"][0] for e in eps if e["joints"] == joints])
    perm = np.random.default_rng(a.start_seed).permutation(len(starts))
    policy = make_policy(a.policy)
    _seed_sampling(a.seed)
    print(f"[eval] policy {policy.name}\n[eval] {len(starts)} start pose(s) from the training "
          f"data, camera {a.camera}, replan {a.replan}, eval seed {a.seed}",
          flush=True)
    hd = parse_size(a.hd_size) if getattr(a, "hd_size", "") else None
    hd_cams = list(getattr(a, "hd_cameras", None) or [a.camera])
    if hd is not None:
        print(f"[eval] high-resolution videos {hd[0]}x{hd[1]} of {hd_cams}: up to {a.hd_keep} "
              f"successful episode(s) per task{' (then the task stops)' if a.hd_stop else ''}",
              flush=True)
    rows = []
    for task in a.tasks:
        scene = _scene(a.target, task)
        jm = JointMap(joints, scene.robot.state_joints)
        boost = GraspBoost(a.target, joints, a.grasp_boost) if a.grasp_boost > 0 else None
        max_steps = int(round(a.max_seconds * scene.control_hz))
        kept = 0
        for k in range(a.episodes_per_task):
            # Seed s evaluates layouts s*E .. s*E+E-1 (E = episodes_per_task): disjoint
            # blocks, so repetitions are independent and seed 0 is the original block.
            kg = a.seed * a.episodes_per_task + k
            seed = eval_seed(task, kg)
            start = starts[perm[(TASK_INDEX[task] * a.episodes_per_task + kg) % len(starts)]]
            video = (out / "videos" / f"policy_{task}_{seed}_{a.camera}.mp4") if k < a.videos else None
            film = None
            if hd is not None and kept < a.hd_keep:
                vd = out / f"videos_{hd[0]}x{hd[1]}"
                film = HDFilm(scene, {c: vd / f"policy_{task}_{seed}_{c}.mp4" for c in hd_cams},
                              hd, a.hd_fps)
            t0 = time.time()
            try:
                r = policy_episode(policy, scene, jm, seed=seed, init_state=start,
                                   camera=a.camera, replan=a.replan, max_steps=max_steps,
                                   video=video, boost=boost, film=film,
                                   tail_s=getattr(a, "hd_tail_s", 0.0),
                                   confirm_s=getattr(a, "confirm_s", 0.0))
            except Exception as exc:                                 # noqa: BLE001
                r = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
            if film is not None:
                keep = bool(r["success"]) and (bool(r.get("held_clean"))
                                               if getattr(a, "confirm_s", 0.0) > 0 else True)
                try:
                    film.close()
                except Exception as exc:                             # noqa: BLE001
                    r["hd_error"], keep = f"{type(exc).__name__}: {exc}", False
                if keep:
                    kept += 1
                    r["hd_videos"] = [str(p.relative_to(out)) for p in film.paths.values()]
                else:
                    film.discard()
            r.update(task=task, seed=seed, seconds=round(time.time() - t0, 1))
            rows.append(r)
            ok = sum(x["success"] for x in rows if x["task"] == task)
            print(f"[eval] {task} {k + 1}/{a.episodes_per_task} seed {seed} "
                  f"{'OK ' if r['success'] else 'no '} steps={r.get('steps')} "
                  f"(task so far {ok}/{k + 1}) {r.get('error', '')}"
                  f"{(' held ' + ('yes' if r.get('held_success') else 'NO') + ', clean ' + ('yes' if r.get('held_clean') else 'NO')) if r['success'] and 'held_success' in r else ''}"
                  f"{' [high-resolution video kept]' if r.get('hd_videos') else ''}", flush=True)
            if hd is not None and a.hd_stop and kept >= a.hd_keep:
                print(f"[eval] {task}: {kept} successful high-resolution video(s), done (--hd_stop)",
                      flush=True)
                break
    return rows


def summarize(rows: list[dict], tasks) -> dict:
    by = {}
    for t in tasks:
        rs = [r for r in rows if r["task"] == t]
        if rs:
            n_ok = sum(bool(r["success"]) for r in rs)
            by[t] = {"episodes": len(rs), "success": n_ok, "rate": round(n_ok / len(rs), 3),
                     "errors": sum("error" in r for r in rs)}
            if any("held_success" in r for r in rs):
                n_h = sum(bool(r.get("held_success")) for r in rs)
                n_c = sum(bool(r.get("held_clean")) for r in rs)
                by[t].update(held=n_h, held_rate=round(n_h / len(rs), 3),
                             clean=n_c, clean_rate=round(n_c / len(rs), 3))
    n = sum(v["episodes"] for v in by.values())
    ok = sum(v["success"] for v in by.values())
    out = {"per_task": by, "episodes": n, "success": ok, "rate": round(ok / max(1, n), 3)}
    if any("held" in v for v in by.values()):
        h = sum(v.get("held", 0) for v in by.values())
        c = sum(v.get("clean", 0) for v in by.values())
        out.update(held=h, held_rate=round(h / max(1, n), 3), clean=c, clean_rate=round(c / max(1, n), 3))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("replay", "policy"), required=True)
    ap.add_argument("--final_root", required=True,
                    help="<name>_cei_final from spaces.sim.convert (trajectories, start poses, "
                         "joint order)")
    ap.add_argument("--target", default="ur7e_xhand")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    ap.add_argument("--camera", default="ext1", choices=("ext1", "ext2"))
    ap.add_argument("--videos", type=int, default=3, help="episodes per task to save as mp4")
    ap.add_argument("--limit", type=int, default=0, help="replay: first N deliverables")
    ap.add_argument("--workers", type=int, default=8, help="replay: parallel episodes")
    ap.add_argument("--hold_s", type=float, default=1.0,
                    help="replay: hold the last target this long before scoring")
    ap.add_argument("--policy", default=None, help="ws://HOST:PORT or openpi:<config>:<ckpt>")
    ap.add_argument("--episodes_per_task", type=int, default=50)
    ap.add_argument("--replan", type=int, default=8, help="actions executed per query")
    ap.add_argument("--grasp_boost", type=float, default=0.0,
                    help="firmer grasps: push a closing hand's targets up to this fraction of "
                         "the open -> closed span further closed (0 = the policy's command as is)")
    ap.add_argument("--max_seconds", type=float, default=30.0)
    ap.add_argument("--confirm_s", type=float, default=0.0,
                    help="policy mode: after a success the robot stays where it is this long and "
                         "the task's checks are repeated (held_success, held_clean; 0 = off). The "
                         "success result itself is unchanged; with films, only held clean "
                         "successes are kept")
    ap.add_argument("--episodes", nargs="+", default=None,
                    help="replay mode: only these episodes, in this order")
    ap.add_argument("--any_scene", action="store_true",
                    help="replay mode: also replay episodes recorded in the other scene variant (SPACES_SIM_SCENE; "
                         "the floor scene keeps every coordinate of the table scene)")
    ap.add_argument("--hd_size", default="",
                    help="policy mode: also film each episode at this size (e.g. 1920x1440, the "
                         "same view as 640x480) and keep the films of successful episodes "
                         "under <out>/videos_<size>/ (default: off)")
    ap.add_argument("--hd_cameras", nargs="+", default=None,
                    help="cameras to film (default: the policy's --camera)")
    ap.add_argument("--hd_fps", type=int, default=30,
                    help="film frame rate (frames are also taken between control steps)")
    ap.add_argument("--hd_keep", type=int, default=3,
                    help="successful episodes to film per task (policy mode: filming stops after them; "
                         "replay mode: 0 keeps every clean success)")
    ap.add_argument("--hd_stop", action="store_true",
                    help="end a task once --hd_keep successful episodes are filmed")
    ap.add_argument("--hd_tail_s", type=float, default=1.0,
                    help="a kept film continues this long after success, the robot holding still")
    ap.add_argument("--start_seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0,
                    help="policy mode: evaluation repetition. Seed s uses layouts and start poses "
                         "s*episodes_per_task .. +episodes_per_task-1 (disjoint per seed; 0 = the "
                         "original ones) and seeds the policy's sampling noise")
    a = ap.parse_args(argv)
    if a.mode == "policy" and not a.policy:
        raise SystemExit("FATAL: --mode policy needs --policy")
    if a.hd_size:
        parse_size(a.hd_size)

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    eps = [e for e in load_deliverables(Path(a.final_root).resolve(), a.target, any_scene=a.any_scene)
           if e["task"] in a.tasks]
    if a.episodes:
        by = {e["name"]: e for e in eps}
        missing = [n for n in a.episodes if n not in by]
        if missing:
            print(f"[eval] --episodes not found under {a.final_root}/{a.target}: {missing}", flush=True)
        eps = [by[n] for n in a.episodes if n in by]
    if a.mode == "replay":
        if a.limit:
            eps = eps[: a.limit]
        if not eps:
            raise SystemExit(f"FATAL: no deliverables with sim metadata under "
                             f"{a.final_root}/{a.target}")
        print(f"[eval] replay of {len(eps)} retargeted trajectories on {a.target}", flush=True)
        rows = run_replay(a, eps, out)
    else:
        rows = run_policy(a, eps, out)
    summary = {"mode": a.mode, "target": a.target, "camera": a.camera,
               "grasp_boost": getattr(a, "grasp_boost", 0.0),
               "obj_friction": os.environ.get("SPACES_SIM_OBJ_FRICTION", "") or "default",
               "scene": os.environ.get("SPACES_SIM_SCENE", "table"),
               "final_root": str(Path(a.final_root).resolve()),
               "policy": a.policy, "replan": a.replan if a.mode == "policy" else None,
               "eval_seed0": EVAL_SEED0 if a.mode == "policy" else None,
               "seed": a.seed if a.mode == "policy" else None,
               "confirm_s": a.confirm_s if a.mode == "policy" else None,
               **summarize(rows, a.tasks)}
    summary["any_scene"] = bool(a.any_scene)
    if a.hd_size:
        summary["hd"] = {"size": list(parse_size(a.hd_size)), "cameras": a.hd_cameras or [a.camera],
                         "fps_requested": a.hd_fps, "keep": a.hd_keep, "stop": a.hd_stop,
                         "tail_s": a.hd_tail_s,
                         "films": {t: [v for r in rows if r["task"] == t for v in r.get("hd_videos", [])]
                                   for t in a.tasks}}
    with (out / "episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "traceback"},
                               default=float) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    errs = [r for r in rows if "traceback" in r]
    for r in errs[:3]:
        print(r["traceback"], file=sys.stderr)
    print(f"[eval] {json.dumps(summary)}\n[eval] -> {out / 'summary.json'}", flush=True)
    return 0 if not errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
