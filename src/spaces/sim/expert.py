"""Scripted pick-and-place expert for the Franka + Robotiq.

The expert moves the tool-centre point (TCP, between the pads) through a fixed sequence
of phases, each a minimum-jerk segment in Cartesian space, and converts every 15 Hz
waypoint to joint targets with inverse kinematics. The gripper is commanded like DROID's
(an opening in [0, 1]); grasps are physical, so a demonstration only succeeds if the
object really was lifted and placed.

Phases are planned one at a time, when the previous one ends, from the simulator's
CURRENT state: the place height, for instance, uses where the object actually sits in
the closed gripper rather than where it was meant to. Each episode draws its own speed,
approach height, idle time and a few millimetres of grasp/place offset from the episode
generator, so demonstrations vary the way human ones do while staying reproducible from
``(task, seed)``.
"""
from __future__ import annotations

import dataclasses
import math
from collections import deque

import numpy as np

from .ik import DlsIK


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def tcp_rotation(yaw: float) -> np.ndarray:
    """TCP pointing straight down, closing axis (TCP x) at ``yaw`` in the table plane."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def yaw_of(R: np.ndarray) -> float:
    return math.atan2(R[1, 0], R[0, 0])


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


@dataclasses.dataclass
class Phase:
    name: str
    steps: int
    p1: np.ndarray | None = None      # end TCP position (None = hold)
    yaw1: float | None = None         # end yaw (None = keep)
    g1: float | None = None           # end gripper command (None = keep)
    # filled when the phase starts
    p0: np.ndarray | None = None
    yaw0: float = 0.0
    g0: float = 0.0
    k: int = 0


class PickPlaceExpert:
    """Yields one target per control step until the demonstration is over."""

    def __init__(self, scene, rng: np.random.Generator, *, speed: float | None = None):
        if not scene.robot.is_gripper:
            raise ValueError("the scripted expert drives the parallel-gripper robot")
        self.scene = scene
        self.task = scene.task
        self.rng = rng
        self.hz = scene.control_hz
        self.speed = float(speed) if speed else float(rng.uniform(0.85, 1.2))
        home = np.asarray(scene.robot.home, dtype=float)
        self.ik = DlsIK(scene.model, "tcp", scene.robot.arm_joints, q_ref=home)
        state = scene.robot_state()
        self.q = state[:7].copy()
        p, R = scene.tcp_pose()
        self.p_cmd = p
        self.yaw_cmd = yaw_of(R)
        self.g_cmd = 0.0
        self.failure: str | None = None
        self.max_ik_err = 0.0
        self.phases: deque[Phase] = deque()
        self.current: Phase | None = None
        self.t = 0
        self._grasp = None
        self._d_tcp_bottom = None
        self._start_bottom = None
        self.phases.append(Phase("idle", self._secs(rng.uniform(0.2, 0.5), scale=False)))
        self.phases.append(Phase("approach", 0))           # planned when it starts

    # ── helpers ──────────────────────────────────────────────────────────────
    def _secs(self, s: float, *, scale: bool = True) -> int:
        return max(1, int(round(s / (self.speed if scale else 1.0) * self.hz)))

    def _travel_steps(self, a: np.ndarray, b: np.ndarray) -> int:
        dist = float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
        return self._secs(min(max(dist / 0.22, 1.0), 3.5))

    def _solve(self, p: np.ndarray, yaw: float) -> tuple[np.ndarray, float]:
        q, ep, er = self.ik.solve(p, tcp_rotation(yaw), self.q)
        return q, ep + 0.05 * er

    def _choose_yaw(self, yaws, p_grasp: np.ndarray) -> float:
        """The admissible yaw nearest the current one that the arm can actually reach."""
        cands = sorted((self.yaw_cmd + wrap(y - self.yaw_cmd) for y in yaws),
                       key=lambda y: abs(y - self.yaw_cmd))
        best, best_err = cands[0], np.inf
        for y in cands[:4]:
            _, ep, er = self.ik.solve(p_grasp, tcp_rotation(y), self.q, iters=300)
            err = ep + 0.05 * er
            if err < 2e-3:
                return y
            if err < best_err:
                best, best_err = y, err
        return best

    def _pick_bottom(self) -> float:
        pos, _ = self.scene.body_pose(self.task.pick)
        g = self._grasp
        return float(pos[2] - (g.center[2] - g.bottom_z))

    # ── planning, one phase at a time ────────────────────────────────────────
    def _plan(self, ph: Phase) -> None:
        rng = self.rng
        if ph.name == "approach":
            g = self.task.grasp(self.scene)
            self._grasp = g
            self._start_bottom = g.bottom_z
            xy = g.center[:2] + rng.uniform(-0.004, 0.004, 2)
            p_grasp = np.r_[xy, g.tcp_z]
            yaw = self._choose_yaw(g.yaws, p_grasp)
            p_pre = np.r_[xy, g.tcp_z + rng.uniform(0.08, 0.13)]
            ph.p1, ph.yaw1 = p_pre, yaw
            ph.steps = self._travel_steps(self.p_cmd, p_pre)
            self.phases.appendleft(Phase("descend", self._secs(rng.uniform(0.9, 1.2)),
                                         p1=p_grasp))
        elif ph.name == "descend":
            self.phases.appendleft(Phase("grip", self._secs(0.35, scale=False)))
            self.phases.appendleft(Phase("close", self._secs(0.55, scale=False), g1=1.0))
        elif ph.name == "lift":
            place = self.task.place(self.scene)
            d = self.p_cmd[2] - self._grasp.bottom_z
            z = max(self.p_cmd[2] + 0.12, place.surface_z + d + 0.09)
            ph.p1 = np.r_[self.p_cmd[:2], z]
        elif ph.name == "transport":
            if self._pick_bottom() < self._start_bottom + 0.03:
                self.failure = "object not lifted"
                return
            place = self.task.place(self.scene)
            # where the object REALLY sits in the gripper, measured now that it hangs
            self._d_tcp_bottom = float(self.scene.tcp_pose()[0][2] - self._pick_bottom())
            xy = place.xy + rng.uniform(-0.003, 0.003, 2)
            z = max(self.p_cmd[2], place.surface_z + self._d_tcp_bottom + 0.08)
            ph.p1 = np.r_[xy, z]
            ph.steps = self._travel_steps(self.p_cmd, ph.p1)
            self.phases.appendleft(Phase(
                "lower", self._secs(rng.uniform(0.9, 1.2)),
                p1=np.r_[xy, place.surface_z + place.clearance + self._d_tcp_bottom]))
        elif ph.name == "release":
            pass
        elif ph.name == "retreat":
            ph.p1 = self.p_cmd + np.r_[0.0, 0.0, rng.uniform(0.08, 0.12)]

    def _build_tail(self) -> None:
        self.phases.extend([
            Phase("lift", self._secs(1.0)),
            Phase("transport", 0),
            Phase("release", self._secs(0.45, scale=False), g1=0.0),
            Phase("open_hold", self._secs(0.3, scale=False)),
            Phase("retreat", self._secs(0.8)),
            Phase("settle", self._secs(0.6, scale=False)),
        ])

    # ── stepping ─────────────────────────────────────────────────────────────
    @property
    def done(self) -> bool:
        return self.failure is not None or (self.current is None and not self.phases)

    def act(self) -> np.ndarray | None:
        """Next target (7 joints + opening command), or None when finished."""
        while self.current is None or self.current.k >= self.current.steps:
            if not self.phases:
                self.current = None
                return None
            ph = self.phases.popleft()
            ph.p0, ph.yaw0, ph.g0 = self.p_cmd.copy(), self.yaw_cmd, self.g_cmd
            self._plan(ph)
            if self.failure:
                self.current = None
                return None
            if ph.name == "grip":
                self._build_tail()
            self.current = ph
        ph = self.current
        ph.k += 1
        s = min_jerk(ph.k / ph.steps)
        p = ph.p0 if ph.p1 is None else ph.p0 + s * (ph.p1 - ph.p0)
        yaw = ph.yaw0 if ph.yaw1 is None else ph.yaw0 + s * (ph.yaw1 - ph.yaw0)
        g = ph.g0 if ph.g1 is None else ph.g0 + (ph.k / ph.steps) * (ph.g1 - ph.g0)
        if ph.k == ph.steps:
            self.p_cmd = p if ph.p1 is None else ph.p1.copy()
            self.yaw_cmd = yaw if ph.yaw1 is None else ph.yaw1
            self.g_cmd = g if ph.g1 is None else ph.g1
        q, err = self._solve(p, yaw)
        self.max_ik_err = max(self.max_ik_err, err)
        self.q = q
        self.t += 1
        return np.r_[q, g]
