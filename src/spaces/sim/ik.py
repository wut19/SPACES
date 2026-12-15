"""Damped least-squares inverse kinematics for a site on an arm.

Solved on a private ``MjData`` (kinematics only), so planning never disturbs the
simulation it plans for. A null-space term pulls towards a reference posture, which keeps
a redundant arm (the Panda has 7 joints for a 6-D target) in one elbow configuration
across a whole episode instead of drifting between equivalent solutions.
"""
from __future__ import annotations

import numpy as np


def rotation_error(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """World-frame rotation vector taking ``R_current`` to ``R_target``."""
    import mujoco

    Re = R_target @ R_current.T
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, Re.reshape(-1))
    if q[0] < 0:
        q = -q
    v = q[1:]
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return 2.0 * v
    return v / s * (2.0 * np.arctan2(s, q[0]))


class DlsIK:
    def __init__(self, model, site: str, joints: tuple[str, ...], *,
                 q_ref: np.ndarray | None = None, damping: float = 0.03,
                 null_gain: float = 0.1, limit_margin: float = 0.02):
        import mujoco

        self.mj = mujoco
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        if self.site < 0:
            raise KeyError(f"site {site!r} not in model")
        jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        rng = model.jnt_range[jids]
        self.lo = rng[:, 0] + limit_margin
        self.hi = rng[:, 1] - limit_margin
        self.q_ref = None if q_ref is None else np.asarray(q_ref, dtype=float)
        self.damping = float(damping)
        self.null_gain = float(null_gain)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        d.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.model, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, pos: np.ndarray, R: np.ndarray, q_init: np.ndarray, *,
              iters: int = 100, tol_pos: float = 2e-4, tol_rot: float = 2e-3,
              rot_weight: float = 0.5) -> tuple[np.ndarray, float, float]:
        """(q, position error m, rotation error rad), starting from ``q_init``."""
        mj, m, d = self.mj, self.model, self.data
        q = np.clip(np.asarray(q_init, dtype=float).copy(), self.lo, self.hi)
        n = len(q)
        ep = er = np.inf
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            e_p = pos - d.site_xpos[self.site]
            e_r = rotation_error(R, d.site_xmat[self.site].reshape(3, 3))
            ep, er = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
            if ep < tol_pos and er < tol_rot:
                break
            mj.mj_jacSite(m, d, self._jacp, self._jacr, self.site)
            J = np.vstack([self._jacp[:, self.dadr], rot_weight * self._jacr[:, self.dadr]])
            e = np.r_[e_p, rot_weight * e_r]
            JJt = J @ J.T + (self.damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, e)
            if self.q_ref is not None and self.null_gain > 0:
                J_pinv = J.T @ np.linalg.inv(JJt)
                dq += (np.eye(n) - J_pinv @ J) @ (self.null_gain * (self.q_ref - q))
            # cap the step: a large step from a poor guess overshoots the joint limits
            step = float(np.max(np.abs(dq)))
            if step > 0.2:
                dq *= 0.2 / step
            q = np.clip(q + dq, self.lo, self.hi)
        return q, ep, er
