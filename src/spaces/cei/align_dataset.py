"""
Align a whole **CEI-DROID dataset** from a source embodiment to a target one
via per-frame **full-DoF** Cross-Embodiment Interface alignment.

For every frame of every episode, the source qpos is expanded into the source
model's full ctrl vector and passed through
``spaces.cei.cross_embodiment_interface.SequentialCEI.functional_alignment``,
which optimises **all** target DoFs (arm + hand) to match the source's
functional (contact-point) representation. Frames are warm-started along the
trajectory so the target motion is temporally continuous.

Output mirrors the CEI dataset structure — one ``<inner>.json`` +
``aligned/<target>/<inner>.qpos.npy`` per episode.

Run::

    python -m spaces.cei.align_dataset \\
        --in_root data/droid_cei --source franka_robotiq --target franka_leap
    # writes data/droid_cei_intermediate/<ep>/<inner>/aligned/<target>/<inner>.{json,qpos.npy} — the
    # shared episode-first tree that render_cei_episode / trajectory_visualizer read.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from spaces import layout
from spaces.config import apply_config

from .cross_embodiment_interface import SequentialCEI
from .embodiments import (EMBODIMENTS, MJCF_ROOT, embodiment_dir, embodiment_params,
                          load_contact_groups, load_pair_correspondence,
                          pair_correspondence_path)
from .similarities import (directional_chamfer_distance, directional_emd,
                           grouped_directional_chamfer_distance, link_group_indices)

# Robotiq 2F-85 linkage joints, in franka_robotiq chain order after the 7 arm joints.
_GRIPPER_JOINTS = [
    "left_driver_joint", "left_spring_link_joint", "left_follower",
    "right_driver_joint", "right_spring_link_joint", "right_follower_joint",
]
_ASSET_EXTS = {".stl", ".obj", ".msh", ".xml", ".png", ".dae", ".skn", ".txt"}


# ────────────────────────────────────────────────────────────────────
# Source ctrl expansion (CEI-DROID qpos -> source model's full n_dofs)
# ────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _gripper_sim():
    """Cached mujoco model/data for posing the Robotiq linkage."""
    import mujoco

    # Taken from the registry rather than rebuilt by hand: the registry's resolver knows
    # about both asset layouts (assets/<emb>/mjcf/ and the older flat form), and a duplicate
    # hardcoded path here broke alignment outright the moment the tree moved.
    mjcf = Path(str(EMBODIMENTS["franka_robotiq"]["model"]))
    # Load from the file path so MuJoCo resolves <compiler meshdir> against the
    # MJCF's own directory. (Do NOT build an assets dict by globbing the whole
    # robot folder — assets/franka_robotiq/ now holds both the URDF ``meshes/``
    # and the MJCF ``assets/`` meshes, whose basenames collide.)
    m = mujoco.MjModel.from_xml_path(str(mjcf))
    d = mujoco.MjData(m)
    aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "fingers_actuator")
    qadr = {
        j: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)])
        for j in _GRIPPER_JOINTS
    }
    return mujoco, m, d, aid, qadr


def gripper_joint_qpos(openings: np.ndarray, settle_steps: int = 800) -> np.ndarray:
    """Map opening(s) in [0,1] (0=open, 1=closed) to the 6 Robotiq linkage joint
    angles by simulating ``fingers_actuator`` ctrl = opening*255 to equilibrium."""
    mujoco, m, d, aid, qadr = _gripper_sim()
    openings = np.atleast_1d(np.asarray(openings, dtype=np.float64))
    out = np.zeros((len(openings), len(_GRIPPER_JOINTS)), dtype=np.float64)
    for i, o in enumerate(openings):
        mujoco.mj_resetData(m, d)
        d.ctrl[aid] = float(np.clip(o, 0.0, 1.0)) * 255.0
        for _ in range(settle_steps):
            mujoco.mj_step(m, d)
        out[i] = [d.qpos[qadr[j]] for j in _GRIPPER_JOINTS]
    return out


@lru_cache(maxsize=1)
def _gripper_table(n: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """(openings (n,), linkage joint angles (n, 6)): the 2F-85's equilibrium configurations."""
    o = np.linspace(0.0, 1.0, n)
    return o, gripper_joint_qpos(o)


def _pad_gap(linkage: np.ndarray) -> float:
    """Distance between the 2F-85's two pad centroids (configs/cei/franka_robotiq contact
    points on left_follower / right_follower) for one set of six linkage angles. Depends on
    the linkage only (both pads are on the gripper), so the arm is left at zero."""
    mujoco, m, d, _, qadr = _gripper_sim()
    cp = _gripper_pad_points()
    d.qpos[:] = 0
    for j, v in zip(_GRIPPER_JOINTS, linkage):
        d.qpos[qadr[j]] = v
    mujoco.mj_kinematics(m, d)
    c = []
    for link, P in cp.items():
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, link)
        c.append((P @ d.xmat[b].reshape(3, 3).T + d.xpos[b]).mean(axis=0))
    return float(np.linalg.norm(c[0] - c[1]))


@lru_cache(maxsize=1)
def _gripper_pad_points() -> dict:
    from .embodiments import contact_points_path

    cp = json.loads(contact_points_path("franka_robotiq").read_text())
    return {k: np.asarray(cp[k], dtype=np.float64) for k in ("left_follower", "right_follower")}


def project_gripper_linkage(q: np.ndarray, names: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
    """Put a Robotiq TARGET's six linkage joints back on the gripper's closing motion.

    The SPACES kinematic model of the 2F-85 has its six linkage joints as independent DoFs (the
    MJCF's equality constraints that couple them are not part of the chain), so the aligner
    can solve them into configurations the real gripper cannot take: it closes the pads
    partly by tilting them on the followers. Per frame, replace the linkage with the
    equilibrium configuration whose pads are as far apart as the aligner put them (pad
    centroid gap, interpolated on a 101-opening table) -- the quantity the similarity acted
    on. (The nearest configuration in joint space instead left the gripper at most 0.41
    closed on the smoke demos; closed further on the same arm motion, 11 of 15 replays
    grasped.) Returns (q with the linkage projected, the openings in [0, 1]), or None when
    ``names`` has no Robotiq linkage."""
    if not all(j in names for j in _GRIPPER_JOINTS):
        return None
    cols = [names.index(j) for j in _GRIPPER_JOINTS]
    o, tab = _gripper_table()
    gap_tab = np.array([_pad_gap(row) for row in tab])                 # decreasing in o
    if not np.all(np.diff(gap_tab) < 0):
        raise RuntimeError("the 2F-85 pad gap is not monotonic in the opening")
    gap = np.array([_pad_gap(row) for row in np.asarray(q, dtype=np.float64)[:, cols]])
    op = np.interp(gap, gap_tab[::-1], o[::-1])                         # clips at both ends
    out = np.array(q, dtype=np.float32, copy=True)
    out[:, cols] = np.stack([np.interp(op, o, tab[:, j]) for j in range(tab.shape[1])], axis=1)
    return out, op


def _coupled_hand(target: str):
    """For a target whose joint_config declares ``actuated_hand_joints`` (a hand with coupled
    joints, e.g. h1_2_inspire): its compiled MJCF and the joint couplings, as
    ``(model, {driver: [(follower, polycoef), ...]})``; None for every other target."""
    import mujoco

    p = embodiment_dir(target) / "joint_config.json"
    if not p.is_file() or not json.loads(p.read_text()).get("actuated_hand_joints"):
        return None
    from .embodiments import _model_path

    m = mujoco.MjModel.from_xml_path(str(_model_path(target)))
    jname = lambda j: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)             # noqa: E731
    groups: dict = {}
    for e in range(m.neq):
        if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT) and m.eq_active0[e] and m.eq_obj2id[e] >= 0:
            groups.setdefault(jname(m.eq_obj2id[e]), []).append((jname(m.eq_obj1id[e]), m.eq_data[e][:5].copy()))
    return (m, groups) if groups else None


def project_coupled_hand(q: np.ndarray, names: list[str], target: str) -> tuple[np.ndarray, float] | None:
    """Put a coupled hand's follower joints back on the hand's transmission.

    The SPACES kinematic model treats every finger joint as free (the MJCF's joint equality
    couplings are not part of the chain), like the Robotiq linkage, so the aligner can bend a
    finger's proximal and distal joints independently. Per frame and per driver joint (a finger's
    proximal joint, the thumb's pitch), choose the driver value whose coupled pose puts the
    finger's contact points (configs/cei/<target>/contact_points.json, the points the similarity
    acted on) closest to where the aligner put them, and set the followers from the couplings
    (``follower = poly(driver)``). Drivers with no contact points below them keep the aligner's
    value. Returns (projected q, largest contact-point displacement in metres), or None for a
    target without coupled hand joints.
    """
    ch = _coupled_hand(target)
    if ch is None:
        return None
    import mujoco

    from .embodiments import contact_points_path

    m, groups = ch
    d = mujoco.MjData(m)
    jid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in range(m.njnt)}
    cols = {n: names.index(n) for n in names if n in jid}
    cp = json.loads(contact_points_path(target).read_text()) if contact_points_path(target) else {}
    bodies = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): b for b in range(m.nbody)}
    pts = {bodies[k]: np.asarray(v, dtype=np.float64) for k, v in cp.items() if k in bodies}

    def poly(c, x):
        return c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3 + c[4] * x ** 4

    def below(j):                    # bodies whose pose depends on joint j
        b0 = int(m.jnt_bodyid[j])
        return [b for b in range(m.nbody) if b == b0 or _is_desc(m, b, b0)]

    def world_pts(blist):
        return np.concatenate([pts[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in blist]) if blist else None

    plan = []
    for drv, fol in groups.items():
        if drv not in cols or any(f not in cols for f, _ in fol):
            continue
        blist = [b for b in below(jid[drv]) if b in pts]
        if not blist:
            continue
        jd = jid[drv]
        frame = int(m.body_parentid[m.jnt_bodyid[jd]])          # the driver's parent body
        lo, hi = m.jnt_range[jd]
        grid = np.linspace(lo, hi, max(2, int(round((hi - lo) / 0.002)) + 1))
        # contact points in the parent body's frame over the driver's range (followers coupled):
        # independent of every joint above the driver, so tabulated once
        tab = []
        d.qpos[:] = m.qpos0
        for x in grid:
            d.qpos[m.jnt_qposadr[jd]] = x
            for f, c in fol:
                jf = jid[f]
                d.qpos[m.jnt_qposadr[jf]] = np.clip(poly(c, x), *m.jnt_range[jf])
            mujoco.mj_kinematics(m, d)
            R, p = d.xmat[frame].reshape(3, 3), d.xpos[frame]
            tab.append((world_pts(blist) - p) @ R)
        plan.append((drv, fol, blist, frame, grid, np.stack(tab)))
    if not plan:
        return None
    out = np.array(q, dtype=np.float32, copy=True)
    worst = 0.0
    for t in range(len(out)):
        d.qpos[:] = m.qpos0
        for n, c in cols.items():
            d.qpos[m.jnt_qposadr[jid[n]]] = float(out[t, c])
        mujoco.mj_kinematics(m, d)
        for drv, fol, blist, frame, grid, tab in plan:
            R, p = d.xmat[frame].reshape(3, 3), d.xpos[frame]
            now = (world_pts(blist) - p) @ R
            err = np.sqrt(((tab - now[None]) ** 2).sum(-1)).mean(-1)
            k = int(np.argmin(err))
            worst = max(worst, float(np.sqrt(((tab[k] - now) ** 2).sum(-1)).max()))
            out[t, cols[drv]] = grid[k]
            for f, c in fol:
                out[t, cols[f]] = np.clip(poly(c, grid[k]), *m.jnt_range[jid[f]])
    return out, worst


def _is_desc(m, b: int, anc: int) -> bool:
    while b > 0:
        b = int(m.body_parentid[b])
        if b == anc:
            return True
    return False


def _source_ctrl_from_qpos8(source: str, qpos8: np.ndarray) -> np.ndarray:
    """Expand the CEI-DROID (T, 8) qpos into the source model's full (T, n_src_dofs).

    For ``franka_robotiq``: arm passes through, gripper (col 7) is expanded to
    the 6 Robotiq linkage joints via a mujoco actuator sim. Other sources
    aren't wired up here yet — extend this helper when adding new pairs.
    """
    qpos8 = np.atleast_2d(np.asarray(qpos8, dtype=np.float64))
    if source == "franka_robotiq":
        arm = qpos8[:, :7]
        grip6 = gripper_joint_qpos(qpos8[:, 7])
        return np.concatenate([arm, grip6], axis=1).astype(np.float32)
    raise NotImplementedError(
        f"source={source!r} not yet supported by _source_ctrl_from_qpos8. "
        f"Add its qpos-column-order → n_dofs mapping."
    )


def _source_ctrl_from_named(qpos: np.ndarray, joints: list[str],
                            model_joints: list[str]) -> np.ndarray:
    """A source episode that records the robot's FULL joint vector with named columns
    (top-level ``qpos_joints``, e.g. a dexterous hand's own demonstration) instead of
    DROID's 7 arm joints + gripper opening: reorder the columns into the source model's
    joint order. Every model joint must be named; extra columns are an error too, since
    they would mean the episode and the model describe different robots."""
    col = {n: i for i, n in enumerate(joints)}
    missing = [n for n in model_joints if n not in col]
    extra = [n for n in joints if n not in set(model_joints)]
    if missing or extra or len(col) != len(joints):
        raise SystemExit(f"source qpos_joints do not match the source model: missing "
                         f"{missing}, unknown {extra} (or duplicated names)")
    q = np.atleast_2d(np.asarray(qpos, dtype=np.float64))
    return q[:, [col[n] for n in model_joints]].astype(np.float32)


# ────────────────────────────────────────────────────────────────────
# Full per-frame CEI alignment
# ────────────────────────────────────────────────────────────────────

class _ChamferEmdSim:
    """Stateful similarity: directional chamfer + optional Sinkhorn EMD, with
    the EMD's Sinkhorn potentials **warm-started** across successive calls.

    The alignment calls this once per SGD step; between steps the contact
    clouds barely move, so the previous fixed-point log-potentials are a
    near-optimal init for the next solve — cutting the Sinkhorn iterations
    needed from ``emd_iters`` (cold) to ``emd_iters_warm`` (warm). The cached
    potentials are shape-checked inside ``directional_emd``, so a batch-size
    change (e.g. CEM's multi-sample scoring vs SGD's single pose) transparently
    falls back to a cold start."""

    def __init__(self, weight, emd_weight=0.0, emd_dir_weight=0.05,
                 emd_eps=0.01, emd_iters=20, emd_iters_warm=10,
                 src_groups=None, tar_groups=None, group_names=None,
                 src_offset=0.0):
        self.weight = weight
        self.emd_weight = emd_weight
        self.emd_dir_weight = emd_dir_weight
        self.emd_eps = emd_eps
        self.emd_iters = emd_iters
        self.emd_iters_warm = emd_iters_warm
        # Metres to move each SOURCE functional point along its direction before
        # it is compared (see --functional_offset). The directions point out of
        # the contact surface into the grasp, so the target is scored against
        # points inside the held object and closes onto it instead of stopping
        # at the gripper's pad surface.
        self.src_offset = float(src_offset)
        # Optional group-aware matching (see grouped_directional_chamfer_distance).
        self.src_groups = src_groups
        self.tar_groups = tar_groups
        self.group_names = group_names
        self.fixed = False           # True: group k <-> group k, no search (a pair file)
        self._perm = None            # last chosen group bijection, for logging
        self._log_u = None
        self._log_v = None

    @property
    def grouped(self) -> bool:
        return bool(self.src_groups) and bool(self.tar_groups)

    def set_groups(self, src_groups, tar_groups, group_names, fixed: bool = False) -> None:
        """Switch to group-aware matching. Validated here, not at construction,
        because the group indices need the built robot models (the point order of
        the functional representation is the models' link order). ``fixed``: the
        groups correspond in the order given instead of the cheapest bijection."""
        if self.emd_weight > 0:
            raise SystemExit(
                "contact groups are declared for this embodiment pair, but "
                f"--emd_weight is {self.emd_weight}. The Sinkhorn EMD term is still "
                "pooled over all contact points, so it would re-introduce exactly the "
                "cross-group ambiguity the groups exist to remove (a target finger "
                "taking the wrong source pad). Pass --emd_weight 0, or remove the "
                "contact_groups.json of one of the embodiments.")
        self.src_groups, self.tar_groups, self.group_names = src_groups, tar_groups, group_names
        self.fixed = bool(fixed)

    def reset(self):
        self._log_u = None
        self._log_v = None

    def __call__(self, x, y):
        # x is the source cloud, y the target's: [B, N, 6] = (position, direction).
        if self.src_offset:
            x = torch.cat([x[..., :3] + self.src_offset * x[..., 3:], x[..., 3:]], dim=-1)
        if self.grouped:
            cd, self._perm = grouped_directional_chamfer_distance(
                x, y, self.src_groups, self.tar_groups, dir_wts=self.weight,
                return_assignment=True, fixed=self.fixed)
            return cd
        cd = directional_chamfer_distance(x, y, dir_wts=self.weight)
        if self.emd_weight <= 0:
            return cd
        emd, self._log_u, self._log_v = directional_emd(
            x, y, dir_wts=self.emd_dir_weight, eps=self.emd_eps,
            n_iters=self.emd_iters, n_iters_warm=self.emd_iters_warm,
            log_u_init=self._log_u, log_v_init=self._log_v,
            return_potentials=True)
        return cd + self.emd_weight * emd


def _read_hand_joints_config(target: str) -> list[str] | None:
    """Return the user-authored ``hand_joints`` list for a target embodiment
    from ``configs/cei/<target>/joint_config.json``, or ``None`` if the file
    doesn't exist. The file is written by the "Hand tag" mode in
    ``spaces.cei.functional_calibration`` and carries both ``hand_joints`` and
    ``arm_joints`` (the union should cover all movable joints)."""
    p = embodiment_dir(target) / "joint_config.json"
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text())
        names = d.get("hand_joints", [])
        return list(names) if isinstance(names, list) else None
    except Exception:
        return None


def _read_base_joints_config(target: str) -> list[str] | None:
    """The target's mobile-base joints (``base_joints`` in ``configs/cei/<target>/joint_config.json``),
    or ``None``: a robot without the key (every fixed-base robot) is aligned exactly as before."""
    p = embodiment_dir(target) / "joint_config.json"
    if not p.is_file():
        return None
    try:
        names = json.loads(p.read_text()).get("base_joints")
    except Exception:
        return None
    return [str(n) for n in names] if isinstance(names, list) and names else None


def _read_arm_home_config(target: str) -> dict | None:
    """Return the user-authored ``arm_home`` pose for a target embodiment from
    ``configs/cei/<target>/joint_config.json``, as ``{joint_name: value}``, or
    ``None`` if the file or the key is absent.

    This is the ARM's default/ready configuration, used as the init pose for arm
    joints that cannot be seeded from the source (a cross-arm retarget, where no
    source joint shares the name). Without it such an arm starts at its ZERO
    pose, which for a UR-style arm is fully extended and horizontal — the init IK
    then reaches the source's end-effector from that branch and settles in a
    posture with the upper arm slung below the work surface. Seeding a proper
    ready pose puts the solve in the intended branch instead.

    Accepts either a mapping (preferred, order-independent) or a list given in
    the same order as ``arm_joints``."""
    p = embodiment_dir(target) / "joint_config.json"
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text())
        home = d.get("arm_home")
        if isinstance(home, dict):
            return {str(k): float(v) for k, v in home.items()}
        if isinstance(home, list):
            arm = d.get("arm_joints", [])
            if len(arm) != len(home):
                print(f"[align] WARNING ignoring arm_home in {p}: {len(home)} value(s) "
                      f"for {len(arm)} arm_joints — pass a mapping to be unambiguous.")
                return None
            return {str(n): float(v) for n, v in zip(arm, home)}
        return None
    except Exception:
        return None


def _canonical_group_layout(robot, groups: dict) -> dict | None:
    """Each group's contact-point centroid in the robot's canonical EE frame
    (:meth:`MujocoRobotModel.ee_canonical_frame`), at the neutral pose that frame is
    derived at. ``None`` when the robot has no canonical frame."""
    can = robot.ee_canonical_frame()
    if can is None:
        return None
    p_tcp, R_corr = can
    ref = torch.zeros((1, robot.n_dofs), dtype=torch.float, device=robot.device)
    ref = ref.clamp(robot.joints_lower.unsqueeze(0), robot.joints_upper.unsqueeze(0))
    status = robot.chain.forward_kinematics(ref)
    T_ee = status[robot.ee_link].get_matrix()[0]
    out = {}
    for g, links in groups.items():
        pts = []
        for link in links:
            T = status[link].get_matrix()[0]
            cc = robot.mesh[link]["contact_candidates"]                  # link frame
            pts.append((cc @ T[:3, :3].T + T[:3, 3] - T_ee[:3, 3]) @ T_ee[:3, :3])
        out[g] = R_corr.T @ (torch.cat(pts).mean(dim=0) - p_tcp)
    return out


def _fix_roll_from_correspondence(cei, src_groups: dict, tar_groups: dict) -> str:
    """Fix the 180 deg roll the init IK's rotation term otherwise leaves free.

    The canonical spread axis has no preferred sign, which is right for a parallel
    gripper (a 180 deg roll swaps two identical jaws) but not for a hand-to-hand pair:
    the roll decides which side the thumb is on. With a declared correspondence the
    sign follows from it: of the two admissible target frames, take the one in which
    the declared groups sit where their source counterparts sit (the sum over groups
    of the dot products of their canonical (x, y) positions is positive), and turn the
    roll freedom off. Returns a log line."""
    ls = _canonical_group_layout(cei.org_robot, src_groups)
    lt = _canonical_group_layout(cei.tar_robot, tar_groups)
    if ls is None or lt is None:
        return "roll left free (no canonical EE frame on one side)"
    score = float(sum(ls[g][:2] @ lt[g][:2] for g in src_groups))
    if score < 0:
        cei.tar_robot.flip_ee_canonical_roll()
    cei.ee_roll_free = False
    return (f"init roll fixed by the correspondence (group layout agreement "
            f"{1e4 * abs(score):.0f} cm^2; target canonical frame "
            f"{'rolled 180 deg' if score < 0 else 'kept'})")


def align_full_trajectory(source: str, target: str, qpos8: np.ndarray, *,
                          epochs: int = 30, weight: float = 0.05,
                          pen_weight: float = 10.0, joint_weight: float = 1.0,
                          ee_pos_weight: float = 0.0, ee_rot_weight: float = 0.0,
                          emd_weight: float = 3.0,
                          emd_dir_weight: float = 0.05,
                          emd_eps: float = 0.01, emd_iters: int = 20,
                          emd_iters_warm: int = 10,
                          grip_scale_strength: float = 0.2, grip_scale_gain: float = 6.0,
                          functional_offset: float = 0.0,
                          init_epochs: int = 200,
                          init_ee_pos_weight: float = 100.0,
                          init_ee_rot_weight: float = 10.0,
                          contact_groups: bool = True,
                          contact_groups_variant: str | None = None,
                          base_weight: float = 1.0, posture_weight: float = 0.05,
                          source_joints: list[str] | None = None,
                          closedness: np.ndarray | None = None,
                          device: str = "cuda", verbose: bool = False) -> np.ndarray:
    """Per-frame full-DoF CEI alignment of a source trajectory.

    Every source frame is expanded to the source model's full ctrl vector, and
    ``SequentialCEI.functional_alignment`` is run over the whole trajectory
    (warm-started slice-to-slice). ALL target DoFs (arm + hand) are optimised
    to match the source's functional (contact-point) representation.

    ``qpos8`` is DROID's (T, 8) qpos (7 arm joints + gripper opening), or -- when
    ``source_joints`` names its columns -- the source robot's full joint vector
    (a dexterous source's own demonstration). The gripper modulation then needs
    ``closedness`` (T,), the source's measured closure (0 open .. 1 closed), which
    for DROID is ``qpos8[:, 7]`` and is taken from there when not given.

    Two-phase optimisation:

    * **Init phase** (frame 0 only, ``init_epochs`` SGD steps) — heavy
      end-effector pose weights (``init_ee_pos_weight``,
      ``init_ee_rot_weight``) lock the target robot into a valid
      null-space configuration whose ee_link matches source's. Solves the
      "the 7-DoF Panda arm has too much slack to find good pose from
      sim_loss alone" problem at t=0.
    * **Sequential phase** (all T frames, ``epochs`` SGD steps each,
      warm-started slice-to-slice) — normally uses light or zero EE
      weights (``ee_pos_weight``, ``ee_rot_weight``), so ``sim_loss``
      drives fingertip contact matching without dragging the arm.

    Returns ``(q_target, arm_joints_names, hand_joints_names,
    tar_joints_names)`` where ``q_target`` is a ``(T, n_target_dofs)``
    float32 array in canonical ``tar_joints_names`` order, and
    ``arm_joints_names`` / ``hand_joints_names`` describe which cols are
    arm vs. hand according to the target's ``joint_config.json`` (falling
    back to the shared-name heuristic when the file is absent).
    """
    # Similarity: directional chamfer + optional directional EMD (Sinkhorn).
    # Chamfer uses ``weight`` (dir_wts); EMD uses its own ``emd_dir_weight``
    # (see the class docstring / README for why they differ). The EMD's
    # Sinkhorn potentials are warm-started across SGD steps (emd_iters cold ->
    # emd_iters_warm warm) since the clouds change little between steps.
    similarity = _ChamferEmdSim(
        weight=weight, emd_weight=emd_weight, emd_dir_weight=emd_dir_weight,
        emd_eps=emd_eps, emd_iters=emd_iters, emd_iters_warm=emd_iters_warm,
        src_offset=functional_offset)
    if functional_offset:
        print(f"[align] functional offset: source points moved {1000 * functional_offset:+.1f} mm "
              f"along their directions in the similarity", flush=True)
    src_params = embodiment_params(source, n_surface_points=0)
    tar_params = embodiment_params(target, n_surface_points=0)
    cei = SequentialCEI(src_params, tar_params, similarity,
                        pen_wts=pen_weight, joint_wts=joint_weight, device=device)
    if cei.org_robot.n_contact_candidates == 0:
        raise SystemExit(
            f"source '{source}' has no contact points in configs/cei/{source}/"
            f"contact_points.json — CEI alignment needs a functional representation."
        )
    if cei.tar_robot.n_contact_candidates == 0:
        raise SystemExit(
            f"target '{target}' has no contact points in configs/cei/{target}/"
            f"contact_points.json — CEI alignment needs a functional representation."
        )
    # Group-aware matching, when BOTH embodiments declare contact groups. Resolved
    # here rather than in the similarity because it needs the built models: the
    # point order of the functional representation is the models' link order.
    if contact_groups:
        pair = load_pair_correspondence(source, target)
        _sg = load_contact_groups(source, variant=contact_groups_variant)
        _tg = load_contact_groups(target, variant=contact_groups_variant)
        if pair:
            # Group k of the source <-> group k of the target. link_group_indices orders
            # groups by name, identically on both sides since they share the names.
            src_g = {n: s for n, s, _ in pair}
            tar_g = {n: t for n, _, t in pair}
            si, sn = link_group_indices(cei.org_robot, src_g)
            ti, tn = link_group_indices(cei.tar_robot, tar_g)
            assert sn == tn, (sn, tn)
            similarity.set_groups(si, ti, (sn, tn), fixed=True)
            print(f"[align] contact correspondence {pair_correspondence_path(source, target)}: "
                  + "; ".join(f"{n}: {'+'.join(s)} <-> {'+'.join(t)}" for n, s, t in pair)
                  + " -- FIXED, replaces both embodiments' contact_groups.json", flush=True)
            print(f"[align] {_fix_roll_from_correspondence(cei, src_g, tar_g)}", flush=True)
        elif _sg and _tg:
            si, sn = link_group_indices(cei.org_robot, _sg)
            ti, tn = link_group_indices(cei.tar_robot, _tg)
            similarity.set_groups(si, ti, (sn, tn))
            print(f"[align] contact groups: source {{{', '.join(f'{g}:{len(_sg[g])}' for g in sn)}}} "
                  f"<-> target {{{', '.join(f'{g}:{len(_tg[g])}' for g in tn)}}} — matched as a "
                  f"bijection, so a target group can only be scored against ONE source group",
                  flush=True)
        elif _sg or _tg:
            _who = source if _sg else target
            print(f"[align] contact groups declared for {_who} only — pooled matching kept "
                  f"(a bijection needs groups on BOTH sides)", file=sys.stderr)
    use_ee_at_init = init_ee_pos_weight > 0 or init_ee_rot_weight > 0
    use_ee_in_seq  = ee_pos_weight      > 0 or ee_rot_weight      > 0
    if (use_ee_at_init or use_ee_in_seq) and (cei.org_robot.ee_link is None or
                                              cei.tar_robot.ee_link is None):
        raise SystemExit(
            f"EE-pose regularizer requires both source '{source}' and target "
            f"'{target}' to declare ee_link. Got src.ee_link={cei.org_robot.ee_link!r}, "
            f"tar.ee_link={cei.tar_robot.ee_link!r}."
        )
    print(f"[align] seq phase   ({epochs} epochs/slice)  ee_pos={ee_pos_weight:.3g}  "
          f"ee_rot={ee_rot_weight:.3g}  pen={pen_weight:.3g}  joint={joint_weight:.3g}")
    if pen_weight > 0 and cei.tar_robot.n_keypoints < 8:
        print(f"[align] WARNING pen_weight={pen_weight} but target '{target}' only has "
              f"{cei.tar_robot.n_keypoints} penetration keypoints "
              f"(configs/cei/{target}/penetration_points.json). Only pairwise sphere "
              f"overlaps between these spheres are penalised, so unless the spheres "
              f"actually cover the segments that collide (finger middles / palm), the "
              f"self-penetration term will be ~0 regardless of weight. Author more "
              f"spheres via 'python -m spaces.cei.functional_calibration --embodiment "
              f"{target}'.")

    if source_joints is not None:
        src_ctrl_np = _source_ctrl_from_named(qpos8, source_joints,
                                              list(cei.org_robot.joints_names))
    else:
        src_ctrl_np = _source_ctrl_from_qpos8(source, qpos8)      # (T, n_src)
    if src_ctrl_np.shape[1] != cei.org_robot.n_dofs:
        raise SystemExit(
            f"expanded source ctrl width {src_ctrl_np.shape[1]} != source "
            f"'{source}' n_dofs {cei.org_robot.n_dofs}."
        )
    src_ctrl = torch.tensor(src_ctrl_np, dtype=torch.float32, device=device)

    # Default init: for the target ARM (joints that share a name with source),
    # seed at source frame-0. For all OTHER target joints (typically the hand),
    # start at zero clamped to each joint's [lower, upper] range. Zero-init is
    # the natural neutral extended-hand pose for most hand embodiments — mid-
    # limit is a bad default because LEAP-style hand limits are asymmetric
    # (e.g. mcp: [-0.314, +2.230]) and mid-limit produces a half-fisted pose
    # that later chamfer + smoothing rarely un-curl.
    init_tar = torch.clamp(
        torch.zeros_like(cei.tar_robot.joints_lower),
        min=cei.tar_robot.joints_lower,
        max=cei.tar_robot.joints_upper,
    )
    src_names = cei.org_robot.joints_names
    tar_names = cei.tar_robot.joints_names
    src_col = {n: i for i, n in enumerate(src_names)}
    tar_col = {n: i for i, n in enumerate(tar_names)}
    n_tar = cei.tar_robot.n_dofs

    # Hand-vs-arm partition:
    #   * Preferred: read the user-authored ``joint_config.json`` for this
    #     target (produced by spaces.cei.functional_calibration's "Hand tag"
    #     mode). Its ``hand_joints`` list is authoritative — every listed
    #     joint is hand, everything else is arm.
    #   * Fallback: joint-name overlap with source (shared name → arm).
    hand_config = _read_hand_joints_config(target)
    if hand_config is not None:
        hand_col_set = {tar_col[n] for n in hand_config if n in tar_col}
        arm_col_list = [i for i in range(n_tar) if i not in hand_col_set]
        print(f"[align] hand DoFs from {embodiment_dir(target)/'joint_config.json'}: "
              f"{len(hand_col_set)} hand / {len(arm_col_list)} arm (user-declared)")
    else:
        # Shared-name heuristic: target joints whose name is also a source
        # joint are arm; everything else is hand.
        shared_by_name = [ti for ti, n in enumerate(tar_names) if n in src_col]
        arm_col_list = list(shared_by_name)
        hand_col_set = {i for i in range(n_tar) if i not in set(shared_by_name)}
        print(f"[align] hand DoFs from shared-name overlap: "
              f"{len(hand_col_set)} hand / {len(arm_col_list)} arm "
              f"(no {embodiment_dir(target)/'joint_config.json'})")

    # Arm init: start the ARM at its authored ready pose (``arm_home`` in the
    # target's joint_config.json) when one exists. Applied BEFORE the source seed
    # below, so a shared arm still takes the source's recorded values — those are
    # strictly better, being the actual trajectory — and only a cross-arm target,
    # which has nothing to copy, ends up at the ready pose instead of its zero
    # pose. Clamped to the joint limits so a bad authored value cannot start the
    # solve outside them.
    arm_home = _read_arm_home_config(target)
    if arm_home:
        applied = {n: v for n, v in arm_home.items() if n in tar_col}
        unknown = sorted(set(arm_home) - set(applied))
        if applied:
            idx = torch.tensor([tar_col[n] for n in applied], dtype=torch.long, device=device)
            vals = torch.tensor([applied[n] for n in applied], dtype=init_tar.dtype, device=device)
            init_tar[idx] = torch.clamp(vals, cei.tar_robot.joints_lower[idx],
                                        cei.tar_robot.joints_upper[idx])
            print(f"[align] arm home pose: {len(applied)} joint(s) from "
                  f"{embodiment_dir(target)/'joint_config.json'} "
                  f"({[f'{n}={applied[n]:+.2f}' for n in applied]})")
        if unknown:
            print(f"[align] WARNING arm_home names not in target '{target}': {unknown}")

    # Mobile base (the target's joint_config.json declares base_joints): the base DoFs are optimised with
    # the arm, kept inside their joint range, with a velocity penalty (base_weight, against the previous
    # frame's base) and a posture term pulling the other arm joints toward arm_home (posture_weight), so
    # the base takes over the hand's larger motions while the arm stays near its ready posture.
    base_cfg = _read_base_joints_config(target)
    if base_cfg:
        missing = [n for n in base_cfg if n not in tar_col]
        if missing:
            raise SystemExit(f"base_joints {missing} of '{target}' are not joints of its model")
        cei.base_idx = torch.tensor([tar_col[n] for n in base_cfg], dtype=torch.long, device=device)
        cei.base_wts = float(base_weight)
        post = []
        if posture_weight > 0:
            if not arm_home:
                raise SystemExit(f"--posture_weight needs an arm_home in {embodiment_dir(target)/'joint_config.json'}")
            post = [tar_col[n] for n in arm_home if n in tar_col and n not in base_cfg and tar_col[n] in arm_col_list]
            cei.posture_idx = torch.tensor(post, dtype=torch.long, device=device)
            cei.posture_ref = torch.tensor([arm_home[tar_names[i]] for i in post], dtype=torch.float32, device=device)
            cei.posture_wts = float(posture_weight)
        lo, hi = cei.tar_robot.joints_lower[cei.base_idx], cei.tar_robot.joints_upper[cei.base_idx]
        print(f"[align] mobile base {base_cfg}: ranges "
              + ", ".join(f"{n} {float(a):+.3f}..{float(b):+.3f}" for n, a, b in zip(base_cfg, lo, hi))
              + f"; velocity weight {base_weight:g}; posture weight {posture_weight:g} "
              f"({len(post)} arm joint(s) toward arm_home)", flush=True)

    # For init seeding of ARM columns: use source frame-0 values on any arm
    # joint that shares a name with source. Non-shared arm cols keep whatever the
    # step above left them at — the authored ``arm_home`` ready pose if the
    # embodiment declares one, else the zero pose.
    seed_pairs = [(ti, src_col[tar_names[ti]]) for ti in arm_col_list
                  if tar_names[ti] in src_col]
    if seed_pairs:
        seed_tar_idx = torch.tensor([p[0] for p in seed_pairs], dtype=torch.long, device=device)
        seed_src_idx = torch.tensor([p[1] for p in seed_pairs], dtype=torch.long, device=device)
        init_tar[seed_tar_idx] = src_ctrl[0, seed_src_idx]
        print(f"[align] arm seed: {len(seed_pairs)} target arm joint(s) "
              f"({[tar_names[int(i)] for i in seed_tar_idx]}) seeded at source's frame-0")
    if len(seed_pairs) < len(arm_col_list):
        # Say so explicitly, and say what the arm therefore starts from. Without an
        # authored ``arm_home`` an unseeded arm starts at its ZERO pose, which for a
        # UR-style arm is fully extended — the init IK then reaches the source's
        # end-effector from that branch and lands in a posture with the upper arm
        # slung below the work surface. Silence here previously made that look like
        # a modelling problem.
        start = ("their authored arm_home ready pose" if arm_home
                 else "the ZERO pose (no arm_home authored in joint_config.json — "
                      "consider adding one; a zero-pose start can leave the arm in "
                      "an unnatural branch)")
        print(f"[align] arm seed: {len(arm_col_list) - len(seed_pairs)} of "
              f"{len(arm_col_list)} target arm joint(s) NOT seeded — no source "
              f"joint of the same name (cross-arm retarget). They start at "
              f"{start}; the init IK solves from there, which is what "
              f"--init_epochs has to cover.")

    # ─────────────────────────────────────────────────────────────────
    # Phase 1 — Initialization on frame 0 with heavy EE pose weights.
    # Only the ARM (as declared above) is optimised. Hand DoFs stay at
    # their init value (zero for typical hand embodiments) so init pins
    # the null-space arm configuration, not the finger shape.
    # ``sim_wts`` and ``pen_wts`` are temporarily disabled so init
    # reduces to pure inverse kinematics on the arm.
    #
    # Fast path: if the seeded init ALREADY places the target ee_link at
    # source's ee_link pose (which happens whenever the arm is shared and
    # seeded to source values — franka_robotiq -> franka_leap gives an
    # exact 0.000 mm match), the init IK is a no-op, so we skip its 200
    # SGD epochs entirely.
    def _ee_err_at(init_vec, canonical: bool = True):
        """(pos_mm, rot_deg, approach_deg) between source and target EE.

        With ``canonical=True`` (the default, used for the init-IK objective and
        for everything reported) the comparison is on the CANONICAL EE frames —
        tool centre point + approach-aligned axes, derived per embodiment from
        its authored contact points. That is necessary because the raw
        ``ee_link`` body frames of different vendors' hands do not share an axis
        convention, so a raw comparison reports the convention offset rather
        than the physical disagreement: it can read ~0 for a hand that is upside
        down and ~180 for a correctly posed one.

        With ``canonical=False`` the raw ``ee_link`` frames are compared. That is
        only meaningful when both robots' ``ee_link`` is the *same* link (shared
        arm + shared flange, e.g. franka_robotiq -> franka_leap both on
        ``attachment``), where it is an exact identity test — which is precisely
        what the shared-arm fast path below needs, and why it must NOT use the
        canonical frames: two different hands on the same flange have different
        tool centre points, so their canonical origins legitimately differ and
        the identity test would never fire.

        ``approach_deg`` is the angle between the two approach directions alone:
        the interpretable "is the hand pointing the same way" number, free of
        the arbitrary roll about that axis."""
        with torch.no_grad():
            cei.set_org_parameters(src_ctrl[0:1])
            cei.set_tar_parameters(init_vec.unsqueeze(0))
            sm = cei.org_robot.current_status[cei.org_robot.ee_link].get_matrix()[0]
            tm = cei.tar_robot.current_status[cei.tar_robot.ee_link].get_matrix()[0]
            s_pos, s_rot = sm[:3, 3], sm[:3, :3]
            t_pos, t_rot = tm[:3, 3], tm[:3, :3]
            t_alt = None
            if canonical:
                s_can = cei.org_robot.ee_canonical_frame()
                t_can = cei.tar_robot.ee_canonical_frame()
                if s_can is not None:
                    s_pos = s_pos + s_rot @ s_can[0]
                    s_rot = s_rot @ s_can[1]
                if t_can is not None:
                    t_pos = t_pos + t_rot @ t_can[0]
                    if cei.ee_roll_free:
                        t_alt = t_rot @ cei.tar_robot.ee_canonical_roll_symmetry(t_can[1])
                    t_rot = t_rot @ t_can[1]

            def _angle(a, b):
                return float(torch.acos(
                    (((a.T @ b).diagonal().sum() - 1) / 2).clamp(-1, 1)
                ).cpu()) * 180.0 / 3.14159265358979

            pos_mm = float(torch.linalg.norm(s_pos - t_pos).cpu()) * 1000.0
            rot_deg = _angle(s_rot, t_rot)
            if t_alt is not None:   # spread-axis sign is a convention, not an error
                rot_deg = min(rot_deg, _angle(s_rot, t_alt))
            approach_deg = float(torch.acos(
                (s_rot[:, 2] @ t_rot[:, 2]).clamp(-1, 1)
            ).cpu()) * 180.0 / 3.14159265358979
        return pos_mm, rot_deg, approach_deg

    if use_ee_at_init:
        # Shared-arm fast path: raw-frame identity test (see _ee_err_at docstring).
        raw_pos_mm, raw_rot_deg, _ = _ee_err_at(init_tar, canonical=False)
        seed_pos_mm, seed_rot_deg, seed_appr_deg = _ee_err_at(init_tar)
        if raw_pos_mm < 1.0 and raw_rot_deg < 0.5:
            # Seed already matches source ee_link — skip the init IK entirely.
            print(f"[align] init phase SKIPPED — seeded arm already matches source "
                  f"ee_link (pos={raw_pos_mm:.3f} mm, rot={raw_rot_deg:.4f} deg; "
                  f"shared-arm fast path)")
        else:
            print(f"[align] init phase  ({init_epochs} epochs, pure IK on arm — "
                  f"sim/pen off)  ee_pos={init_ee_pos_weight:.3g}  "
                  f"ee_rot={init_ee_rot_weight:.3g}  (seed err pos={seed_pos_mm:.1f} mm, "
                  f"rot={seed_rot_deg:.2f} deg, approach={seed_appr_deg:.1f} deg)")
            if hand_col_set:
                hand_idx = torch.tensor(sorted(hand_col_set), dtype=torch.long, device=device)
                cei.frozen_tar_idx = hand_idx
                print(f"[align] init phase freezes {len(hand_col_set)} hand joint(s) "
                      f"({[tar_names[i] for i in sorted(hand_col_set)]}) at their init value")
            # Save non-IK loss weights, zero them for the init IK step.
            saved_sim_wts, saved_pen_wts = cei.sim_wts, cei.pen_wts
            cei.sim_wts = 0.0
            cei.pen_wts = 0.0
            cei.ee_pos_wts = init_ee_pos_weight
            cei.ee_rot_wts = init_ee_rot_weight
            init_seq = cei.functional_alignment(
                src_ctrl[0:1], init_tar,
                epochs=init_epochs, multi_init=False, verbose=verbose,
            )  # (1, 1, n_target_dofs)
            init_tar = init_seq[0, 0].detach()
            cei.frozen_tar_idx = None  # unfreeze for the sequential phase
            cei.sim_wts, cei.pen_wts = saved_sim_wts, saved_pen_wts  # restore
            ik_pos_mm, ik_rot_deg, ik_appr_deg = _ee_err_at(init_tar)
            used = max(getattr(cei, "last_epochs_per_slice", None) or [0])
            print(f"[align] IK result at frame 0:  EE pos={ik_pos_mm:.3f} mm  "
                  f"rot={ik_rot_deg:.4f} deg  approach={ik_appr_deg:.2f} deg"
                  f"  ({used}/{init_epochs} epochs)"
                  + ("   <- WARNING: hand points the OPPOSITE way to the source "
                     "(approach > 90 deg)" if ik_appr_deg > 90 else ""))
            # ``init_epochs`` is a CAP — the IK early-stops when it converges. If
            # it consumed the whole budget it was TRUNCATED, not converged, and
            # the arm is left wherever the last step happened to be. That is easy
            # to miss because the sequential phase then runs happily from a bad
            # pose: an unseeded cross-arm target (no shared joint names, so the
            # arm starts at its zero pose) begins ~640 mm away instead of the
            # ~100 mm of a seeded arm, and needed ~1000 epochs where 200 left it
            # stranded 119 mm off with a visibly strange posture.
            if used >= init_epochs and (ik_pos_mm > 5.0 or ik_rot_deg > 2.0):
                print(f"[align] WARNING init IK used its FULL budget "
                      f"({used} epochs) without converging — the arm pose is "
                      f"truncated, not solved (EE still {ik_pos_mm:.1f} mm / "
                      f"{ik_rot_deg:.2f} deg off). Raise --init_epochs "
                      f"(try {max(4 * init_epochs, 1000)}).")

    # ─────────────────────────────────────────────────────────────────
    # Phase 2 — Sequential SGD across the whole trajectory.
    # ─────────────────────────────────────────────────────────────────
    cei.ee_pos_wts = ee_pos_weight
    cei.ee_rot_wts = ee_rot_weight

    # Smooth gripper-modulation (Option B): radially scale the source contact
    # cloud per frame by α(s) = 1 + strength · tanh(gain · (0.5 − s)), where s
    # is the source gripper closedness (qpos[7], 1=closed). Closed → α<1 (grasp
    # tighter for stability); open → α>1 (splay wider for clearance). The tanh
    # gives a smooth, monotone over-commit at both extremes. strength=0 → off.
    if grip_scale_strength > 0:
        if closedness is None and source_joints is not None:
            raise SystemExit(
                "the gripper modulation needs the source's closure per frame: a source "
                "recorded by joint name has no gripper column, so its episode must carry "
                "frames[i].gripper_position (0 open .. 1 closed), or pass "
                "--grip_scale_strength 0")
        s = np.clip(qpos8[:, 7] if closedness is None else np.asarray(closedness, dtype=np.float64),
                    0.0, 1.0)                                       # (T,) closedness
        alpha = 1.0 + grip_scale_strength * np.tanh(grip_scale_gain * (0.5 - s))
        cei.src_scale = torch.tensor(alpha, dtype=torch.float32, device=device)
        print(f"[align] gripper modulation (source-cloud scale)  strength={grip_scale_strength:.3g}  "
              f"gain={grip_scale_gain:.3g}  α∈[{alpha.min():.3f}, {alpha.max():.3f}] "
              f"(closed→contract, open→expand)")

    ts = cei.functional_alignment(
        src_ctrl, init_tar, epochs=epochs, multi_init=False, verbose=verbose,
    )  # (1, T, n_target_dofs)
    arm_names = [tar_names[i] for i in arm_col_list]
    hand_names = [tar_names[i] for i in sorted(hand_col_set)]
    q_out = ts[0].detach().cpu().numpy().astype(np.float32)
    if not np.isfinite(q_out).all():
        n_nan = int((~np.isfinite(q_out)).any(axis=-1).sum())
        raise RuntimeError(
            f"align_full_trajectory produced non-finite ctrl values in "
            f"{n_nan}/{q_out.shape[0]} frames (NaN/Inf leaked from SGD or Sinkhorn). "
            f"Try disabling EMD (--emd_weight 0) or reducing --emd_eps."
        )
    return q_out, arm_names, hand_names, list(tar_names)


# ────────────────────────────────────────────────────────────────────
# Episode I/O
# ────────────────────────────────────────────────────────────────────

def _find_episode_jsons(in_root: Path) -> list[Path]:
    """Episode JSONs are the ones carrying a 'frames' array (skip ext-param dirs)."""
    out = []
    for j in sorted(in_root.rglob("*.json")):
        try:
            data = json.loads(j.read_text())
        except Exception:
            continue
        if isinstance(data, dict) and isinstance(data.get("frames"), list) and data["frames"]:
            out.append(j)
    return out


def _smooth_cols(arr: np.ndarray, window: int) -> np.ndarray:
    """Moving-average smooth each column along time (edge-padded)."""
    if window <= 1 or len(arr) < 3:
        return arr
    pad = window // 2
    kernel = np.ones(window) / window
    out = np.empty_like(arr)
    for d in range(arr.shape[1]):
        padded = np.pad(arr[:, d], (pad, pad), mode="edge")
        out[:, d] = np.convolve(padded, kernel, mode="same")[pad:pad + len(arr)]
    return out


def _write_aligned(json_in: Path, json_out: Path, q_target: np.ndarray, *,
                   source: str, target: str,
                   arm_joints_names: list[str], hand_joints_names: list[str],
                   tar_joints_names: list[str], meta: dict | None = None):
    """Write ``<inner>.json`` + ``<inner>.qpos.npy`` for an aligned episode (``meta``: extra
    top-level keys, e.g. a mobile base's alignment settings).

    ``json_out`` is the target-keyed path from
    :func:`spaces.layout.aligned_json`; the ``.qpos.npy`` lands beside it.

    Uses the config-derived arm/hand partition (from
    ``configs/cei/<target>/joint_config.json`` if present, or the shared-name
    heuristic as fallback) rather than a hard-coded ``:7`` split, so any
    embodiment can be written correctly. The full ``qpos`` (in canonical
    ``tar_joints_names`` order) is authoritative; the per-frame
    ``arm_positions`` / ``hand_positions`` are convenience slices, and the
    joint-name lists at the top level make the split self-documenting."""
    name_to_col = {n: i for i, n in enumerate(tar_joints_names)}
    arm_cols = np.array([name_to_col[n] for n in arm_joints_names], dtype=np.int64)
    hand_cols = np.array([name_to_col[n] for n in hand_joints_names], dtype=np.int64)
    data = json.loads(json_in.read_text())
    frames = data.get("frames", [])
    out_frames = []
    for fr, q in zip(frames, q_target):
        nf = {k: fr[k] for k in ("frame_index", "master_timestamp", "action_index",
                                 "action_timestamp", "gripper_position") if k in fr}
        nf["qpos"] = q.tolist()
        nf["arm_positions"] = q[arm_cols].tolist() if len(arm_cols) else []
        nf["hand_positions"] = q[hand_cols].tolist() if len(hand_cols) else []
        out_frames.append(nf)
    out = {k: data[k] for k in ("format", "version", "episode_name", "fps",
                                "num_frames", "master_camera") if k in data}
    out.update({
        "source_embodiment": source,
        "target_embodiment": target,
        "qpos_dim": int(q_target.shape[1]),
        "qpos_joints": list(tar_joints_names),
        "arm_joints": list(arm_joints_names),
        "hand_joints": list(hand_joints_names),
        "alignment": "per-frame full-DoF SequentialCEI",
        **(meta or {}),
        "frames": out_frames,
    })
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(out, indent=1))
    np.save(json_out.with_suffix(".qpos.npy"), q_target.astype(np.float32))
    return q_target.shape


# ────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser(
        description="Per-frame full-DoF Cross-Embodiment Interface alignment of a CEI-DROID dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--in_root", default="data/droid_cei")
    p.add_argument("--skip_existing", action="store_true",
                   help="Resume: skip an episode that already has an aligned trajectory "
                        "for --target. Alignment costs minutes per episode, so a re-run "
                        "over a dataset should not redo finished work. Keyed on the same "
                        "artifact the renderer reads, including the legacy migration.")
    p.add_argument("--out_root", default=None,
                   help="Aligned dataset root. Default: data/droid_cei_intermediate "
                        "(the shared episode-first tree that spaces.pipeline.stream writes "
                        "and render_cei_episode / trajectory_visualizer read).")
    p.add_argument("--source", default="franka_robotiq", choices=sorted(EMBODIMENTS))
    p.add_argument("--target", default="franka_leap", choices=sorted(EMBODIMENTS))
    p.add_argument("--per_frame_epochs", type=int, default=30,
                   help="SGD epochs per frame in the per-frame full-DoF alignment.")
    p.add_argument("--downsample_ratio", type=int, default=3,
                   help="Speed up alignment by only running CEI on every "
                        "``ratio``-th source frame, then linearly interpolating "
                        "the aligned target ctrl back to the full frame count. "
                        "Endpoints always included. 1 disables the speedup.")
    p.add_argument("--smooth", type=int, default=15,
                   help="Temporal moving-average window (approx. filter width "
                        "in REAL frames). Applied to the aligned trajectory "
                        "BEFORE downsample interpolation; the effective window "
                        "on the downsampled anchors is max(1, --smooth // "
                        "--downsample_ratio), so --smooth stays consistent "
                        "across ratios. 1 = disabled.")
    p.add_argument("--weight", type=float, default=0.05,
                   help="Chamfer's direction weight (dir_wts). Cost formula "
                        "||p-q|| - dir_wts*cos(n_p,n_q). Default 0.05 gives a "
                        "near-balanced position/direction ratio (~2:1) inside "
                        "chamfer; the previous 0.5 saturated direction and gave "
                        "weaker per-finger correlation.")
    p.add_argument("--pen_weight", type=float, default=10.0,
                   help="Self-penetration loss weight (target hand's per-point radii "
                        "vs pairwise distances). 0 disables self-penetration.")
    p.add_argument("--joint_weight", type=float, default=1.0,
                   help="Joint-limit violation loss weight (L1 hinge — per joint, "
                        "max(0, q-upper) + max(0, lower-q); sums over target DoFs). "
                        "0 disables the joint-limit penalty.")
    p.add_argument("--ee_pos_weight", type=float, default=0.0,
                   help="Weight of the end-effector POSITION regularizer (m²) in "
                        "the SEQUENTIAL phase. Default 0 — sim_loss drives "
                        "fingertip matching; wrist pose was already locked by init.")
    p.add_argument("--ee_rot_weight", type=float, default=0.0,
                   help="Weight of the end-effector ROTATION regularizer (chordal²) "
                        "in the SEQUENTIAL phase. Default 0.")
    p.add_argument("--no_contact_groups", dest="contact_groups", action="store_false",
                   help="Ignore configs/cei/<emb>/contact_groups.json and match the two "
                        "embodiments' contact points as ONE pooled cloud. Grouping is used "
                        "automatically when both embodiments declare the same number of "
                        "groups; it removes the ambiguity of which target region opposes "
                        "which source region (a 4-finger hand on a 2-jaw gripper otherwise "
                        "lets any finger claim any jaw).")
    p.set_defaults(contact_groups=True)
    p.add_argument("--emd_weight", type=float, default=3.0,
                   help="Weight of the directional Earth Mover's Distance term "
                        "added to sim_loss (Sinkhorn OT with directional cost). "
                        "Default 3.0 puts chamfer and EMD at ~1:1 in the total "
                        "loss (measured on the reference episode). Applies in "
                        "both init and sequential phases. 0 disables.")
    p.add_argument("--emd_dir_weight", type=float, default=0.05,
                   help="EMD's OWN direction weight (dir_wts INSIDE the OT "
                        "cost formula). Independent of chamfer's --weight. "
                        "Default 0.05 balances position vs direction "
                        "contributions in EMD at hand-scale geometry (chamfer's "
                        "0.5 makes direction dominate ~13x in EMD).")
    p.add_argument("--emd_eps", type=float, default=0.01,
                   help="Sinkhorn entropic regularization for the EMD term.")
    p.add_argument("--emd_iters", type=int, default=20,
                   help="Sinkhorn iterations for the EMD term (COLD start; runs "
                        "once per episode + on any batch-shape change). Cold "
                        "Sinkhorn fully converges by ~15 iters on hand-scale "
                        "clouds, so 20 is converged with margin.")
    p.add_argument("--emd_iters_warm", type=int, default=10,
                   help="Sinkhorn iterations for the EMD term when warm-started "
                        "from the previous SGD step's potentials. Fewer suffice "
                        "because the clouds barely move between steps.")
    p.add_argument("--grip_scale_strength", type=float, default=0.2,
                   help="Smooth gripper-modulation strength (Option B). Radially "
                        "scales the source contact cloud per frame by "
                        "α(s)=1+strength·tanh(gain·(0.5−s)) where s is source "
                        "gripper closedness. Closed→contract (tighter grasp), "
                        "open→expand (clearance). ~0.1–0.3 is a reasonable "
                        "range; 0 disables.")
    p.add_argument("--grip_scale_gain", type=float, default=6.0,
                   help="Gain (steepness) of the gripper-modulation tanh. Higher "
                        "= more aggressive over-commit at the open/closed extremes.")
    p.add_argument("--functional_offset", type=float, default=0.0,
                   help="Metres each SOURCE functional point is moved along its "
                        "direction (the outward surface normal, which points into "
                        "the grasp) when the similarity is computed. The target is "
                        "then matched to points inside the held object rather than "
                        "to the gripper's pad surface, so its fingers close onto "
                        "the object. 0 (the default) disables it. The simulation "
                        "test bed (spaces.sim.convert) uses 0.01: with 0, the XHand "
                        "stopped 4.5-7.7 mm short of a simulated can.")
    p.add_argument("--contact_groups_variant", default=None,
                   help="Use configs/cei/<emb>/contact_groups.<VARIANT>.json instead of "
                        "contact_groups.json wherever that file exists. spaces.sim.convert "
                        "passes 'sim', which groups the UR7e-XHand's thumb against its "
                        "four fingers for the simulation only.")
    p.add_argument("--base_weight", type=float, default=1.0,
                   help="mobile-base targets only (joint_config.json base_joints): weight of the base "
                        "velocity penalty, (base - previous frame's base)^2 summed over the base DoFs")
    p.add_argument("--posture_weight", type=float, default=0.05,
                   help="mobile-base targets only: weight pulling the other arm joints toward arm_home "
                        "(rad^2), so that the base takes over the hand's larger motions")
    p.add_argument("--init_epochs", type=int, default=2000,
                   help="MAXIMUM SGD epochs in the frame-0 initialization phase "
                        "(heavy EE weights). This is a cap, not a fixed count: "
                        "the solve early-stops once it converges, so a seeded "
                        "arm typically uses a small fraction of it. Purpose: pin "
                        "the target arm into a valid null-space configuration "
                        "matching source's ee_link. Sized for the worst case, an "
                        "UNSEEDED arm: when the target's arm shares no joint "
                        "names with the source (a different arm, e.g. UR7e vs "
                        "Panda) it starts at its zero pose ~640 mm away instead "
                        "of the ~100 mm of a seeded arm, and needs ~1000 epochs. "
                        "At the old default of 200 such a target was left 119 mm "
                        "off in a visibly wrong posture.")
    p.add_argument("--init_ee_pos_weight", type=float, default=100.0,
                   help="EE POSITION weight in the initialization phase. Set high "
                        "so init finds a target ee_link close to source's.")
    p.add_argument("--init_ee_rot_weight", type=float, default=10.0,
                   help="EE ROTATION weight in the initialization phase.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0, help="Process at most N episodes (0=all).")
    p.add_argument("--episode_json", default=None,
                   help="Align only this single CEI episode JSON (must live under --in_root). "
                        "Used by spaces.pipeline.stream for per-episode (streaming) alignment.")
    apply_config(p, "cei.align_dataset")
    args = p.parse_args()

    in_root = Path(args.in_root).expanduser().resolve()
    out_root = (
        Path(args.out_root).expanduser().resolve()
        if args.out_root
        else Path(layout.DEFAULT_INTERMEDIATE_ROOT).expanduser().resolve()
    )
    if args.episode_json:
        episodes = [Path(args.episode_json).expanduser().resolve()]
    else:
        episodes = _find_episode_jsons(in_root)
        if args.limit:
            episodes = episodes[: args.limit]
    print(f"[align] {len(episodes)} episode(s) under {in_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"[align] per-frame full-DoF CEI: {args.source} -> {args.target}  "
          f"(epochs/frame={args.per_frame_epochs})")
    import traceback
    failed = []
    skipped = 0
    for i, j in enumerate(episodes):
        if args.skip_existing:
            # Resume on the artifact the renderer actually reads, resolved the same
            # way the orchestrator resolves it -- so a legacy target-less pair is
            # migrated into aligned/<target>/ and counts as done, instead of being
            # re-aligned at minutes per episode.
            rel_ep = j.resolve().relative_to(in_root)
            done = layout.resolve_aligned_json(out_root, rel_ep.parent, rel_ep.stem,
                                               args.target)
            if done is not None and done.is_file() \
                    and done.with_suffix("").with_suffix(".qpos.npy").is_file():
                skipped += 1
                print(f"[align] ({i + 1}/{len(episodes)}) {rel_ep}  SKIP — already "
                      f"aligned for {args.target}", flush=True)
                continue
        data = json.loads(j.read_text())
        q8_full = np.asarray([fr["qpos"] for fr in data["frames"]], dtype=np.float64)
        # A dexterous source records its full joint vector and names the columns
        # (qpos_joints), with its measured closure as gripper_position; DROID's 8-dim
        # qpos has neither name list nor a need for it (the closure is column 7).
        src_joints = data.get("qpos_joints")
        grip_full = None
        if src_joints is not None and all("gripper_position" in fr for fr in data["frames"]):
            grip_full = np.asarray([fr["gripper_position"] for fr in data["frames"]],
                                   dtype=np.float64)
        # Optional downsample the source trajectory to speed up per-frame CEI.
        # We align on the reduced set, then linearly-interpolate the aligned
        # target ctrl back to the full frame count (each column independently).
        # Endpoints are always included so the extremes are aligned exactly.
        T_full = len(q8_full)
        if args.downsample_ratio > 1 and T_full > args.downsample_ratio:
            ds_idx = np.arange(0, T_full, args.downsample_ratio, dtype=np.int64)
            if ds_idx[-1] != T_full - 1:
                ds_idx = np.concatenate([ds_idx, [T_full - 1]])
            q8 = q8_full[ds_idx]
            grip = None if grip_full is None else grip_full[ds_idx]
            print(f"[align] ({i + 1}/{len(episodes)}) {j.relative_to(in_root)}  "
                  f"T={T_full} → {len(q8)} (downsample ratio {args.downsample_ratio})  ...", flush=True)
        else:
            ds_idx = None
            q8 = q8_full
            grip = grip_full
            print(f"[align] ({i + 1}/{len(episodes)}) {j.relative_to(in_root)}  "
                  f"T={T_full}  ...", flush=True)
        try:
            q_target, arm_names, hand_names, tar_names = align_full_trajectory(
                args.source, args.target, q8,
                epochs=args.per_frame_epochs, weight=args.weight,
                pen_weight=args.pen_weight, joint_weight=args.joint_weight,
                ee_pos_weight=args.ee_pos_weight, ee_rot_weight=args.ee_rot_weight,
                contact_groups=args.contact_groups,
                contact_groups_variant=args.contact_groups_variant,
                emd_weight=args.emd_weight,
                emd_dir_weight=args.emd_dir_weight,
                emd_eps=args.emd_eps, emd_iters=args.emd_iters,
                emd_iters_warm=args.emd_iters_warm,
                grip_scale_strength=args.grip_scale_strength,
                grip_scale_gain=args.grip_scale_gain,
                functional_offset=args.functional_offset,
                init_epochs=args.init_epochs,
                init_ee_pos_weight=args.init_ee_pos_weight,
                init_ee_rot_weight=args.init_ee_rot_weight,
                base_weight=args.base_weight, posture_weight=args.posture_weight,
                source_joints=src_joints, closedness=grip,
                device=args.device, verbose=False)
            # Smoothing:
            #   * Applied to the ALIGNED (possibly downsampled) trajectory
            #     BEFORE interpolation — smoothing after interpolation is
            #     ~useless because linear-interp is already smooth between
            #     anchors and would only nibble the anchor kinks.
            #   * The window is divided by downsample_ratio so that --smooth
            #     N is always "approximately N real frames wide" regardless
            #     of ratio. E.g. --smooth 10 --downsample_ratio 5 uses a
            #     window of 2 on the downsampled anchors (~10 real frames).
            if args.smooth > 1:
                ds_ratio = args.downsample_ratio if ds_idx is not None else 1
                w = max(1, args.smooth // ds_ratio)
                if w > 1:
                    q_target = _smooth_cols(q_target, w)
            # Interpolate q_target from the downsampled frame indices back to
            # the full trajectory. Linear per column — cheap and matches the
            # trajectory continuity we already enforce via SGD warm-start
            # between adjacent slices.
            if ds_idx is not None:
                x_ds = ds_idx.astype(np.float64)
                x_full = np.arange(T_full, dtype=np.float64)
                q_target_full = np.empty((T_full, q_target.shape[1]), dtype=q_target.dtype)
                for d in range(q_target.shape[1]):
                    q_target_full[:, d] = np.interp(x_full, x_ds, q_target[:, d])
                q_target = q_target_full
            proj = project_gripper_linkage(q_target, tar_names)
            if proj is not None:
                cols = [tar_names.index(n) for n in _GRIPPER_JOINTS]
                moved = float(np.abs(proj[0][:, cols] - q_target[:, cols]).max())
                q_target = proj[0]
                print(f"[align] gripper target: linkage projected onto the 2F-85's closing motion "
                      f"(opening {proj[1].min():.2f}..{proj[1].max():.2f}; largest joint change "
                      f"{moved:.3f} rad)", flush=True)
            hproj = project_coupled_hand(q_target, tar_names, args.target)
            if hproj is not None:
                q_target = hproj[0]
                print(f"[align] coupled hand: follower joints put on the hand's couplings, drivers "
                      f"chosen by the fingertip contact points (largest contact-point move "
                      f"{1e3 * hproj[1]:.1f} mm)", flush=True)
            rel = j.relative_to(in_root)
            # Keyed by target: the qpos belongs to THIS robot, while the masks and
            # the inpainted background next to it are shared across targets.
            out_json = layout.aligned_json(out_root, rel.parent, rel.stem,
                                           args.target)
            base_cfg = _read_base_joints_config(args.target)
            shape = _write_aligned(j, out_json, q_target,
                                   source=args.source, target=args.target,
                                   arm_joints_names=arm_names,
                                   hand_joints_names=hand_names,
                                   tar_joints_names=tar_names,
                                   meta=({"mobile_base": {"base_joints": base_cfg,
                                                          "base_weight": args.base_weight,
                                                          "posture_weight": args.posture_weight}}
                                         if base_cfg else None))
            print(f"[align] ({i + 1}/{len(episodes)}) done  qpos{tuple(shape)}")
        except Exception as e:
            print(f"[align] ({i + 1}/{len(episodes)}) FAILED: {type(e).__name__}: {e}",
                  flush=True)
            traceback.print_exc()
            failed.append((str(j.relative_to(in_root)), type(e).__name__, str(e)))
        finally:
            # Free GPU memory between episodes so transient torch/CUDA state
            # from a failed run doesn't cascade into the next.
            if args.device.startswith("cuda"):
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                except Exception:
                    pass
    if failed:
        print(f"[align] WARNING {len(failed)}/{len(episodes)} episode(s) failed:")
        for ep, cls, msg in failed:
            print(f"  {ep}: {cls}: {msg}")
    if args.skip_existing and skipped:
        print(f"[align] skipped {skipped} episode(s) already aligned for {args.target}")
    print(f"[align] done -> {out_root}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
