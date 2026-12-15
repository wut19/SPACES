"""
Cross-Embodiment Interface (CEI): align a *source* embodiment's pose/action
to a *target* embodiment by matching their functional (contact-point)
representations.

Ported from DiffuCE (diffuce/cei/cross_embodiment_interface.py); imports made
relative to ``spaces.cei`` and the ``MujocoRobotModel`` now loads from MJCF paths
(see ``spaces.cei.embodiments`` for this repo's source/target registry).

``*_params`` dicts are forwarded to ``MujocoRobotModel`` and must contain:
``mjcf_path`` (+ optional ``contact_points_path``, ``penetration_points_path``,
``n_surface_points``, ``is_visual``).
"""

import torch
from scipy import stats

from .mujoco_robot_model import MujocoRobotModel
from .utils import vis_traj


def cprint(msg, color=None, *args, **kwargs):
    try:
        from termcolor import cprint as _cprint
        _cprint(msg, color, *args, **kwargs)
    except Exception:
        print(msg)


class SliceCEI:
    """Align a single slice (pose) of a source embodiment to a target embodiment
    by minimising a functional-representation similarity (contact points)."""

    def __init__(self, org_params: dict, tar_params: dict, similarity,
                 sim_wts=1.0, pen_wts=10.0, joint_wts=1.0,
                 ee_pos_wts=0.0, ee_rot_wts=0.0, device="cuda"):
        self.org_params = org_params
        self.tar_params = tar_params
        self.similarity = similarity
        self.device = device
        self.sim_wts = sim_wts
        self.pen_wts = pen_wts
        self.joint_wts = joint_wts
        self.ee_pos_wts = ee_pos_wts     # end-effector position weight (m²)
        self.ee_rot_wts = ee_rot_wts     # end-effector rotation weight (chordal²)
        # Optional tensor of target-ctrl indices whose gradient will be
        # zeroed inside SGD (frozen at whatever the init value is). Set by
        # the caller between calls to functional_alignment when it wants to
        # optimize only a subset of DoFs.
        self.frozen_tar_idx = None
        # Optional per-frame radial scale on the SOURCE contact cloud (about its
        # centroid), applied before the similarity. A (T,) tensor set by the
        # caller — used by the smooth gripper-modulation feature to over-close
        # (scale < 1) or over-open (scale > 1) the grasp. None = no scaling.
        self.src_scale = None
        # The EE rotation term accepts either sign of the canonical spread axis (a
        # 180 deg roll about the approach axis), which is a convention for a parallel
        # gripper. A caller that has fixed the roll -- e.g. from a declared thumb-to-thumb
        # correspondence between two hands -- sets this False.
        self.ee_roll_free = True
        # Whole-body terms for a target with a mobile base (align_dataset: the target's joint_config.json
        # declares base_joints; --base_weight, --posture_weight). All off unless set by the caller.
        #   base_idx     the base DoFs: projected back into their joint range after every step, and with
        #                base_wts > 0 pulled toward base_ref, the previous slice's base (a velocity
        #                penalty, so the base moves smoothly)
        #   posture_idx  arm DoFs pulled toward posture_ref (a ready posture) with posture_wts, so that of the
        #                redundant base + arm the base takes over the hand's larger motions
        self.base_idx = None
        self.base_ref = None
        self.base_wts = 0.0
        self.posture_idx = None
        self.posture_ref = None
        self.posture_wts = 0.0
        self.org_robot = MujocoRobotModel(**self.org_params, device=self.device)
        self.tar_robot = MujocoRobotModel(**self.tar_params, device=self.device)

    def cal_ee_pose_loss(self):
        """End-effector SE(3) pose regularizer, on **canonical** EE frames.

            pos_loss = ||tar_tcp - src_tcp||²                       (m²)
            rot_loss = ||tar_R - src_R||_F² = Σ (tar_R - src_R)²    (unitless, [0..8])
            ee_pose_loss = ee_pos_wts * pos_loss + ee_rot_wts * rot_loss

        Both quantities are evaluated on each robot's canonical end-effector
        frame (:meth:`MujocoRobotModel.ee_canonical_frame`) rather than on the
        raw ``ee_link`` body frame: hand-base links do not share an axis
        convention across vendors, so a raw comparison measures the convention
        difference and *rewards* physically flipping the hand. The canonical
        frame is derived per embodiment from its authored contact points — +z is
        the approach direction and the origin is the tool centre point — so the
        two sides are comparable. ``rot_loss`` takes the better of the two
        admissible spread-axis signs, since that roll is a convention choice
        (see ``ee_canonical_roll_symmetry``).

        Falls back to the raw ``ee_link`` frame for an embodiment with no
        contact points, where no canonical frame can be derived.

        Broadcasts source over target ctrl batch for CEM sample scoring."""
        src_link = self.org_robot.ee_link
        tar_link = self.tar_robot.ee_link
        if src_link is None or tar_link is None:
            raise RuntimeError(
                "cal_ee_pose_loss requires ee_link to be set on both robots "
                "(add 'ee_link': <body-name> to the embodiment registry entry)."
            )
        src_mat = self.org_robot.current_status[src_link].get_matrix()  # (B_o, 4, 4) — root frame
        tar_mat = self.tar_robot.current_status[tar_link].get_matrix()  # (B_t, 4, 4) — root frame
        # Compose with the robot's global R,t so the pose is in world coords
        # (matches how contact points are transformed elsewhere in this model).
        src_R = self.org_robot.global_rotation @ src_mat[..., :3, :3]
        src_pos = (self.org_robot.global_rotation @ src_mat[..., :3, 3:4]).squeeze(-1) \
                  + self.org_robot.global_translation
        tar_R = self.tar_robot.global_rotation @ tar_mat[..., :3, :3]
        tar_pos = (self.tar_robot.global_rotation @ tar_mat[..., :3, 3:4]).squeeze(-1) \
                  + self.tar_robot.global_translation
        # Raw link frame -> canonical EE frame (TCP origin, approach-aligned axes).
        src_can = self.org_robot.ee_canonical_frame()
        tar_can = self.tar_robot.ee_canonical_frame()
        if src_can is not None:
            p_tcp, R_corr = src_can
            src_pos = src_pos + (src_R @ p_tcp.unsqueeze(-1)).squeeze(-1)
            src_R = src_R @ R_corr
        if tar_can is not None:
            p_tcp, R_corr = tar_can
            tar_pos = tar_pos + (tar_R @ p_tcp.unsqueeze(-1)).squeeze(-1)
            tar_R_alt = (tar_R @ self.tar_robot.ee_canonical_roll_symmetry(R_corr)
                         if self.ee_roll_free else None)
            tar_R = tar_R @ R_corr
        else:
            tar_R_alt = None
        if src_pos.shape[0] == 1 and tar_pos.shape[0] > 1:
            src_pos = src_pos.expand_as(tar_pos)
            src_R = src_R.expand_as(tar_R)
        pos_loss = ((tar_pos - src_pos) ** 2).sum(dim=-1)               # (B,)
        rot_loss = ((tar_R - src_R) ** 2).sum(dim=(-1, -2))             # (B,)
        if tar_R_alt is not None:
            # The spread-axis sign is arbitrary; do not penalise the choice.
            rot_loss = torch.minimum(
                rot_loss, ((tar_R_alt - src_R) ** 2).sum(dim=(-1, -2))
            )
        return self.ee_pos_wts * pos_loss + self.ee_rot_wts * rot_loss

    def _ee_active(self):
        return self.ee_pos_wts > 0 or self.ee_rot_wts > 0

    def _body_active(self):
        return ((self.base_idx is not None and self.base_wts > 0 and self.base_ref is not None)
                or (self.posture_idx is not None and self.posture_wts > 0))

    def cal_body_loss(self):
        """Per-sample (B,) whole-body regulariser: base velocity + arm posture (zeros when off)."""
        q = self.tar_robot.robot_ctrl
        loss = torch.zeros(q.shape[0], dtype=q.dtype, device=q.device)
        if self.base_idx is not None and self.base_wts > 0 and self.base_ref is not None:
            loss = loss + self.base_wts * ((q[:, self.base_idx] - self.base_ref) ** 2).sum(dim=-1)
        if self.posture_idx is not None and self.posture_wts > 0:
            loss = loss + self.posture_wts * ((q[:, self.posture_idx] - self.posture_ref) ** 2).sum(dim=-1)
        return loss

    def _clamp_base(self, q=None):
        """Project the base DoFs of ``q`` (default: the target's ctrl) into their joint range, in place."""
        if self.base_idx is None:
            return
        q = self.tar_robot.robot_ctrl if q is None else q
        lo = self.tar_robot.joints_lower[self.base_idx]
        hi = self.tar_robot.joints_upper[self.base_idx]
        with torch.no_grad():
            q[..., self.base_idx] = torch.maximum(torch.minimum(q[..., self.base_idx], hi), lo)

    def set_org_parameters(self, pose):
        self.org_robot.set_parameters(pose)

    def set_tar_parameters(self, pose):
        self.tar_robot.set_parameters(pose)

    def cal_similarity(self):
        org_funcs = self.org_robot.get_functional_representation()
        tar_funcs = self.tar_robot.get_functional_representation()
        return self.similarity(org_funcs, tar_funcs)

    def cal_penetration(self):
        return self.tar_robot.self_penetration().sum()

    def cal_joint_loss(self):
        return (
            torch.sum((self.tar_robot.robot_ctrl > self.tar_robot.joints_upper)
                      * (self.tar_robot.robot_ctrl - self.tar_robot.joints_upper), dim=-1)
            + torch.sum((self.tar_robot.robot_ctrl < self.tar_robot.joints_lower)
                        * (self.tar_robot.joints_lower - self.tar_robot.robot_ctrl), dim=-1)
        )

    def functional_alignment_sgd(self, org_pose, init_tar_pose, epochs=300, lr=1e-2, verbose=False):
        if org_pose.ndim == 1:
            org_pose = org_pose.unsqueeze(0)
        if init_tar_pose.ndim == 1:
            init_tar_pose = init_tar_pose.unsqueeze(0)
        self.set_org_parameters(org_pose)
        self.set_tar_parameters(init_tar_pose)
        self.tar_robot.robot_ctrl.requires_grad = True
        optimizer = torch.optim.Adam([self.tar_robot.robot_ctrl], lr=lr)
        for i in range(epochs):
            optimizer.zero_grad()
            org_funcs = self.org_robot.get_functional_representation()
            tar_funcs = self.tar_robot.get_functional_representation()
            sim_loss = self.similarity(org_funcs, tar_funcs).mean()
            pen_loss = self.cal_penetration()
            joint_loss = self.cal_joint_loss()
            ee_loss = self.cal_ee_pose_loss().mean() if self._ee_active() else 0.0
            loss = (self.sim_wts * sim_loss + self.pen_wts * pen_loss
                    + self.joint_wts * joint_loss + ee_loss)
            if self._body_active():
                loss = loss + self.cal_body_loss().mean()
            loss.backward()
            if self.frozen_tar_idx is not None:
                self.tar_robot.robot_ctrl.grad[..., self.frozen_tar_idx] = 0
            optimizer.step()
            self._clamp_base()
            self.set_tar_parameters(self.tar_robot.robot_ctrl)
            if verbose:
                ee_dbg = f", ee {float(ee_loss):.5f}" if self._ee_active() else ""
                print(f"Iter {i}, sim {sim_loss.item():.4f}, pen {pen_loss.item():.4f}, "
                      f"joint {joint_loss.item():.4f}{ee_dbg}")
        return self.tar_robot.robot_ctrl.detach()

    def functional_alignment_cem(self, org_pose, init_tar_pose, epochs=30, eps=1e-1,
                                 num_samples=1000, num_elites=10, verbose=False):
        if org_pose.ndim == 1:
            org_pose = org_pose.unsqueeze(0)
        self.set_org_parameters(org_pose)
        mean = init_tar_pose
        var = torch.pi * torch.ones_like(init_tar_pose).to(self.device) * 1
        X = stats.norm(loc=torch.zeros_like(mean.cpu()), scale=torch.ones_like(mean.cpu()))
        for i in range(epochs):
            if var.sum() < eps:
                break
            samples = (torch.from_numpy(X.rvs(size=(num_samples,) + mean.shape)).to(self.device) * torch.sqrt(var) + mean).float()
            self._clamp_base(samples)
            self.set_tar_parameters(samples)
            org_funcs = self.org_robot.get_functional_representation()
            tar_funcs = self.tar_robot.get_functional_representation()
            sim_loss = self.similarity(org_funcs, tar_funcs)
            joint_loss = self.cal_joint_loss()
            loss = self.sim_wts * sim_loss + self.joint_wts * joint_loss
            if self._body_active():
                loss = loss + self.cal_body_loss()
            if self.pen_wts > 0 and self.tar_robot.n_keypoints > 0:
                pen_loss = self.tar_robot.self_penetration()   # per-sample vector
                loss = loss + self.pen_wts * pen_loss
                pen_dbg = f", pen {pen_loss.mean():.4f}"
            else:
                pen_dbg = ""
            if self._ee_active():
                ee_loss = self.cal_ee_pose_loss()                     # per-sample vector
                loss = loss + ee_loss
                ee_dbg = f", ee {ee_loss.mean():.5f}"
            else:
                ee_dbg = ""
            elites = samples[loss.argsort()[:num_elites]]
            mean = elites.mean(dim=0)
            var = elites.var(dim=0)
            if verbose:
                print(f"Iter {i}, sim {sim_loss.mean():.4f}, joint {joint_loss.mean():.4f}{pen_dbg}{ee_dbg}")
        self.set_tar_parameters(mean.unsqueeze(0))
        return mean

    def functional_alignment(self, org_pose, init_tar_pose, verbose=False):
        intermediate = self.functional_alignment_cem(org_pose, init_tar_pose, verbose=verbose)
        return self.functional_alignment_sgd(org_pose, intermediate, verbose=verbose)

    def get_org_plotly_data(self):
        return self.org_robot.get_plotly_data()

    def get_tar_plotly_data(self):
        return self.tar_robot.get_plotly_data()


class SequentialCEI(SliceCEI):
    """Align a *sequence* of source poses to the target embodiment, warm-starting
    each slice from the previously-aligned slice."""

    def functional_alignment(self, org_poses, init_tar_pose, epochs=100,
                             max_stop_count=10, multi_init=False, verbose=False,
                             rel_tol=1e-3, patience=3):
        if org_poses.ndim == 2:
            org_poses = org_poses.unsqueeze(0)
        if init_tar_pose.ndim == 1:
            init_tar_pose = init_tar_pose.unsqueeze(0)
        org_poses = org_poses.to(self.device)
        init_tar_pose = init_tar_pose.to(self.device)
        tar_poses = []

        if multi_init:
            assert init_tar_pose.shape[0] == 1, "Multi-initialization is only supported for a single trajectory"
            cprint("====Start of Multi-initialization====", "yellow")
            self.functional_alignment_cem(org_poses[:, 0], init_tar_pose.squeeze(), verbose=verbose)
            cprint("====End of Multi-initialization====", "yellow")
        else:
            self.set_tar_parameters(init_tar_pose)
        self.tar_robot.robot_ctrl.requires_grad = True
        optimizer = torch.optim.Adam([self.tar_robot.robot_ctrl], lr=1e-2)

        cprint("====Start of Sequential Optimization====", "green")
        # Epochs actually consumed per slice. ``epochs`` is a CAP: the loop below
        # early-stops once the slice has converged, so a caller can tell a
        # converged solve (used < cap) from one the cap truncated (used == cap)
        # — see align_dataset's init-phase check.
        self.last_epochs_per_slice = []
        for l in range(org_poses.shape[1]):
            self.set_org_parameters(org_poses[:, l])
            org_funcs = self.org_robot.get_functional_representation()
            # Smooth gripper-modulation (Option B): radially scale the source
            # contact cloud about its centroid. scale<1 contracts it (target
            # grasp closes tighter — stable grasp when the gripper is closed);
            # scale>1 expands it (target opens wider — clearance when open).
            # Only positions are scaled; normals are unchanged. The centroid is
            # held fixed so the grasp location doesn't move, only its spread.
            if self.src_scale is not None:
                a = self.src_scale[l]
                pos = org_funcs[..., :3]
                centroid = pos.mean(dim=1, keepdim=True)
                org_funcs = torch.cat(
                    [centroid + a * (pos - centroid), org_funcs[..., 3:]], dim=-1)
            if self.base_idx is not None:
                # the velocity penalty's reference: where the base was at the end of the previous slice
                self.base_ref = self.tar_robot.robot_ctrl[:, self.base_idx].detach().clone()
            best_loss = float("inf")
            stop_count = 0
            prev_loss = float("inf")   # for the relative-improvement plateau check
            plateau = 0
            i = -1                     # so epochs=0 accounts as 0 epochs, not NameError
            for i in range(epochs):
                optimizer.zero_grad()
                tar_funcs = self.tar_robot.get_functional_representation()
                sim_loss = self.similarity(org_funcs, tar_funcs).mean()
                joint_loss = self.cal_joint_loss().mean()
                loss = self.sim_wts * sim_loss + self.joint_wts * joint_loss
                # Self-penetration term (per-point radii). Only include when the
                # target actually has penetration keypoints and a nonzero weight
                # — otherwise it's a constant zero that just wastes compute.
                if self.pen_wts > 0 and self.tar_robot.n_keypoints > 0:
                    pen_loss = self.cal_penetration()
                    loss = loss + self.pen_wts * pen_loss
                    pen_dbg = f", pen {pen_loss.item():.4f}"
                else:
                    pen_dbg = ""
                # End-effector SE(3) pose regularizer.
                if self._ee_active():
                    ee_loss = self.cal_ee_pose_loss().mean()
                    loss = loss + ee_loss
                    ee_dbg = f", ee {ee_loss.item():.5f}"
                else:
                    ee_dbg = ""
                # Whole-body terms of a mobile base (base velocity, arm posture).
                if self._body_active():
                    loss = loss + self.cal_body_loss().mean()
                loss.backward()
                if self.frozen_tar_idx is not None:
                    self.tar_robot.robot_ctrl.grad[..., self.frozen_tar_idx] = 0
                optimizer.step()
                self._clamp_base()
                self.set_tar_parameters(self.tar_robot.robot_ctrl)
                if verbose:
                    print(f"  slice {l} iter {i}, sim {sim_loss.item():.4f}, "
                          f"joint {joint_loss.item():.4f}{pen_dbg}{ee_dbg}")
                cur_loss = loss.item()
                # Adaptive early-stop. Break as soon as the optimisation has
                # (a) stopped improving (loss worsened, existing behaviour), OR
                # (b) plateaued — relative improvement below ``rel_tol`` for
                # ``patience`` consecutive steps. Because each frame warm-starts
                # from the previous converged frame, most frames converge in far
                # fewer than ``epochs`` steps, so this cuts a lot of wasted work
                # without changing the converged pose.
                rel_impr = (prev_loss - cur_loss) / (abs(prev_loss) + 1e-9)
                if rel_impr < rel_tol:
                    plateau += 1
                else:
                    plateau = 0
                prev_loss = cur_loss
                if best_loss < cur_loss:
                    stop_count += 1
                    if stop_count > max_stop_count:
                        break
                else:
                    best_loss = cur_loss
                    stop_count = 0
                if plateau >= patience:
                    break
            self.last_epochs_per_slice.append(i + 1)
            tar_poses.append(self.tar_robot.robot_ctrl.detach().clone())
        cprint("====End of Sequential Optimization====", "green")
        return torch.stack(tar_poses, dim=1)

    def get_org_plotly_data(self, org_poses):
        return vis_traj(self.org_robot, org_poses)

    def get_tar_plotly_data(self, tar_poses):
        return vis_traj(self.tar_robot, tar_poses)
