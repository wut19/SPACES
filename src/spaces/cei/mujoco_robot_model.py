# This file is derived from DexGraspNet (https://github.com/PKU-EPIC/DexGraspNet) by
# Ruicheng Wang, Jialiang Zhang, Jiayi Chen, Yinzhen Xu, Puhao Li, Tengyu Liu and He Wang,
# which is licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
# It was modified for SPACES as described below. It is licensed under CC BY-NC 4.0, not
# under the Apache-2.0 license of the rest of SPACES (see THIRD_PARTY_NOTICES.md).
"""
Differentiable MJCF robot model + functional (contact-point) representation.

Ported from DiffuCE (diffuce/cei/mujoco_robot_model.py), itself modified from
DexGraspNet. Adapted for SPACES:

* Loads directly from an **MJCF file path** (e.g. one of
  ``assets/<robot>/*.xml``) instead of a ``MujocoXML``
  wrapper object — the ``<asset><mesh>`` entries and ``<compiler meshdir>`` are
  parsed with ElementTree, and the chain is built from the XML text.
* Heavy dependencies (``pytorch_kinematics``, ``pytorch3d``, ``torchsdf``) are
  imported lazily inside ``__init__`` so ``import spaces.cei`` works without them.

Requirements to actually build a model (NOT installed by default here):
``pip install pytorch_kinematics torchsdf`` (+ ``pytorch3d`` only if
``n_surface_points > 0``), a CUDA GPU (the SDF normal computation runs on CUDA),
and per-link **contact-point** / **penetration-point** JSONs for the robot
(``{link_name: [[x,y,z], ...]}``) — these define the functional representation
used for cross-embodiment alignment and must be authored per embodiment.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

# Default penetration-sphere radius (metres) used when a penetration JSON row
# omits its radius (legacy 3-element ``[x,y,z]`` form). Matches the historical
# 0.02 m self-penetration threshold (= sum of two 0.01 m radii).
_DEFAULT_PEN_RADIUS = 0.01


def normalize_vector(v):
    batch = v.shape[0]
    v_mag = torch.sqrt(v.pow(2).sum(1))
    v_mag = torch.max(v_mag, v.new([1e-8]))
    v_mag = v_mag.view(batch, 1).expand(batch, v.shape[1])
    return v / v_mag


def cross_product(u, v):
    batch = u.shape[0]
    i = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
    j = u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]
    k = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    return torch.cat((i.view(batch, 1), j.view(batch, 1), k.view(batch, 1)), 1)


def robust_compute_rotation_matrix_from_ortho6d(poses):
    """6D-rotation -> 3x3 matrix (Zhou et al.)."""
    x_raw = poses[:, 0:3]
    y_raw = poses[:, 3:6]
    x = normalize_vector(x_raw)
    y = normalize_vector(y_raw)
    middle = normalize_vector(x + y)
    orthmid = normalize_vector(x - y)
    x = normalize_vector(middle + orthmid)
    y = normalize_vector(middle - orthmid)
    z = normalize_vector(cross_product(x, y))
    x = x.view(-1, 3, 1)
    y = y.view(-1, 3, 1)
    z = z.view(-1, 3, 1)
    return torch.cat((x, y, z), 2)


def _mjcf_link_meshes(
    xml_text: str,
    assets: dict | None,
    chain_links: set,
    is_visual: bool,
    model_path: str | None = None,
) -> dict:
    """Per-link (verts Nx3, faces Mx3) from an MJCF, read from the mujoco model
    and keyed by body == chain link."""
    import mujoco
    from collections import defaultdict

    mjm = (
        mujoco.MjModel.from_xml_path(model_path)
        if model_path
        else mujoco.MjModel.from_xml_string(xml_text, assets)
    )

    # Visual vs collision selection.
    #
    # ``is_visual=True`` uses the MuJoCo geom GROUP (Menagerie convention:
    # group 3 = collision, everything else = visual). This is robust across
    # sub-assemblies whose mesh *names* follow no shared convention — e.g. a
    # Franka arm's visual meshes are named ``link0_0`` (no "vis") while an
    # attached Allegro hand's are ``allegro_visual_*``; the old
    # name-substring heuristic silently dropped one or the other, so the hand
    # (or arm) disappeared. ``is_visual=False`` keeps the legacy name heuristic
    # so the alignment path (which loads collision meshes) is unchanged.
    def keep(name: str, group: int) -> bool:
        if is_visual:
            return group != 3                       # visual = any non-collision group
        # Collision: the legacy name heuristic UNION the explicit collision group.
        # The fr3v2_*/ur7e_* assets name every mesh "<link>_visual_0" and share it
        # between the group-2 visual geom and the group-3 collision geom, so the
        # name test alone dropped every hand mesh: the contact links disappeared
        # and alignment failed with "has no contact points". Adding group 3 is
        # byte-identical on every pre-existing embodiment (measured: delta +0 for
        # robotiq_2f85, franka_robotiq, franka_leap, franka_allegro,
        # linkerhand_l10_right) and recovers 17-26 meshes on each new one.
        return (not (name and "vis" in name)) or group == 3

    pv, pf, pn = defaultdict(list), defaultdict(list), defaultdict(int)
    for gid in range(mjm.ngeom):
        if int(mjm.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        did = int(mjm.geom_dataid[gid])
        if did < 0:
            continue
        mesh_name = mujoco.mj_id2name(mjm, int(mujoco.mjtObj.mjOBJ_MESH), did) or ""
        if not keep(mesh_name, int(mjm.geom_group[gid])):
            continue
        link = mujoco.mj_id2name(mjm, int(mujoco.mjtObj.mjOBJ_BODY), int(mjm.geom_bodyid[gid]))
        if link not in chain_links:
            continue
        vadr, vnum = int(mjm.mesh_vertadr[did]), int(mjm.mesh_vertnum[did])
        fadr, fnum = int(mjm.mesh_faceadr[did]), int(mjm.mesh_facenum[did])
        verts = np.asarray(mjm.mesh_vert[vadr:vadr + vnum], dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(mjm.mesh_face[fadr:fadr + fnum], dtype=np.int64).reshape(-1, 3)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(mjm.geom_quat[gid], dtype=np.float64))
        verts = verts @ R.reshape(3, 3).T + np.asarray(mjm.geom_pos[gid], dtype=np.float64)
        pf[link].append(faces + pn[link])
        pv[link].append(verts)
        pn[link] += len(verts)
    return {ln: (np.concatenate(pv[ln], 0), np.concatenate(pf[ln], 0)) for ln in pv}


def _urdf_link_meshes(model_path: str, chain_links: set) -> dict:
    """Per-link (verts Nx3, faces Mx3) from a URDF, using spaces.extrinsic.urdf_loader
    (visual <origin> baked into vertices)."""
    import trimesh as tm

    from spaces.extrinsic.urdf_loader import (
        _build_primitive_mesh,
        origin_to_matrix,
        parse_urdf,
    )

    model = parse_urdf(model_path)
    out = {}
    for name, link in model.links.items():
        if chain_links and name not in chain_links:
            continue
        if link.geom_kind == "mesh" and link.mesh_file:
            try:
                mesh = tm.load(link.mesh_file, force="mesh", process=False)
            except Exception as e:
                print(f"[cei] URDF mesh load failed for {name!r}: {e}")
                continue
            verts = np.asarray(mesh.vertices, dtype=np.float64) * np.asarray(link.mesh_scale, dtype=np.float64)
        elif link.geom_kind in ("box", "cylinder", "sphere"):
            mesh = _build_primitive_mesh(link.geom_kind, link.primitive_size)
            if mesh is None:
                continue
            verts = np.asarray(mesh.vertices, dtype=np.float64)
        else:
            continue
        faces = np.asarray(mesh.faces, dtype=np.int64)
        Tv = origin_to_matrix(link.mesh_origin_xyz, link.mesh_origin_rpy).astype(np.float64)
        verts = (np.c_[verts, np.ones(len(verts))] @ Tv.T)[:, :3]
        out[name] = (verts, faces)
    return out


def _read_ee_frame(path: str, ee_link: str | None, device):
    """(p_tcp, R_corr) of a declared grasp frame (see MujocoRobotModel.ee_canonical_frame)."""
    blob = json.load(open(path))
    if blob.get("link") != ee_link:
        raise ValueError(f"{path}: grasp frame given in link {blob.get('link')!r}, the embodiment's "
                         f"ee_link is {ee_link!r}")
    w, x, y, z = (float(v) for v in blob["quat"])
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    R = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    return (torch.tensor([float(v) for v in blob["pos"]], dtype=torch.float, device=device),
            torch.tensor(R, dtype=torch.float, device=device))


class MujocoRobotModel:
    """Differentiable MJCF robot exposing a contact-point functional representation."""

    def __init__(
        self,
        model_path: str | None = None,
        contact_points_path: str | None = None,
        penetration_points_path: str | None = None,
        n_surface_points: int = 0,
        is_visual: bool = True,
        device: str = "cpu",
        model_format: str | None = None,
        mjcf_path: str | None = None,
        ee_link: str | None = None,
        ee_frame_path: str | None = None,
    ):
        import pytorch_kinematics as pk
        import trimesh as tm
        from torchsdf import compute_sdf, index_vertices_by_faces

        self.device = device
        self.is_visual = is_visual
        self.ee_link = ee_link       # end-effector reference link name (for CEI ee_pose loss)
        model_path = model_path or mjcf_path
        if model_path is None:
            raise ValueError("model_path (URDF .urdf or MJCF .xml) is required.")
        self.model_path = str(Path(model_path).expanduser().resolve())
        self.mjcf_path = self.model_path  # back-compat alias

        ext = Path(self.model_path).suffix.lower()
        fmt = (model_format or ("urdf" if ext == ".urdf" else "mjcf")).lower()
        self.model_format = fmt

        # --- Kinematic chain + per-link meshes (format-aware) ---
        if fmt == "urdf":
            with open(self.model_path, "rb") as f:
                self.chain = pk.build_chain_from_urdf(f.read()).to(dtype=torch.float, device=device)
            chain_links = set(self.chain.get_link_names())
            per_link_geom = _urdf_link_meshes(self.model_path, chain_links)
        else:
            # MJCF: pytorch_kinematics>=0.7 parses via mujoco.from_xml_string.
            # Let MuJoCo resolve meshdir from the MJCF directory directly;
            # passing an assets dict breaks when distinct subdirs contain the
            # same basename (e.g. Allegro visual/collision link_tip.obj).
            mjcf_dir = Path(self.model_path).parent
            xml_text = Path(self.model_path).read_text()
            old_cwd = os.getcwd()
            try:
                os.chdir(mjcf_dir)
                self.chain = pk.build_chain_from_mjcf(xml_text).to(dtype=torch.float, device=device)
            finally:
                os.chdir(old_cwd)
            chain_links = set(self.chain.get_link_names())
            per_link_geom = _mjcf_link_meshes(
                xml_text,
                None,
                chain_links,
                is_visual,
                model_path=self.model_path,
            )

        self.n_dofs = len(self.chain.get_joint_parameter_names())
        print(f"DoFs: {self.n_dofs}  (format={fmt}, mesh links={len(per_link_geom)})")

        contact_points = json.load(open(contact_points_path)) if contact_points_path else None
        penetration_points = json.load(open(penetration_points_path)) if penetration_points_path else None

        self.mesh = {}
        areas = {}
        for link_name, (verts_np, faces_np) in per_link_geom.items():
            link_vertices = torch.tensor(verts_np, dtype=torch.float, device=device)
            link_faces = torch.tensor(faces_np, dtype=torch.long, device=device)
            contact_candidates = (
                torch.tensor(contact_points[link_name], dtype=torch.float32, device=device).reshape(-1, 3)
                if contact_points and link_name in contact_points
                else torch.empty((0, 3), dtype=torch.float, device=device)
            )
            # Penetration JSON rows may be [x,y,z] (legacy; default radius
            # ``_DEFAULT_PEN_RADIUS``) or [x,y,z,r].
            if penetration_points and link_name in penetration_points:
                pen_rows = np.asarray(penetration_points[link_name], dtype=np.float32).reshape(-1, 4) \
                    if all(len(p) == 4 for p in penetration_points[link_name]) \
                    else np.concatenate(
                        [np.asarray(penetration_points[link_name], dtype=np.float32).reshape(-1, 3),
                         np.full((len(penetration_points[link_name]), 1), _DEFAULT_PEN_RADIUS, dtype=np.float32)],
                        axis=1,
                    )
                penetration_keypoints = torch.tensor(pen_rows[:, :3], dtype=torch.float32, device=device)
                penetration_radii = torch.tensor(pen_rows[:, 3], dtype=torch.float32, device=device)
            else:
                penetration_keypoints = torch.empty((0, 3), dtype=torch.float, device=device)
                penetration_radii = torch.empty((0,), dtype=torch.float, device=device)
            self.mesh[link_name] = {
                "vertices": link_vertices,
                "faces": link_faces,
                "contact_candidates": contact_candidates,
                "penetration_keypoints": penetration_keypoints,
                "penetration_radii": penetration_radii,
            }
            link_face_verts = index_vertices_by_faces(link_vertices, link_faces)
            self.mesh[link_name]["face_verts"] = link_face_verts
            if contact_candidates.shape[0] == 0:
                self.mesh[link_name]["normals"] = torch.empty((0, 3), dtype=torch.float, device=device)
            else:
                # Each contact point's "direction" is the surface normal at that
                # point. Contact points authored on the mesh surface make the
                # SDF gradient (closest-point -> query) degenerate (~0), so use
                # the geometric normal of the nearest triangle instead
                # (rtree-free; trimesh.nearest.on_surface requires rtree).
                tmesh = tm.Trimesh(
                    link_vertices.detach().cpu().numpy(),
                    link_faces.detach().cpu().numpy(),
                    process=False,
                )
                face_normals = torch.tensor(
                    np.asarray(tmesh.face_normals, dtype=np.float32), device=device
                )  # (F, 3) unit outward triangle normals
                centroids = link_vertices[link_faces].mean(dim=1)  # (F, 3)
                nearest = torch.cdist(contact_candidates, centroids).argmin(dim=1)  # (n,)
                nrm = face_normals[nearest]
                # Orient each normal OUTWARD (away from the link mesh centroid).
                # Robot meshes often have inconsistent triangle winding, so the
                # raw face normal can point inward for some triangles — which
                # showed up as flipped normals in the functional visualizer and,
                # worse, corrupted the directional-similarity term used in
                # alignment. Contact points sit on convex pads / fingertips, so
                # "away from the centroid" is the correct surface/contact
                # direction. (All coords are link-local here, so this is frame-
                # consistent; normals are rotated to world at query time.)
                link_centroid = link_vertices.mean(dim=0, keepdim=True)   # (1, 3)
                outward = contact_candidates - link_centroid              # (n, 3)
                flip = (nrm * outward).sum(dim=1, keepdim=True) < 0
                nrm = torch.where(flip, -nrm, nrm)
                norm_len = nrm.norm(dim=1, keepdim=True)
                self.mesh[link_name]["normals"] = torch.where(
                    norm_len > 1e-9, nrm / norm_len.clamp_min(1e-9), torch.zeros_like(nrm)
                )
            areas[link_name] = tm.Trimesh(link_vertices.cpu().numpy(), link_faces.cpu().numpy()).area.item()

        # Joint limits (pytorch_kinematics>=0.7 API).
        lower, upper = self.chain.get_joint_limits()
        self.joints_names = list(self.chain.get_joint_parameter_names())
        self.joints_lower = torch.as_tensor(lower, dtype=torch.float, device=device)
        self.joints_upper = torch.as_tensor(upper, dtype=torch.float, device=device)

        # Optional surface-point sampling (needs pytorch3d).
        if n_surface_points > 0 and sum(areas.values()) > 0:
            import pytorch3d.ops
            import pytorch3d.structures

            total_area = sum(areas.values())
            num_samples = dict(
                (ln, int(areas[ln] / total_area * n_surface_points)) for ln in self.mesh
            )
            num_samples[list(num_samples.keys())[0]] += n_surface_points - sum(num_samples.values())
            for ln in self.mesh:
                if num_samples[ln] == 0 or self.mesh[ln]["vertices"].numel() == 0 or self.mesh[ln]["faces"].numel() == 0:
                    self.mesh[ln]["surface_points"] = torch.zeros((0, 3), dtype=torch.float, device=device)
                    continue
                m = pytorch3d.structures.Meshes(self.mesh[ln]["vertices"].unsqueeze(0), self.mesh[ln]["faces"].unsqueeze(0))
                dense = pytorch3d.ops.sample_points_from_meshes(m, num_samples=100 * num_samples[ln])
                sp = pytorch3d.ops.sample_farthest_points(dense, K=num_samples[ln])[0][0]
                self.mesh[ln]["surface_points"] = sp.to(dtype=torch.float, device=device)
        else:
            for ln in self.mesh:
                self.mesh[ln]["surface_points"] = torch.zeros((0, 3), dtype=torch.float, device=device)

        # Indexing.
        self.link_name_to_link_index = dict(zip(list(self.mesh), range(len(self.mesh))))
        self.contact_candidates = [self.mesh[ln]["contact_candidates"] for ln in self.mesh]
        self.global_index_to_link_index = sum([[i] * len(c) for i, c in enumerate(self.contact_candidates)], [])
        self.contact_candidates = torch.cat(self.contact_candidates, dim=0)
        self.global_index_to_link_index = torch.tensor(self.global_index_to_link_index, dtype=torch.long, device=device)
        self.n_contact_candidates = self.contact_candidates.shape[0]

        self.penetration_keypoints = [self.mesh[ln]["penetration_keypoints"] for ln in self.mesh]
        self.penetration_radii = [self.mesh[ln]["penetration_radii"] for ln in self.mesh]
        self.global_index_to_link_index_penetration = sum([[i] * len(k) for i, k in enumerate(self.penetration_keypoints)], [])
        self.penetration_keypoints = torch.cat(self.penetration_keypoints, dim=0)
        self.penetration_radii = torch.cat(self.penetration_radii, dim=0)
        self.global_index_to_link_index_penetration = torch.tensor(self.global_index_to_link_index_penetration, dtype=torch.long, device=device)
        self.n_keypoints = self.penetration_keypoints.shape[0]

        self.robot_ctrl = None
        self.contact_point_indices = None
        self.global_translation = torch.zeros((3,), dtype=torch.float, device=device).unsqueeze(0)
        self.global_rotation = torch.eye(3, dtype=torch.float, device=device).unsqueeze(0)
        self.current_status = None
        self.contact_points = None
        self._ee_canonical = None    # lazily derived (p_tcp, R_corr); see below
        if ee_frame_path:            # a declared grasp frame (embodiments.ee_frame_path)
            self._ee_canonical = _read_ee_frame(ee_frame_path, ee_link, device)

    # ------------------------------------------------------------------ #
    # Canonical end-effector frame
    # ------------------------------------------------------------------ #
    def ee_canonical_frame(self):
        """Canonical end-effector frame, expressed in ``ee_link``'s own frame.

        Returns ``(p_tcp, R_corr)`` — a constant ``(3,)`` offset and ``(3, 3)``
        rotation — so that for any pose::

            R_canonical = R_world_ee_link @ R_corr
            p_canonical = p_world_ee_link + R_world_ee_link @ p_tcp

        **Why this exists.** ``ee_link`` names a vendor's hand-base/flange body,
        and those link frames do NOT share an axis convention across
        embodiments: Franka's ``attachment`` z points along the approach
        direction, while e.g. ``xhand_right_hand_link`` and
        ``leaphand_palm_lower`` are rotated relative to it. Comparing two raw
        link rotations across embodiments therefore measures the *convention
        difference*, not the physical disagreement — so driving that comparison
        to zero can flip the hand upside down (measured: matching xhand's raw
        frame to Franka's put its approach direction 153 deg off), while a
        correctly-posed hand can report a ~170 deg "error".

        The canonical frame is instead derived from geometry that IS comparable,
        the per-embodiment authored contact points
        (``configs/cei/<name>/contact_points.json``), evaluated at a neutral
        reference pose:

        * ``p_tcp``  — contact-cloud centroid: the tool centre point, i.e. where
          the fingers actually work. Comparing TCPs rather than flanges matters
          because hands differ in length (measured: 175-263 mm of fingertip
          offset between the Robotiq gripper and a retargeted xhand).
        * ``+z``     — approach axis, ``ee_link`` origin -> TCP.
        * ``+x``     — the contact cloud's principal spread axis (finger
          separation), orthogonalised against z; ``+y`` completes the frame.

        The SIGN of the spread axis is arbitrary (PCA has no preferred sign, and
        a two-finger gripper is genuinely symmetric under a 180 deg roll about
        its approach axis), so consumers must treat ``R_corr`` as defined up to
        that roll — :meth:`ee_canonical_roll_symmetry` gives the alternative.

        Returns ``None`` if the embodiment declares no ``ee_link`` or has no
        contact points (nothing to derive a convention from).

        An embodiment may declare the frame instead (``configs/cei/<name>/ee_frame.json``,
        :func:`spaces.cei.embodiments.ee_frame_path`), for a hand whose natural grasp is not
        along its own axis; that frame is returned as is."""
        if self._ee_canonical is not None:
            return self._ee_canonical
        if self.ee_link is None or self.n_contact_candidates == 0:
            return None
        # Neutral reference pose: zeros clamped into the joint limits, so the
        # hand is in a valid, deterministic configuration on every embodiment.
        ref = torch.zeros((1, self.n_dofs), dtype=torch.float, device=self.device)
        ref = ref.clamp(self.joints_lower.unsqueeze(0), self.joints_upper.unsqueeze(0))
        status = self.chain.forward_kinematics(ref)
        T_ee = status[self.ee_link].get_matrix()[0]                     # (4, 4)
        R_ee, p_ee = T_ee[:3, :3], T_ee[:3, 3]
        pts = []
        for link_name in self.mesh:
            cc = self.mesh[link_name]["contact_candidates"]
            if cc.shape[0] == 0:
                continue
            T_l = status[link_name].get_matrix()[0]
            p_root = cc @ T_l[:3, :3].T + T_l[:3, 3]                   # link-local -> root
            pts.append((p_root - p_ee) @ R_ee)                          # root -> ee_link frame
        if not pts:
            return None
        P = torch.cat(pts, dim=0)                                       # (n, 3) in ee frame
        p_tcp = P.mean(dim=0)
        z = p_tcp / p_tcp.norm().clamp_min(1e-9)
        if p_tcp.norm() < 1e-6:
            # TCP coincides with the link origin — no approach axis to derive.
            return None
        spread = torch.linalg.svd(P - p_tcp, full_matrices=False)[2][0]  # 1st principal axis
        x = spread - (spread @ z) * z
        if x.norm() < 1e-6:      # spread axis parallel to approach: any perpendicular
            basis = torch.eye(3, dtype=P.dtype, device=P.device)
            x = basis[int(z.abs().argmin())]
            x = x - (x @ z) * z
        x = x / x.norm().clamp_min(1e-9)
        y = torch.linalg.cross(z, x)
        R_corr = torch.stack([x, y, z], dim=1)                          # columns
        self._ee_canonical = (p_tcp.detach(), R_corr.detach())
        return self._ee_canonical

    @staticmethod
    def ee_canonical_roll_symmetry(R_corr):
        """``R_corr`` rolled 180 deg about its approach (+z) axis.

        The canonical frame's spread axis has an arbitrary sign, so a consumer
        comparing two embodiments' canonical rotations should accept whichever
        of ``R_corr`` / this variant agrees better, rather than penalising a
        convention choice."""
        flip = torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=R_corr.dtype,
                                       device=R_corr.device))
        return R_corr @ flip

    def flip_ee_canonical_roll(self):
        """Use the other admissible sign of the canonical spread axis from now on (the
        frame rolled 180 deg about its approach axis), for a caller that has fixed the
        sign from a declared correspondence (see align_dataset)."""
        p_tcp, R_corr = self.ee_canonical_frame()
        self._ee_canonical = (p_tcp, self.ee_canonical_roll_symmetry(R_corr))

    def set_parameters(self, robot_ctrl, contact_point_indices=None):
        assert robot_ctrl.shape[1] == self.n_dofs, "robot_ctrl should have n_dofs"
        self.robot_ctrl = robot_ctrl
        if self.robot_ctrl.requires_grad:
            self.robot_ctrl.retain_grad()
        self.current_status = self.chain.forward_kinematics(self.robot_ctrl)
        if contact_point_indices is not None:
            self.contact_point_indices = contact_point_indices
            batch_size, n_contact = contact_point_indices.shape
            self.contact_points = self.contact_candidates[self.contact_point_indices]
            link_indices = self.global_index_to_link_index[self.contact_point_indices]
            transforms = torch.zeros(batch_size, n_contact, 4, 4, dtype=torch.float, device=self.device)
            for link_name in self.mesh:
                mask = link_indices == self.link_name_to_link_index[link_name]
                cur = self.current_status[link_name].get_matrix().unsqueeze(1).expand(batch_size, n_contact, 4, 4)
                transforms[mask] = cur[mask]
            self.contact_points = torch.cat([self.contact_points, torch.ones(batch_size, n_contact, 1, dtype=torch.float, device=self.device)], dim=2)
            self.contact_points = (transforms @ self.contact_points.unsqueeze(3))[:, :, :3, 0]
            self.contact_points = self.contact_points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)

    def self_penetration(self):
        batch_size = self.robot_ctrl.shape[0]
        points = self.penetration_keypoints.clone().repeat(batch_size, 1, 1)
        link_indices = self.global_index_to_link_index_penetration.clone().repeat(batch_size, 1)
        transforms = torch.zeros(batch_size, self.n_keypoints, 4, 4, dtype=torch.float, device=self.device)
        for link_name in self.mesh:
            mask = link_indices == self.link_name_to_link_index[link_name]
            cur = self.current_status[link_name].get_matrix().unsqueeze(1).expand(batch_size, self.n_keypoints, 4, 4)
            transforms[mask] = cur[mask]
        points = torch.cat([points, torch.ones(batch_size, self.n_keypoints, 1, dtype=torch.float, device=self.device)], dim=2)
        points = (transforms @ points.unsqueeze(3))[:, :, :3, 0]
        points = points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        dis = (points.unsqueeze(1) - points.unsqueeze(2) + 1e-13).square().sum(3).sqrt()
        dis = torch.where(dis < 1e-6, 1e6 * torch.ones_like(dis), dis)
        # Per-pair penetration threshold = r_i + r_j (broadcast outer sum of
        # the per-point radii). Falls back to 2 * _DEFAULT_PEN_RADIUS when
        # radii are missing.
        r = self.penetration_radii.unsqueeze(0).expand(batch_size, -1)
        thresh = r.unsqueeze(2) + r.unsqueeze(1)
        dis = thresh - dis
        E_spen = torch.where(dis > 0, dis, torch.zeros_like(dis))
        return E_spen.sum((1, 2))

    def get_surface_points(self):
        points = []
        batch_size = self.robot_ctrl.shape[0]
        for link_name in self.mesh:
            n_surface_points = self.mesh[link_name]["surface_points"].shape[0]
            points.append(self.current_status[link_name].transform_points(self.mesh[link_name]["surface_points"]))
            if 1 < batch_size != points[-1].shape[0]:
                points[-1] = points[-1].expand(batch_size, n_surface_points, 3)
        points = torch.cat(points, dim=-2).to(self.device)
        return points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)

    def get_contact_candidates(self):
        points, normals = [], []
        batch_size = self.robot_ctrl.shape[0]
        for link_name in self.mesh:
            cp = self.current_status[link_name].transform_points(self.mesh[link_name]["contact_candidates"].unsqueeze(0))
            points.append(cp)
            nm = self.current_status[link_name].transform_normals(self.mesh[link_name]["normals"].unsqueeze(0))
            normals.append(nm)
            if 1 < batch_size != points[-1].shape[0]:
                points[-1] = points[-1].repeat(batch_size, 1, 1)
                normals[-1] = normals[-1].repeat(batch_size, 1, 1)
        points = torch.cat(points, dim=-2).to(self.device)
        points = points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        normals = torch.cat(normals, dim=-2).to(self.device)
        normals = normals @ self.global_rotation.transpose(1, 2)
        return torch.cat([points, normals], dim=-1)

    def get_functional_representation(self):
        return self.get_contact_candidates()

    def get_plotly_data(self, i, opacity=0.5, color="lightblue", with_contact_points=False, pose=None):
        import plotly.graph_objects as go

        if pose is not None:
            pose = np.array(pose, dtype=np.float32)
        data = []
        for link_name in self.mesh:
            v = self.current_status[link_name].transform_points(self.mesh[link_name]["vertices"])
            if len(v.shape) == 3:
                v = v[i]
            v = v @ self.global_rotation[i].T + self.global_translation[i]
            v = v.detach().cpu()
            f = self.mesh[link_name]["faces"].detach().cpu()
            if pose is not None:
                v = v @ pose[:3, :3].T + pose[:3, 3]
            if f.shape[0] > 0:
                data.append(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], color=color, opacity=opacity))
        if with_contact_points:
            contact_points = self.contact_points[i].detach().cpu()
            if pose is not None:
                contact_points = contact_points @ pose[:3, :3].T + pose[:3, 3]
            data.append(go.Scatter3d(x=contact_points[:, 0], y=contact_points[:, 1], z=contact_points[:, 2], mode="markers", marker=dict(color="red", size=5)))
        return data
