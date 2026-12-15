#!/usr/bin/env python3
"""CPU tests for the simulation test bed (src/spaces/sim).

Nothing here renders or touches a GPU: MuJoCo models are compiled and stepped on the
CPU only. Checks:

  * the gripper opening table is monotonic and inverts the aligner's settle procedure;
  * the ground-truth extrinsics follow the pipeline's OpenCV convention (a camera's
    look-at point projects to the principal point);
  * task layouts are a pure function of the seed and stay inside the workspace;
  * evaluation seeds never collide with collection seeds;
  * spaces.sim.eval maps joints by name, not position;
  * spaces.sim.convert's episode view hands the dataset tools exactly the chosen episodes
    and skips a crashed collection's .staging/;
  * the UR7e-XHand's reference appearance swaps visual geoms only (physics identical) and
    is the same in the eval scene and in convert's target render (skipped when the
    appearance files are absent);
  * a dexterous source (xarm7_dex3-1): its CEI episode records (the Franka's unchanged),
    named source joints, the declared finger correspondence, fixed groups and the init roll.

Run:  python tests/test_sim.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np  # noqa: E402

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if not cond:
        raise AssertionError(msg)
    _passed += 1


def test_gripper_table() -> None:
    from spaces.sim.robots import gripper_opening_table, opening_from_driver

    openings, angles = gripper_opening_table()
    check(np.all(np.diff(angles) >= -1e-9), "driver angle must not decrease as the command closes")
    for o in (0.0, 0.25, 0.5, 0.75, 1.0):
        a = float(np.interp(o, openings, angles))
        check(abs(opening_from_driver(a) - o) < 0.03, f"opening {o} does not round-trip ({a})")


def test_camera_convention() -> None:
    from spaces.sim.scene import EXTERIOR_CAMERAS, SimScene

    scene = SimScene("franka_robotiq", "cube_in_bowl", wrist_camera=False)
    for cam in EXTERIOR_CAMERAS:
        rec = scene.extrinsic_record(cam.name)
        T = np.asarray(rec["T_cam_in_urdf_root"], dtype=float)
        k = rec["intrinsics"]
        p_cam = np.linalg.inv(T) @ np.r_[np.asarray(cam.lookat, dtype=float), 1.0]
        check(p_cam[2] > 0, f"{cam.name}: look-at point behind the camera (OpenCV +z forward)")
        u = k["fx"] * p_cam[0] / p_cam[2] + k["cx"]
        v = k["fy"] * p_cam[1] / p_cam[2] + k["cy"]
        check(abs(u - k["cx"]) < 1.0 and abs(v - k["cy"]) < 1.0,
              f"{cam.name}: look-at projects to ({u:.1f}, {v:.1f}), not the principal point")
        check(rec["fit_stats"]["mode"] == "ground_truth_sim", "extrinsic must say it is exact")
        # every corner of the object workspace is in the picture
        from spaces.sim.tasks import WORKSPACE_X, WORKSPACE_Y
        for x in WORKSPACE_X:
            for y in WORKSPACE_Y:
                q = np.linalg.inv(T) @ np.r_[x, y, 0.0, 1.0]
                u, v = k["fx"] * q[0] / q[2] + k["cx"], k["fy"] * q[1] / q[2] + k["cy"]
                check(q[2] > 0 and 0 <= u < 640 and 0 <= v < 480,
                      f"{cam.name}: workspace corner ({x}, {y}) out of the picture ({u:.0f}, {v:.0f})")
    check(EXTERIOR_CAMERAS[0].pos == (0.48, -1.12, 0.74) and EXTERIOR_CAMERAS[1].pos == (1.25, 0.62, 0.62),
          "ext1 beside the robot and ext2 across the table, placed like DROID's")
    check(int(scene.model.light_castshadow.sum()) == 0, "a light of the scene casts shadows")


def test_layouts() -> None:
    from spaces.sim.tasks import TASKS, get_task

    for name in TASKS:
        task = get_task(name)
        a = task.sample_layout(np.random.default_rng(7))
        b = task.sample_layout(np.random.default_rng(7))
        c = task.sample_layout(np.random.default_rng(8))
        check(all(np.allclose(a[k][0], b[k][0]) for k in a), f"{name}: layout not seed-determined")
        check(any(not np.allclose(a[k][0], c[k][0]) for k in a), f"{name}: seeds 7 and 8 coincide")
        for body, (pos, _) in a.items():
            check(0.30 <= pos[0] <= 0.72 and -0.32 <= pos[1] <= 0.32,
                  f"{name}: {body} at {pos[:2]} outside the workspace")


def test_seed_ranges() -> None:
    from spaces.sim.collect import DEFAULT_TASKS, SEED_STRIDE, TASK_INDEX
    from spaces.sim.eval import EVAL_SEED0, eval_seed

    top_collect = SEED_STRIDE * len(DEFAULT_TASKS)          # seed0 = 0, any episode count
    check(EVAL_SEED0 > top_collect, "evaluation seeds must sit above every collection seed")
    seen = {eval_seed(t, k) for t in DEFAULT_TASKS for k in range(1000)}
    check(len(seen) == 1000 * len(DEFAULT_TASKS), "evaluation seeds collide across tasks")
    check(eval_seed("stack_cubes", 0) == EVAL_SEED0 + SEED_STRIDE * TASK_INDEX["stack_cubes"],
          "evaluation seed layout changed")


def test_joint_map() -> None:
    from spaces.sim.eval import JointMap
    from spaces.sim.robots import get_robot

    names = list(get_robot("ur7e_xhand").state_joints)
    data_order = names[3:] + names[:3]
    jm = JointMap(data_order, tuple(names))
    x = np.arange(len(names), dtype=float)                  # value i belongs to data_order[i]
    s = jm.to_scene(x)
    check(all(s[i] == data_order.index(n) for i, n in enumerate(names)), "mapped by position")
    check(np.allclose(jm.to_data(s), x), "to_data does not invert to_scene")
    try:
        JointMap(names[:-1] + ["not_a_joint"], tuple(names))
    except ValueError:
        check(True, "")
    else:
        check(False, "a foreign joint name must be refused")


def test_episode_view() -> None:
    from spaces.masking.obtain_mask import find_cei_episodes
    from spaces.sim.convert import episode_view, find_episodes

    tmp = Path(tempfile.mkdtemp())
    try:
        cei = tmp / "toy_cei"
        for ep in ("a_0000000", "b_0000001", "c_0000002", ".staging/x_9"):
            inner = cei / ep / Path(ep).name
            inner.mkdir(parents=True)
            (inner / f"{Path(ep).name}.json").write_text(json.dumps({"fps": 15}))
            for v in ("ext1.mp4", "ext2.mp4", "wrist1.mp4"):
                (inner / v).write_bytes(b"\0")
        eps = find_episodes(cei)
        check([e.stem for e in eps] == ["a_0000000", "b_0000001", "c_0000002"],
              f"find_episodes must skip .staging: {[e.stem for e in eps]}")
        view = episode_view(cei, eps[1::2], tmp / "view")
        found = find_cei_episodes(view)
        check([p.name for p in found] == ["b_0000001"], f"view holds {found}")
        rel = found[0].relative_to(view.resolve())
        check(str(rel) == "b_0000001/b_0000001", f"view breaks the relative path: {rel}")
        check((found[0] / "ext1.mp4").resolve() == (cei / rel / "ext1.mp4").resolve(),
              "view must link the real videos")
    finally:
        shutil.rmtree(tmp)


def test_reference_appearance() -> None:
    """The UR7e-XHand's reference appearance swaps visual geoms only.

    Physics (bodies, inertia, colliding geoms in order, joints, actuators) must be
    identical to the model without it, or retargeted trajectories would replay
    differently; the added geoms must be group 2 (hidden by hide_robot, in the robot
    mask) and never collide; and the eval scene and convert's target render must carry
    the same robot visuals.
    """
    from spaces.sim import appearance as A

    if not A.appearance_path().is_file():
        print(f"  (skipped test_reference_appearance: {A.appearance_path()} missing)")
        return
    import mujoco as mj

    from spaces.rendering import render_sim
    from spaces.sim.scene import SimScene

    def scene(reference: bool):
        saved = A.TARGETS
        A.TARGETS = saved if reference else ()
        try:
            return SimScene("ur7e_xhand", "stack_cubes", wrist_camera=False)
        finally:
            A.TARGETS = saved

    def physics(m):
        live = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        return (np.r_[m.body_mass, m.body_inertia.ravel(), m.body_ipos.ravel(), m.body_iquat.ravel()],
                [(mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g), int(m.geom_type[g]), *m.geom_size[g],
                  *m.geom_pos[g], *m.geom_quat[g], *m.geom_friction[g]) for g in live],
                np.r_[m.dof_damping, m.dof_armature, m.actuator_gainprm[:, 0], m.actuator_biasprm[:, :3].ravel()])

    def visuals(m, root):
        bodies = {b for b in range(m.nbody) if m.body_rootid[b] == root}
        return {mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g): g for g in range(m.ngeom)
                if m.geom_bodyid[g] in bodies and m.geom_group[g] == 2}

    new, old = scene(True), scene(False)
    po, pn = physics(old.model), physics(new.model)
    check(np.array_equal(po[0], pn[0]), "appearance changed body mass / inertia")
    check(po[1] == pn[1], "appearance changed the colliding geoms or their order")
    check(np.array_equal(po[2], pn[2]), "appearance changed joints / actuators")
    vis = visuals(new.model, new.root_id)
    app, _ = A.load_reference_appearance()
    expected = {f"ur7e_{part}_{p['material']}_visual" for part, ps in app["ur7e"]["parts"].items() for p in ps}
    expected |= {f"xhand_v13_{link}_visual" for link in app["xhand"]["links"]}
    check(len(expected) == 50 and expected <= set(vis),
          f"reference parts missing from the eval scene: {sorted(expected - set(vis))[:5]}")
    check(all(new.model.geom_contype[g] == 0 and new.model.geom_conaffinity[g] == 0 for g in vis.values()),
          "a robot visual geom collides")
    check(new.double_sided, "the XHand's open meshes need face culling off")

    T = np.eye(4)
    quat = render_sim.matrix_to_quat_wxyz(render_sim.opencv_R_to_mujoco(T[:3, :3]))
    tmp = render_sim.mjcf_with_camera(_REPO_ROOT / "assets/ur7e_xhand/mjcf/ur7e_xhand.xml", T[:3, 3],
                                      quat, 58.0, sim_appearance=False)
    try:
        spec = mj.MjSpec.from_file(str(tmp))
        A.reference_appearance_hook("ur7e_xhand")(spec)
        rm = spec.compile()
    finally:
        tmp.unlink(missing_ok=True)
    rvis = visuals(rm, mj.mj_name2id(rm, mj.mjtObj.mjOBJ_BODY, "base_link"))
    check(set(rvis) == set(vis), "convert's target render and the eval scene differ in robot visuals")
    same = all(np.array_equal(rm.geom_pos[rvis[n]], new.model.geom_pos[vis[n]])
               and np.array_equal(rm.mat_rgba[rm.geom_matid[rvis[n]]], new.model.mat_rgba[new.model.geom_matid[vis[n]]])
               for n in vis)
    check(same, "robot visual poses / colours differ between convert's render and the eval scene")


def test_native_collector() -> None:
    """spaces.sim.collect_robot: for each dexterous robot (xArm7-Dex3-1, UR7e-XHand) the hand
    synergy is valid, the ready pose points the TCP down, the scripted expert completes each
    task (physics only), and the measured closure reads ~0.5 holding the 45 mm cube."""
    import mujoco as mj

    from spaces.sim.collect_robot import Aperture, HandPickPlaceExpert, _scene, synergy

    for robot in ("xarm7_dex3-1", "ur7e_xhand"):
        s = _scene(robot, "cube_in_bowl")
        lo_hi = np.array([s.model.jnt_range[mj.mj_name2id(s.model, mj.mjtObj.mjOBJ_JOINT, j)]
                          for j in s.robot.hand_joints])
        op, cl = synergy(s.robot)
        check(np.all((op >= lo_hi[:, 0]) & (op <= lo_hi[:, 1]) & (cl >= lo_hi[:, 0]) & (cl <= lo_hi[:, 1])),
              f"{robot}: hand synergy outside the joint ranges")
        s.reset(0)
        check(s.tcp_pose()[1][2, 2] < -0.999, f"{robot}: ready pose, the TCP must point straight down")
        for task, seed in (("cube_in_bowl", 0), ("stack_cubes", 100000), ("can_on_plate", 200000)):
            sc = _scene(robot, task)
            rng = sc.reset(seed, home_noise=0.03)
            ex = HandPickPlaceExpert(sc, rng)
            sc.set_robot_state(np.r_[sc.robot_state()[: len(sc.robot.arm_joints)], ex.open], settle_steps=100)
            ap, held = (Aperture(sc, ex.open), []) if task == "cube_in_bowl" else (None, None)
            while (t := ex.act()) is not None:
                sc.step(t)
                if ap is not None and ex.grip > 0.99:
                    held.append(ap.closure(sc))
            check(ex.failure is None and sc.task.success(sc)["success"],
                  f"{robot}: native expert failed {task} seed {seed}")
            if ap is not None:
                check(0.45 < float(np.median(held)) < 0.6,
                      f"{robot}: closure holding the cube {np.median(held):.3f} (Robotiq: 0.52)")

    from spaces.sim.collect_robot import move_extras

    # The UR7e-XHand's TCP site (added for the native expert) changes neither its physics nor
    # what the cameras see (group 5 is not rendered): the eval and replay scenes must be the
    # ones every earlier result was produced in.
    import dataclasses

    from spaces.sim.robots import get_robot
    from spaces.sim.scene import SimScene

    ux = get_robot("ur7e_xhand")
    runs = []
    for spec in (dataclasses.replace(ux, tcp_body=None, tcp_pos=None, tcp_quat=None), ux):
        sc = SimScene(spec, "can_on_plate", wrist_camera=False)
        sc.reset(5_000_000)
        q0, out = sc.robot_state().copy(), []
        for k in range(40):
            sc.step(q0 + 0.05 * np.sin(0.1 * k + np.arange(len(q0))))
            out.append(sc.data.qpos.copy())
        runs.append(np.array(out))
    check(np.array_equal(runs[0], runs[1]), "ur7e_xhand physics changed by the TCP site")
    check(int(sc.model.site_group[sc.tcp_site]) == 5, "ur7e_xhand TCP site must be in the hidden group 5")

    tmp = Path(tempfile.mkdtemp(prefix="spaces_extras_"))
    try:
        att = {}
        for s_ in (5, 1, 3, 2):
            name = f"cube_in_bowl_{s_:07d}"
            (tmp / "r" / name / name).mkdir(parents=True)
            att[("cube_in_bowl", s_)] = {"task": "cube_in_bowl", "seed": s_, "episode": name, "success": s_ != 2}
        check(move_extras(tmp, "r", att, 2, ["cube_in_bowl"]) == 1, "one extra success to move")
        check(sorted(p.name for p in (tmp / "r").iterdir()) == ["cube_in_bowl_0000001", "cube_in_bowl_0000002",
                                                              "cube_in_bowl_0000003"], "kept the first 2 successes by seed")
        check((tmp / "_extra" / "r" / "cube_in_bowl_0000005").is_dir(), "extra moved to _extra")
    finally:
        shutil.rmtree(tmp)


def test_hand_source() -> None:
    """A dexterous robot as the SPACES SOURCE (xarm7_dex3-1 -> ur7e_xhand): its episode
    records, the alignment's inputs from them, and the declared finger correspondence."""
    import torch

    from spaces.cei.align_dataset import (_ChamferEmdSim, _canonical_group_layout,
                                        _fix_roll_from_correspondence, _source_ctrl_from_named)
    from spaces.cei.cross_embodiment_interface import SequentialCEI
    from spaces.cei.embodiments import embodiment_params, load_pair_correspondence
    from spaces.cei.similarities import (directional_chamfer_distance,
                                       grouped_directional_chamfer_distance, link_group_indices)
    from spaces.sim.collect_robot import HandEpisodeWriter, move_extras, synergy_closure
    from spaces.sim.recorder import EpisodeWriter

    # closure along the synergy: 0 at the open pose, 1 at the closed one, clipped
    op, cl = np.array([0.0, 0.2, -0.3]), np.array([0.0, 1.0, -1.1])
    check(synergy_closure(op, op, cl) == 0.0 and synergy_closure(cl, op, cl) == 1.0, "closure ends")
    check(abs(synergy_closure(0.5 * (op + cl), op, cl) - 0.5) < 1e-12, "closure midpoint")
    check(synergy_closure(op - 0.5 * (cl - op), op, cl) == 0.0
          and synergy_closure(cl + 0.5 * (cl - op), op, cl) == 1.0, "closure clipped")

    # a named source vector is reordered into the model's joint order, and must match it
    q = np.array([[1.0, 2.0, 3.0]])
    check(np.allclose(_source_ctrl_from_named(q, ["b", "c", "a"], ["a", "b", "c"]), [[3.0, 1.0, 2.0]]),
          "named source columns reordered by name")
    for bad in (["b", "c"], ["a", "b", "c", "d"], ["a", "a", "c"]):
        try:
            _source_ctrl_from_named(np.zeros((1, len(bad))), bad, ["a", "b", "c"])
            check(False, f"mismatched source joints {bad} accepted")
        except SystemExit:
            check(True, "")

    # the declared correspondence
    pair = load_pair_correspondence("xarm7_dex3-1", "ur7e_xhand")
    check([n for n, _, _ in pair] == ["thumb", "index_middle", "ring_little"], f"pair entries {pair}")
    check(dict((n, (s, t)) for n, s, t in pair)["ring_little"]
          == (["dex3_right_hand_middle_1_link"],
              ["xhand_right_hand_ring_link2", "xhand_right_hand_pinky_link2"]),
          "ring + little <-> Dex3-1 middle")
    check(load_pair_correspondence("franka_robotiq", "ur7e_xhand") is None,
          "the Franka pair has no correspondence file (its groups are searched, as before)")

    # fixed groups: group k <-> group k only, no search
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(2, 9, 6, generator=g), torch.randn(2, 12, 6, generator=g)
    xg = [torch.arange(0, 3), torch.arange(3, 9)]
    yg = [torch.arange(0, 8), torch.arange(8, 12)]
    d, perm = grouped_directional_chamfer_distance(x, y, xg, yg, return_assignment=True, fixed=True)
    want = (directional_chamfer_distance(x[:, xg[0]], y[:, yg[0]])
            + directional_chamfer_distance(x[:, xg[1]], y[:, yg[1]]))
    check(perm == (0, 1) and torch.allclose(d, want), "fixed groups use the identity pairing")
    _, perm_s = grouped_directional_chamfer_distance(x, y, xg, yg, return_assignment=True)
    check(perm_s in ((0, 1), (1, 0)), "searched pairing still a permutation")

    # the init roll follows the correspondence: thumbs on the same side
    sim = _ChamferEmdSim(weight=0.05, emd_weight=0.0)
    cei = SequentialCEI(embodiment_params("xarm7_dex3-1"), embodiment_params("ur7e_xhand"), sim,
                        device="cpu")
    src_g = {n: s for n, s, _ in pair}
    tar_g = {n: t for n, _, t in pair}
    si, sn = link_group_indices(cei.org_robot, src_g)
    ti, tn = link_group_indices(cei.tar_robot, tar_g)
    check(sn == tn, "both sides order the groups the same way")
    _fix_roll_from_correspondence(cei, src_g, tar_g)
    ls, lt = _canonical_group_layout(cei.org_robot, src_g), _canonical_group_layout(cei.tar_robot, tar_g)
    check(not cei.ee_roll_free and float(ls["thumb"][:2] @ lt["thumb"][:2]) > 0,
          "the roll is fixed with the thumbs on the same side")

    # episode records: the Franka's are unchanged, the hand's carry the full vector
    class _S:
        control_hz = 15

    w = object.__new__(EpisodeWriter)
    w.scene = _S()
    st, tg = np.arange(8) / 10.0, np.arange(8) / 20.0
    check(w.frame_record(3, st, tg) == {
        "frame_index": 3, "master_timestamp": 200, "action_index": 3, "action_timestamp": 200,
        "action_delta_ms": 0, "joint_positions": [float(v) for v in st[:7]],
        "gripper_position": 0.7, "qpos": [float(v) for v in st],
        "action_joint_targets": [float(v) for v in tg[:7]], "action_gripper_command": 0.35},
        "Franka frame record changed")
    check(w.layout_fields() == {"joint_positions_dim": 7, "gripper_position_dim": 1, "qpos_dim": 8,
                                "qpos_layout": ["joint_positions[0:7]", "gripper_position"],
                                "gripper_index_in_qpos": 7}, "Franka layout fields changed")
    h = object.__new__(HandEpisodeWriter)
    h.scene, h.arm_joints, h.hand_joints = _S(), ["a1", "a2"], ["h1", "h2"]
    h.open_pose, h.closed_pose, h._grip, h._closure = np.array([0.0, 0.0]), np.array([1.0, 2.0]), 0.25, 0.4
    fr = h.frame_record(0, np.array([0.1, 0.2, 0.5, 1.0]), np.array([0.1, 0.2, 1.0, 2.0]))
    check(fr["qpos"] == [0.1, 0.2, 0.5, 1.0] and fr["joint_positions"] == [0.1, 0.2]
          and fr["hand_positions"] == [0.5, 1.0] and fr["gripper_position"] == 0.4
          and abs(fr["synergy_closure"] - 0.5) < 1e-12
          and fr["action"] == [0.1, 0.2, 1.0, 2.0] and fr["grip_command"] == 0.25,
          f"hand frame record {fr}")
    import types

    h.aperture = types.SimpleNamespace(gap_open=0.0975)
    check(h.layout_fields()["qpos_joints"] == ["a1", "a2", "h1", "h2"]
          and "gripper_index_in_qpos" not in h.layout_fields(), "hand layout fields")

    # the measured closure in a real (CPU, physics-only) grasp: 0 open, ~0.5 holding the
    # 45 mm cube, as the Robotiq's gripper_position (0.52)
    from spaces.sim.collect_robot import Aperture, HandPickPlaceExpert, _scene

    sc = _scene("xarm7_dex3-1", "cube_in_bowl")
    rng = sc.reset(1, home_noise=0.03)
    ex = HandPickPlaceExpert(sc, rng)
    sc.set_robot_state(np.r_[sc.robot_state()[: len(sc.robot.arm_joints)], ex.open], settle_steps=100)
    ap = Aperture(sc, ex.open)
    check(abs(ap.gap_open - 0.0975) < 0.002, f"open pad gap {ap.gap_open}")
    c0, held = ap.closure(sc), []
    while (t := ex.act()) is not None:
        sc.step(t)
        if ex.grip > 0.99:
            held.append(ap.closure(sc))
    check(c0 < 0.02 and 0.45 < float(np.median(held)) < 0.6,
          f"closure open {c0:.3f}, holding the cube {np.median(held):.3f}")

    # extras in the CEI layout, and earlier spares restored when more are kept
    tmp = Path(tempfile.mkdtemp(prefix="spaces_extras_cei_"))
    try:
        att = {}
        for s_ in (1, 2, 3, 4):
            name = f"stack_cubes_{s_:07d}"
            (tmp / name / name).mkdir(parents=True)
            att[("stack_cubes", s_)] = {"task": "stack_cubes", "seed": s_, "episode": name, "success": True}
        check(move_extras(tmp, "r", att, 2, ["stack_cubes"], layout="cei") == 2, "two spares moved")
        check(sorted(p.name for p in tmp.iterdir() if not p.name.startswith("_"))
              == ["stack_cubes_0000001", "stack_cubes_0000002"], "CEI layout keeps the first 2 by seed")
        move_extras(tmp, "r", att, 3, ["stack_cubes"], layout="cei")
        check((tmp / "stack_cubes_0000003").is_dir() and (tmp / "_extra" / "stack_cubes_0000004").is_dir(),
              "a spare comes back when 3 are kept")
        att[("stack_cubes", 0)] = {"task": "stack_cubes", "seed": 0, "episode": "stack_cubes_0000000",
                                   "success": True}       # in the manifest, not on disk (not linked)
        move_extras(tmp, "r", att, 3, ["stack_cubes"], layout="cei")
        check(sorted(p.name for p in tmp.iterdir() if not p.name.startswith("_"))
              == ["stack_cubes_0000001", "stack_cubes_0000002", "stack_cubes_0000003"],
              "a success missing on disk does not take a kept slot")
    finally:
        shutil.rmtree(tmp)


def test_reverse_targets() -> None:
    """The UR7e-XHand's demos retargeted to franka_robotiq and xarm7_dex3-1: the Robotiq's
    linkage is put back on its closing motion, the Franka replay reads it as one opening, the
    reverse Dex3-1 pair states the declared correspondence, and the render finds each MJCF."""
    from spaces.cei.align_dataset import _GRIPPER_JOINTS, gripper_joint_qpos, project_gripper_linkage
    from spaces.cei.embodiments import load_pair_correspondence
    from spaces.sim.convert import REPO_ROOT, target_mjcf
    from spaces.sim.eval import gripper_state

    names = [f"joint{i}" for i in range(1, 8)] + list(_GRIPPER_JOINTS)
    o = np.array([0.0, 0.13, 0.5, 0.77, 1.0])
    q = np.c_[np.zeros((5, 7)), gripper_joint_qpos(o)]
    qp, op = project_gripper_linkage(q, names)
    check(np.abs(qp - q).max() < 1e-5 and np.allclose(op, o, atol=1e-3), "valid linkage changed by the projection")
    noisy = q + np.c_[np.zeros((5, 7)), np.random.default_rng(0).normal(0, 0.05, (5, 6))]
    p1, _ = project_gripper_linkage(noisy, names)
    check(np.abs(project_gripper_linkage(p1, names)[0] - p1).max() < 1e-3, "projection not idempotent")
    check(np.array_equal(p1[:, :7], noisy[:, :7].astype(np.float32)), "projection touched the arm")
    check(project_gripper_linkage(np.zeros((2, 18)), [f"j{i}" for i in range(18)]) is None,
          "a target without a Robotiq linkage must be left alone")
    j2, q2 = gripper_state("franka_robotiq", names, qp)
    check(j2 == [f"joint{i}" for i in range(1, 8)] + ["gripper_position"] and np.allclose(q2[:, -1], o, atol=0.01),
          f"Franka replay state {j2} {q2[:, -1]}")
    check(gripper_state("ur7e_xhand", ["a"], np.zeros((1, 1)))[0] == ["a"], "a hand target must be left alone")

    from spaces.sim.convert import gripper_deliverable
    from spaces.sim.eval import FailureTrack, GraspBoost
    import os as _os
    import mujoco as _mjf
    _os.environ["SPACES_SIM_OBJ_FRICTION"] = "2.0 0.03 0.0005"
    try:
        _sf = __import__("spaces.sim.scene", fromlist=["SimScene"]).SimScene("ur7e_xhand", "cube_in_bowl", wrist_camera=False)
        _b = _mjf.mj_name2id(_sf.model, _mjf.mjtObj.mjOBJ_BODY, "obj_red_cube")
        _fr = _sf.model.geom_friction[_sf.model.body_geomadr[_b]]
        check(np.allclose(_fr, [2.0, 0.03, 0.0005]), f"object friction override {_fr}")
    finally:
        del _os.environ["SPACES_SIM_OBJ_FRICTION"]
    from spaces.sim.collect_robot import SYNERGIES

    _names = ["j%d" % i for i in range(6)] + list(SYNERGIES["ur7e_xhand"])
    _o = np.array([v[0] for v in SYNERGIES["ur7e_xhand"].values()]); _c = np.array([v[1] for v in SYNERGIES["ur7e_xhand"].values()])
    _gb = GraspBoost("ur7e_xhand", _names, 0.3)
    _ch = np.stack([np.r_[np.zeros(6), _o], np.r_[np.zeros(6), _o + 0.9 * (_c - _o)]])
    _bo = _gb(_ch)
    check(np.allclose(_bo[0], _ch[0]) and np.allclose(_bo[1, :6], 0) and abs(_gb.closure(_bo[1]) - 1.2) < 1e-6,
          "grasp boost: open hand untouched, a closing hand pushed 0.3 of the span further")
    _gf = GraspBoost("franka_robotiq", ["j%d" % i for i in range(7)] + ["gripper_position"], 0.3)
    _bf = _gf(np.array([[0] * 7 + [0.2], [0] * 7 + [0.8]], dtype=float))
    check(_bf[0, 7] == 0.2 and abs(_bf[1, 7] - 1.1) < 1e-9, "grasp boost on the Franka's gripper_position")
    from spaces.sim.scene import SimScene as _Scene

    _s = _Scene("ur7e_xhand", "can_on_plate", wrist_camera=False)
    _s.reset(5200000)
    _tr = FailureTrack(_s)
    _q = _s.robot_state()
    for _ in range(5):
        _s.step(_q)
        _tr.step()
    _sm = _tr.summary()
    check(_sm["lift_step"] is None and _sm["touch_step"] is None and abs(_sm["max_lift_mm"]) < 5
          and _sm["final_dist_to_target_mm"] > 0 and _sm["min_tcp_before_lift_mm"] is not None, f"failure track {_sm}")
    import mujoco as _mj
    from spaces.rendering.render_sim import no_cast_shadows

    _m = _mj.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 1"/><light pos="1 0 1" directional="true"/>'
                                     '<geom size="1 1 .1" type="box"/></worldbody></mujoco>')
    check(int(_m.light_castshadow.sum()) == 2 and no_cast_shadows(_m) == 2 and int(_m.light_castshadow.sum()) == 0,
          "composite robot without shadows: no light casts")

    blob = {"qpos_joints": names, "arm_joints": names[:7], "hand_joints": names[7:],
            "frames": [{"frame_index": i, "qpos": [float(v) for v in row], "gripper_position": 0.3}
                       for i, row in enumerate(qp)]}
    dl = gripper_deliverable("franka_robotiq", blob)
    check(dl is not None and dl["qpos_joints"][-1] == "gripper_position" and dl["qpos_dim"] == 8
          and all(len(f["qpos"]) == 8 for f in dl["frames"])
          and np.allclose([f["qpos"][-1] for f in dl["frames"]], o, atol=0.01)
          and dl["frames"][0]["gripper_position"] == 0.3 and blob["frames"][0]["qpos"] == [float(v) for v in qp[0]],
          "Franka deliverable must be arm + opening (and leave the aligned blob alone)")
    check(gripper_deliverable("ur7e_xhand", {"qpos_joints": ["a"], "frames": [{"qpos": [0.0]}]}) is None,
          "a hand target's deliverable is the aligned json as is")
    pair = {n: (s, t) for n, s, t in load_pair_correspondence("ur7e_xhand", "xarm7_dex3-1")}
    check(pair["thumb"] == (["xhand_right_hand_thumb_rota_link2"], ["dex3_right_hand_thumb_2_link"])
          and pair["ring_little"][1] == ["dex3_right_hand_middle_1_link"], f"reverse pair {pair}")
    for t in ("ur7e_xhand", "xarm7_dex3-1"):
        check(target_mjcf(t) == REPO_ROOT / "assets" / t / "mjcf" / f"{t}.xml", f"{t} MJCF path changed")
    check(target_mjcf("franka_robotiq").is_file(), "franka_robotiq MJCF missing")

    # The composite shows the robot the policy is evaluated with: the target render's robot
    # materials (colour, texture, specular) equal the simulator scene's. render_sim's palette
    # used to darken the xArm7's links 1 and 2, which its scene keeps white.
    import mujoco as mj

    from spaces.rendering.render_sim import mjcf_with_camera
    from spaces.sim.appearance import render_hook
    from spaces.sim.scene import SimScene

    def looks(m, bodies):
        out = {}
        for g in range(m.ngeom):
            name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
            if name in bodies and m.geom_group[g] == 2:
                mat = m.geom_matid[g]
                out.setdefault(name, []).append(
                    (tuple(np.round(m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g], 3)),
                     int(m.mat_texid[mat].max()) if mat >= 0 else -1,
                     round(float(m.mat_specular[mat]), 3) if mat >= 0 else None))
        return {k: sorted(v, key=str) for k, v in out.items()}

    # one light rig for every robot's scene (the xArm7's MJCF lacked the repo's top light, so
    # its scene, the source of the xArm7-source composites, was about half as bright)
    def rig(m):
        return sorted((mj.mj_id2name(m, mj.mjtObj.mjOBJ_LIGHT, i), tuple(np.round(m.light_diffuse[i], 3)),
                       tuple(np.round(m.light_pos[i], 3)), int(m.light_mode[i])) for i in range(m.nlight))

    rigs = {r: rig(SimScene(r, "cube_in_bowl", wrist_camera=False).model)
            for r in ("franka_robotiq", "xarm7_dex3-1", "ur7e_xhand")}
    check(len({tuple(v) for v in rigs.values()}) == 1, f"scene lights differ: {rigs}")

    for target in ("xarm7_dex3-1", "franka_robotiq"):
        sc = SimScene(target, "cube_in_bowl", wrist_camera=False)
        bodies = {mj.mj_id2name(sc.model, mj.mjtObj.mjOBJ_BODY, int(b)) for b in sc.robot_bodies}
        hook = render_hook(target)
        check(hook is not None, f"{target}: the target render must keep the MJCF's own materials")
        tmp = mjcf_with_camera(target_mjcf(target), np.zeros(3), np.array([1.0, 0, 0, 0]), 60.0,
                               offwidth=64, offheight=64, sim_appearance=False)
        try:
            spec = mj.MjSpec.from_file(str(tmp))
            hook(spec)
            m = spec.compile()
        finally:
            tmp.unlink(missing_ok=True)
        check(looks(m, bodies) == looks(sc.model, bodies), f"{target}: composite and scene differ in look")


def test_h1_2_inspire() -> None:
    """The H1-2 upper body + Inspire hand target: 13-dim state (7 arm + 6 actuated finger
    joints), the coupled finger joints follow their drivers, the ready pose holds, and the
    fixed parts (torso, parked left arm, stand) sit above the table top, clear of the objects."""
    import mujoco as mj
    from spaces.sim.scene import SimScene
    from spaces.sim.tasks import WORKSPACE_X

    s = SimScene("h1_2_inspire", "cube_in_bowl", wrist_camera=False)
    check(s.robot.state_dim == 13 and s.model.nu == 13 and s.model.neq == 6, "h1_2_inspire: 13 driven joints, 6 couplings")
    s.reset(5000000, init_state=s.home_state())
    q0 = s.robot_state().copy()
    tgt = s.home_state()
    i = list(s.robot.state_joints).index("R_index_proximal_joint")
    tgt[i] = 1.0
    for _ in range(30):
        s.step(tgt)
    J = lambda n: s.model.jnt_qposadr[mj.mj_name2id(s.model, mj.mjtObj.mjOBJ_JOINT, n)]      # noqa: E731
    p, c = s.data.qpos[J("R_index_proximal_joint")], s.data.qpos[J("R_index_intermediate_joint")]
    check(abs(p - 1.0) < 0.02 and abs(c - (1.06399 * p - 0.04545)) < 0.01, f"Inspire coupling: proximal {p:.3f}, intermediate {c:.3f}")
    arm = np.r_[s.robot_state()[:7] - q0[:7]]
    check(float(np.abs(arm).max()) < 0.01, f"h1_2_inspire ready pose drifts {np.abs(arm).max():.4f} rad")
    m, d = s.model, s.data
    pts = []
    for g in range(m.ngeom):
        b = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if not s.robot_geom[g] or m.geom_group[g] != 2 or b.startswith(("right_", "R_")) or m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    P = np.concatenate(pts)
    near = (P[:, 0] > WORKSPACE_X[0] - 0.08) & (np.abs(P[:, 1]) < 0.33) & (P[:, 2] < 0.3)
    check(P[:, 2].min() > 0.005 and not near.any(), f"h1_2_inspire fixed parts: lowest z {P[:, 2].min():.3f}, "
          f"{int(near.sum())} points in the object area")


def test_h1_2_inspire_cei() -> None:
    """SPACES side of the coupled Inspire hand: align_dataset puts the follower joints back on
    the couplings (contact points barely move when the aligner's pose was already coupled),
    and the deliverable / recording state is the 13 driven joints."""
    import json as _json
    import mujoco as mj
    from spaces.cei.align_dataset import project_coupled_hand
    from spaces.sim.convert import gripper_deliverable
    from spaces.sim.eval import gripper_state
    from spaces.sim.robots import get_robot

    m = mj.MjModel.from_xml_path(str(get_robot("h1_2_inspire").mjcf))
    names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    home = _json.loads((Path(__file__).resolve().parents[1] / "configs" / "cei" / "h1_2_inspire" / "joint_config.json").read_text())["arm_home"]
    q = np.zeros((2, len(names)))
    for n, v in home.items():
        q[:, names.index(n)] = v
    ix = {n: names.index(n) for n in names}
    # frame 0 coupled (index 0.8 -> 0.8057, thumb pitch 0.4 -> 0.5336 / 0.2668); frame 1 not
    q[:, ix["R_thumb_proximal_yaw_joint"]] = 1.0
    q[0, [ix["R_index_proximal_joint"], ix["R_index_intermediate_joint"]]] = 0.8, -0.04545 + 1.06399 * 0.8
    q[0, [ix["R_thumb_proximal_pitch_joint"], ix["R_thumb_intermediate_joint"], ix["R_thumb_distal_joint"]]] = 0.4, 1.334 * 0.4, 0.667 * 0.4
    q[1, [ix["R_index_proximal_joint"], ix["R_index_intermediate_joint"]]] = 0.8, 0.1
    q[1, [ix["R_thumb_proximal_pitch_joint"], ix["R_thumb_intermediate_joint"], ix["R_thumb_distal_joint"]]] = 0.4, 0.1, 0.4
    out, worst = project_coupled_hand(q, names, "h1_2_inspire")
    ok = all(abs(out[t, ix["R_index_intermediate_joint"]] - (-0.04545 + 1.06399 * out[t, ix["R_index_proximal_joint"]])) < 1e-4
             and abs(out[t, ix["R_thumb_distal_joint"]] - 0.667 * out[t, ix["R_thumb_proximal_pitch_joint"]]) < 1e-4 for t in range(2))
    check(ok, "coupled hand: followers on the couplings after the projection")
    check(abs(out[0, ix["R_index_proximal_joint"]] - 0.8) < 0.003 and abs(out[0, ix["R_thumb_proximal_pitch_joint"]] - 0.4) < 0.003
          and np.allclose(out[:, :7], q[:, :7]) and out[0, ix["R_thumb_proximal_yaw_joint"]] == 1.0,
          "coupled hand: an already coupled pose and the arm / thumb yaw are kept")
    check(project_coupled_hand(q[:, :7], names[:7], "ur7e_xhand") is None
          and project_coupled_hand(q, names, "franka_robotiq") is None, "coupled-hand projection only for h1_2_inspire")
    j2, q2 = gripper_state("h1_2_inspire", names, out)
    st = list(get_robot("h1_2_inspire").state_joints)
    check(j2 == st and q2.shape == (2, 13) and np.allclose(q2[:, st.index("R_index_proximal_joint")], out[:, ix["R_index_proximal_joint"]]),
          "h1_2_inspire state: 7 arm + 6 actuated hand joints")
    blob = {"qpos_joints": names, "frames": [{"frame_index": t, "qpos": [float(v) for v in out[t]]} for t in range(2)]}
    dl = gripper_deliverable("h1_2_inspire", blob)
    check(dl["qpos_dim"] == 13 and len(dl["arm_joints"]) == 7 and len(dl["hand_joints"]) == 6 and len(dl["model_joints"]) == 19
          and len(dl["frames"][0]["hand_positions"]) == 6 and "gripper_linkage_joints" not in dl,
          "h1_2_inspire deliverable: 13 values, the model's 19 joints kept as model_joints")
    # SPACES takes h1_2_inspire's grasp frame from configs/cei/h1_2_inspire/ee_frame.json (the
    # palm-down pinch); a robot without the file keeps the frame derived from its contact points
    from spaces.cei.embodiments import embodiment_params
    from spaces.cei.mujoco_robot_model import MujocoRobotModel

    ef = _json.loads((Path(__file__).resolve().parents[1] / "configs" / "cei" / "h1_2_inspire" / "ee_frame.json").read_text())
    pt, Rc = MujocoRobotModel(**embodiment_params("h1_2_inspire"), device="cpu").ee_canonical_frame()
    check(np.allclose(pt.numpy(), ef["pos"], atol=1e-6) and abs(float(np.linalg.det(Rc.numpy())) - 1) < 1e-5,
          "h1_2_inspire: SPACES uses the declared grasp frame")
    check(embodiment_params("ur7e_xhand")["ee_frame_path"] is None and embodiment_params("xarm7_dex3-1")["ee_frame_path"] is None,
          "no grasp-frame file for the other targets")


def test_viewer() -> None:
    """The viewer serves only relative keys under its root and follows dataset links."""
    from spaces.sim.viewer import Datasets, Store, safe_key

    for bad in ("../etc/passwd", "a/../../b.json", "/etc/passwd", "a/./../b", "a b.mp4", ""):
        check(safe_key(bad) is None or ".." not in safe_key(bad).split("/"), f"key {bad!r} accepted")
    check(safe_key("sim_franka_cei/x/x/ext1.mp4") == "sim_franka_cei/x/x/ext1.mp4", "a valid key was refused")
    tmp = Path(tempfile.mkdtemp(prefix="spaces_viewer_test_"))
    try:
        for n in ("a_cei", "a_cei_final/ur7e_xhand/e_0000000", "b_cei", "b_cei_final/ur7e_xhand"):
            (tmp / n).mkdir(parents=True)
        (tmp / "b_cei" / "_sim_linked_from.json").write_text(json.dumps({"from": "/data/elsewhere/a_cei"}))
        ds = Datasets(Store(str(tmp), tmp / "cache", "s3cmd"))
        check(sorted(ds.names()) == ["a", "b"], f"datasets {ds.names()}")
        check(ds.chain("b") == ["b", "a"], f"link chain {ds.chain('b')}")
        check(ds.targets("a") == ["ur7e_xhand"], f"targets {ds.targets('a')}")
        idx = ds.index("a", "ur7e_xhand")
        check([r["ep"] for r in idx["episodes"]] == ["e_0000000"], "episode listing")
    finally:
        shutil.rmtree(tmp)



def test_hd_film() -> None:
    """High-resolution films of policy episodes (eval --hd_size): frame cadence, filming
    leaves the episode unchanged, only successful episodes' films are kept, --hd_stop."""
    import tempfile
    from types import SimpleNamespace
    from spaces.sim import eval as ev
    from spaces.sim.scene import SimScene

    check(ev.parse_size("1920x1440") == (1920, 1440), "film size parse")
    for bad in ("1920", "1921x1440", "0x480"):
        try:
            ev.parse_size(bad)
            check(False, f"film size {bad} rejected")
        except SystemExit:
            check(True, f"film size {bad} rejected")
    stub = SimpleNamespace(control_hz=15, substeps=34)
    check(ev.film_rate(stub, 30) == (17, 30) and ev.film_rate(stub, 15) == (34, 15)
          and ev.film_rate(stub, 60) == (17, 30) and ev.film_rate(stub, 1) == (34, 15),
          f"film rate {ev.film_rate(stub, 30)} {ev.film_rate(stub, 60)}")

    def zeros(camera, hide_robot=False, size=None):
        w, h = size or (64, 48)
        return np.zeros((h, w, 3), np.uint8)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        stub.render = zeros
        f = ev.HDFilm(stub, {"ext1": td / "a.mp4", "ext2": td / "b.mp4"}, (32, 24), 30)
        f.frame()
        for _ in range(2):
            for k in range(1, 35):
                f.on_substep(k)
        n = {c: w.n for c, w in f.writers.items()}
        f.close()
        check(n == {"ext1": 5, "ext2": 5} and (td / "a.mp4").stat().st_size > 0, f"film frames {n}")
        f.discard()
        check(not (td / "a.mp4").exists() and not (td / "b.mp4").exists(), "discarded film removed")

        # The same episode with and without a film (physics only; renders stubbed).
        sc = SimScene("ur7e_xhand", "cube_in_bowl", wrist_camera=False)
        sc.render = zeros
        jm = ev.JointMap(list(sc.robot.state_joints), sc.robot.state_joints)

        class Hold:
            def infer(self, obs):
                return np.tile(obs["state"], (8, 1))

        sc.reset(5000000)
        start = jm.to_data(sc.robot_state())
        kw = dict(seed=5000000, init_state=start, camera="ext1", replan=8, max_steps=4, video=None)
        r0 = ev.policy_episode(Hold(), sc, jm, **kw)
        f = ev.HDFilm(sc, {"ext1": td / "c.mp4"}, (32, 24), 30)
        r1 = ev.policy_episode(Hold(), sc, jm, film=f, tail_s=1.0, **kw)
        fn = f.writers["ext1"].n
        f.close()
        same = all(json.dumps(r0[k], sort_keys=True, default=float) == json.dumps(r1[k], sort_keys=True, default=float)
                   for k in ("success", "steps", "final_info", "track"))
        check(same and fn == 1 + 2 * 4, f"filming leaves the episode unchanged; {fn} frames (no tail without success)")

        # --confirm_s: the robot holds still after a success and the check is repeated.
        n = {"steps": 0}
        orig_step = sc.step

        def counting_step(target, on_substep=None):
            n["steps"] += 1
            orig_step(target, on_substep=on_substep)

        sc.step = counting_step
        try:
            kw2 = dict(kw, max_steps=10)
            sc.task.success = lambda scene_: {"success": n["steps"] == 2}          # passes once, then not
            n["steps"] = 0
            ra = ev.policy_episode(Hold(), sc, jm, confirm_s=1.0, **kw2)
            sa = n["steps"]
            sc.task.success = lambda scene_: {"success": n["steps"] >= 2}          # passes and stays
            n["steps"] = 0
            rb = ev.policy_episode(Hold(), sc, jm, confirm_s=1.0, **kw2)
            n["steps"] = 0
            rc = ev.policy_episode(Hold(), sc, jm, **kw2)
            sc_ = n["steps"]
        finally:
            del sc.step
            del sc.task.success
        check(ra["success"] and ra["first_success_step"] == 2 and ra["held_success"] is False and sa == 2 + 15
              and rb["held_success"] is True and rb["held_clean"] is True and ra["held_clean"] is False
              and "held_success" not in rc and sc_ == 2,
              f"confirm: a passing success is not held ({ra.get('held_success')}, {sa} steps), a lasting one is; "
              f"off by default ({sc_} steps)")
        # The hold keeps the robot where it is, not at its last command.
        targets = []

        def recording_step(target, on_substep=None):
            n["steps"] += 1
            targets.append(np.array(target, dtype=float))
            orig_step(target, on_substep=on_substep)

        class Push:
            def infer(self, obs):
                q = np.tile(obs["state"], (8, 1))
                q[:, 0] += 0.05
                return q

        sc.step = recording_step
        try:
            sc.task.success = lambda scene_: {"success": n["steps"] >= 2}
            n["steps"] = 0
            ev.policy_episode(Push(), sc, jm, confirm_s=1.0, **kw2)
        finally:
            del sc.step
            del sc.task.success
        hold = targets[2:]
        check(len(hold) == 15 and all(np.allclose(h, hold[0]) for h in hold)
              and abs(float(targets[1][0] - hold[0][0])) > 0.005,
              f"the hold keeps the robot where it is (last command {targets[1][0]:.3f}, hold {hold[0][0]:.3f})")
        sm = ev.summarize([{"task": "t", "success": True, "held_success": False, "held_clean": False},
                           {"task": "t", "success": True, "held_success": True, "held_clean": True}], ["t"])
        check(sm["per_task"]["t"]["held"] == 1 and sm["held_rate"] == 0.5 and sm["rate"] == 1.0
              and sm["per_task"]["t"]["clean"] == 1 and sm["clean_rate"] == 0.5
              and "held" not in ev.summarize([{"task": "t", "success": True}], ["t"]), f"held counts {sm}")

        # run_policy keeps films of successful episodes only; --hd_stop ends the task.
        J = list(sc.robot.state_joints)
        scene = SimpleNamespace(control_hz=15, substeps=34, robot=SimpleNamespace(state_joints=J), render=zeros)
        wins = {1, 3, 4}
        calls = []

        def fake_episode(policy, scene_, jm_, *, film=None, **kw_):
            k = len(calls)
            calls.append(film is not None)
            if film is not None:
                film.frame()
            return {"success": k in wins, "steps": 3}

        saved = ev.policy_episode, ev.make_policy, ev._scene
        ev.policy_episode = fake_episode
        ev.make_policy = lambda spec: SimpleNamespace(name="fake")
        ev._scene = lambda target, task: scene
        try:
            a = SimpleNamespace(start_seed=0, policy="x", seed=0, camera="ext1", replan=8,
                                tasks=["cube_in_bowl"], grasp_boost=0.0, target="ur7e_xhand", max_seconds=1.0,
                                episodes_per_task=10, videos=0, hd_size="32x24", hd_cameras=["ext1", "ext2"],
                                hd_fps=30, hd_keep=2, hd_stop=True, hd_tail_s=1.0)
            eps = [{"joints": J, "qpos": [np.zeros(len(J))], "task": "cube_in_bowl"}]
            out = td / "run"
            rows = ev.run_policy(a, eps, out)
        finally:
            ev.policy_episode, ev.make_policy, ev._scene = saved
        files = sorted(p.name for p in (out / "videos_32x24").glob("*.mp4"))
        kept = [r for r in rows if r.get("hd_videos")]
        check(len(rows) == 4 and [r["success"] for r in rows] == [False, True, False, True]
              and len(kept) == 2 and len(files) == 4
              and all((out / v).exists() for r in kept for v in r["hd_videos"]),
              f"only successful films kept, then the task stops: {len(rows)} episodes, files {files}")
        a.hd_stop, a.hd_keep = False, 1
        calls.clear()
        ev.policy_episode, ev.make_policy, ev._scene = fake_episode, (lambda spec: SimpleNamespace(name="fake")), (lambda *x: scene)
        try:
            rows = ev.run_policy(a, eps, td / "run2")
        finally:
            ev.policy_episode, ev.make_policy, ev._scene = saved
        check(len(rows) == 10 and calls == [True, True] + [False] * 8
              and len(list((td / "run2" / "videos_32x24").glob("*.mp4"))) == 2,
              f"without --hd_stop the task runs on, unfilmed after --hd_keep films: {calls}")

        # With --confirm_s, a success that is not held loses its film.
        calls.clear()

        def fake_held(policy, scene_, jm_, *, film=None, **kw_):
            k = len(calls)
            calls.append(film is not None)
            if film is not None:
                film.frame()
            return {"success": k in wins, "held_success": k in wins, "held_clean": k in wins and k != 3, "steps": 3}

        a.hd_stop, a.hd_keep, a.confirm_s = True, 2, 1.0
        ev.policy_episode, ev.make_policy, ev._scene = fake_held, (lambda spec: SimpleNamespace(name="fake")), (lambda *x: scene)
        try:
            rows = ev.run_policy(a, eps, td / "run3")
        finally:
            ev.policy_episode, ev.make_policy, ev._scene = saved
        kept = [r["seed"] for r in rows if r.get("hd_videos")]
        check(len(rows) == 5 and len(kept) == 2 and len(list((td / "run3" / "videos_32x24").glob("*.mp4"))) == 4,
              f"confirm: the unheld success's film is dropped, filming goes on to the next held one ({len(rows)} episodes)")

def test_clean_checks() -> None:
    """Task.clean: a red cube tilted 20 deg on the green one passes the success check but is
    not a clean stack; lying flat it is both. A can tilted 14 deg likewise."""
    import math
    import mujoco
    from spaces.sim.scene import SimScene

    def put(sc, body, pos, quat):
        b = mujoco.mj_name2id(sc.model, mujoco.mjtObj.mjOBJ_BODY, body)
        adr = sc.model.jnt_qposadr[sc.model.body_jntadr[b]]
        sc.data.qpos[adr:adr + 3], sc.data.qpos[adr + 3:adr + 7] = pos, quat
        sc.data.qvel[:] = 0
        mujoco.mj_forward(sc.model, sc.data)

    sc = SimScene("ur7e_xhand", "stack_cubes", wrist_camera=False)
    sc.reset(5100000)
    t = sc.task
    g, _ = sc.body_pose("obj_green_cube")
    top = g + np.r_[0, 0, t.GREEN + t.RED]
    put(sc, t.pick, top, [1, 0, 0, 0])
    flat_s, flat_c = t.success(sc)["success"], t.clean(sc)["success"]
    a = math.radians(20) / 2
    put(sc, t.pick, top + np.r_[0, 0, 0.006], [math.cos(a), math.sin(a), 0, 0])
    tilt_s, tilt_c = t.success(sc)["success"], t.clean(sc)
    check(flat_s and flat_c and tilt_s and not tilt_c["success"] and not tilt_c["flat"],
          f"stack: flat cube clean ({flat_s}, {flat_c}); tilted one passes success ({tilt_s}) but not clean {tilt_c}")

    sc = SimScene("ur7e_xhand", "can_on_plate", wrist_camera=False)
    sc.reset(5200000)
    t = sc.task
    p, _ = sc.body_pose("obj_white_plate")
    stand = p + np.r_[0, 0, t.PLATE_H + t.CAN_H / 2]
    put(sc, t.pick, stand, [1, 0, 0, 0])
    up_s, up_c = t.success(sc)["success"], t.clean(sc)["success"]
    a = math.radians(14) / 2
    put(sc, t.pick, stand + np.r_[0, 0, 0.003], [math.cos(a), math.sin(a), 0, 0])
    lean_s, lean_c = t.success(sc)["success"], t.clean(sc)["success"]
    check(up_s and up_c and lean_s and not lean_c, f"can: upright clean ({up_s}, {up_c}); 14 deg passes success ({lean_s}), not clean ({lean_c})")

    sc = SimScene("ur7e_xhand", "cube_in_bowl", wrist_camera=False)
    sc.reset(5000000)
    t = sc.task
    bw, _ = sc.body_pose("obj_blue_bowl")
    put(sc, t.pick, bw + np.r_[0, 0, t.BOTTOM + t.CUBE + 0.001], [1, 0, 0, 0])
    check(t.success(sc)["success"] and t.clean(sc)["success"], "bowl: a cube resting inside is clean")


def test_floor_scene() -> None:
    """SPACES_SIM_SCENE=floor (a scene without a table, for a mobile robot): no table, the floor
    at z = 0 with the table top's friction, everything else as in the table scene; the scripted Franka
    demonstrations succeed there; episodes of one variant are refused in the other."""
    import dataclasses
    from spaces.sim import scene as scn
    from spaces.sim.expert import PickPlaceExpert
    from spaces.sim.robots import get_robot

    def geoms(sc):
        m = sc.model
        return {sc.mujoco.mj_id2name(m, sc.mujoco.mjtObj.mjOBJ_GEOM, g) or "": g for g in range(m.ngeom)}

    tab = scn.SimScene("franka_robotiq", "cube_in_bowl", wrist_camera=False, scene="table")
    flo = scn.SimScene("franka_robotiq", "cube_in_bowl", wrist_camera=False, scene="floor")
    gt, gf = geoms(tab), geoms(flo)
    check(scn.SCENE == "table" and tab.scene_name == "table" and "scene_table_top" in gt
          and abs(float(tab.model.geom_pos[gt["scene_floor"]][2]) + 0.76) < 1e-9, "default scene: the table")
    check(flo.scene_name == "floor" and not any(n.startswith("scene_table") for n in gf)
          and abs(float(flo.model.geom_pos[gf["scene_floor"]][2])) < 1e-9
          and np.allclose(flo.model.geom_friction[gf["scene_floor"]], tab.model.geom_friction[gt["scene_table_top"]])
          and sum(n.startswith("scene_wall") for n in gf) == 4,
          "floor scene: no table, the floor at the table top's height with its friction, the walls kept")
    cam = lambda sc: [(sc.model.cam_pos[i].round(6).tolist(), sc.model.cam_quat[i].round(6).tolist())
                      for i in range(sc.model.ncam)]
    check(cam(tab) == cam(flo), "floor scene: the same cameras")
    for meta, sc_, ok in (({}, "table", True), ({"scene": "table"}, "table", True), ({}, "floor", False),
                          ({"scene": "floor"}, "floor", True), ({"scene": "floor"}, "table", False)):
        try:
            scn.check_scene(meta, sc_)
            got = True
        except SystemExit:
            got = False
        check(got == ok, f"scene check {meta} in {sc_}: {'accepted' if got else 'refused'}")
    only = dataclasses.replace(get_robot("franka_robotiq"), scene="floor")
    try:
        scn.compose_scene_xml(only, tab.task, scene="table", wrist_camera=False)
        check(False, "a floor-only robot is refused in the table scene")
    except ValueError:
        check(True, "a floor-only robot is refused in the table scene")
    res = {}
    for task in ("cube_in_bowl", "stack_cubes", "can_on_plate"):
        sc = scn.SimScene("franka_robotiq", task, wrist_camera=False, scene="floor")
        rng = sc.reset(7)
        ex = PickPlaceExpert(sc, rng)
        n = contact = 0
        while n <= 40 * sc.control_hz:
            tgt = ex.act()
            if tgt is None:
                break
            sc.step(tgt)
            n += 1
            contact += int(sc.robot_table_contact())
        res[task] = bool(sc.task.success(sc)["success"]) and ex.failure is None and contact == 0
    check(all(res.values()), f"scripted Franka demonstrations on the floor: {res}")


def test_tidybot_leaphand() -> None:
    """The parked TidyBot + LEAP Hand target (floor scene only): 23-dim state (7 Gen3 + 16 LEAP joints),
    the home pose holds, a finger follows its command, the parked base stands on the floor clear of the
    objects; SPACES knows the embodiment with the LEAP's contact points, groups and spheres."""
    import json as _json
    import mujoco as mj
    from spaces.cei import embodiments as emb
    from spaces.sim.scene import SimScene

    try:
        SimScene("tidybot_leaphand", "cube_in_bowl", wrist_camera=False, scene="table")
        check(False, "tidybot_leaphand refused in the table scene")
    except ValueError:
        check(True, "tidybot_leaphand refused in the table scene")
    s = SimScene("tidybot_leaphand", "can_on_plate", wrist_camera=False, scene="floor")
    check(s.robot.state_dim == 23 and s.model.nu == 23 and len(s.robot.arm_joints) == 7,
          "tidybot_leaphand: 23 driven joints (7 arm + 16 hand)")
    s.reset(5200000, init_state=s.home_state())
    q0 = s.robot_state().copy()
    tgt = s.home_state()
    i = list(s.robot.state_joints).index("leaphand_1")
    tgt[i] = 1.0
    for _ in range(30):
        s.step(tgt)
    q = s.robot_state()
    check(float(np.abs(q[:7] - q0[:7]).max()) < 0.01 and abs(q[i] - 1.0) < 0.05,
          f"tidybot_leaphand: home holds ({np.abs(q[:7] - q0[:7]).max():.4f} rad), index MCP at {q[i]:.3f} for 1.0")
    m, d = s.model, s.data
    pts = []
    for g in range(m.ngeom):
        b = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if s.robot_geom[g] and m.geom_group[g] == 2 and b == "tidybot_base" and m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    P = np.concatenate(pts)
    check(P[:, 2].min() > -1e-3 and P[:, 0].max() < 0.30, f"tidybot base: lowest z {P[:, 2].min():.3f}, front x {P[:, 0].max():.3f}")
    cfg = Path(__file__).resolve().parents[1] / "configs" / "cei" / "tidybot_leaphand"
    jc = _json.loads((cfg / "joint_config.json").read_text())
    names = {mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)}
    cp = _json.loads((cfg / "contact_points.json").read_text())
    pen = _json.loads((cfg / "penetration_points.json").read_text())
    groups = _json.loads((cfg / "contact_groups.json").read_text())["groups"]
    check(list(s.robot.hand_joints) == jc["hand_joints"] and set(cp) <= names and set(pen) <= names
          and set(groups["thumb"]) | set(groups["fingers"]) == set(cp), "tidybot_leaphand SPACES configs match the model")
    p = emb.embodiment_params("tidybot_leaphand")
    check(Path(p["model_path"]).resolve() == s.robot.mjcf.resolve() and p.get("ee_link") == "leaphand_palm_lower"
          and p["contact_points_path"] and p["penetration_points_path"]
          and emb.contact_groups_path("tidybot_leaphand") is not None and emb.ee_frame_path("tidybot_leaphand") is None,
          f"tidybot_leaphand embodiment {sorted(p)}")


def test_tidybot_mobile() -> None:
    """The movable TidyBot (tidybot_leaphand_mobile): 26-dim state with the base's x, y, yaw first; the base
    servos follow a commanded base pose while the arm holds; the SPACES kinematics moves the hand with the base;
    the whole-body alignment terms (base velocity, arm posture, base range) and base_joints in joint_config."""
    import torch
    import mujoco as mj
    from spaces.cei import embodiments as emb
    from spaces.cei.align_dataset import _read_base_joints_config
    from spaces.cei.cross_embodiment_interface import SliceCEI
    from spaces.cei.similarities import directional_chamfer_distance
    from spaces.sim.scene import SimScene

    base = ("tidybot_base_x", "tidybot_base_y", "tidybot_base_yaw")
    s = SimScene("tidybot_leaphand_mobile", "can_on_plate", wrist_camera=False, scene="floor")
    check(s.robot.state_dim == 26 and s.model.nu == 26 and tuple(s.robot.arm_joints[:3]) == base,
          "tidybot_leaphand_mobile: 26 driven joints, the base's first")
    s.reset(5200000, init_state=s.home_state())
    q0 = s.robot_state().copy()
    objs = {k: s.body_pose(k)[0].copy() for k in s.layout}
    tgt = s.home_state()
    tgt[:3] = (-0.2, 0.1, 0.2)
    for _ in range(45):                       # 3 s
        s.step(tgt)
    b = mj.mj_name2id(s.model, mj.mjtObj.mjOBJ_BODY, "tidybot_base")
    pos, yaw = s.data.xpos[b], float(np.arctan2(s.data.xmat[b][3], s.data.xmat[b][0]))
    q = s.robot_state()
    moved = max(float(np.linalg.norm(s.body_pose(k)[0] - p)) for k, p in objs.items())
    check(abs(pos[0] + 0.2) < 0.01 and abs(pos[1] - 0.1) < 0.01 and abs(yaw - 0.2) < 0.02
          and float(np.abs(q[3:10] - q0[3:10]).max()) < 0.01 and moved < 1e-3,
          f"base servo: at ({pos[0]:.3f}, {pos[1]:.3f}) yaw {yaw:.3f} for (-0.2, 0.1, 0.2); arm drift "
          f"{np.abs(q[3:10] - q0[3:10]).max():.4f} rad; objects moved {moved * 1e3:.2f} mm")
    check(_read_base_joints_config("tidybot_leaphand_mobile") == list(base)
          and _read_base_joints_config("tidybot_leaphand") is None and _read_base_joints_config("ur7e_xhand") is None,
          "base_joints only for the movable TidyBot")
    cei = SliceCEI(emb.embodiment_params("franka_robotiq"), emb.embodiment_params("tidybot_leaphand_mobile"),
                   directional_chamfer_distance, device="cpu")
    r = cei.tar_robot
    names = list(r.joints_names)
    check(r.n_dofs == 26 and names[:3] == list(base), f"SPACES model: {r.n_dofs} DoFs, first {names[:3]}")
    home = torch.zeros(1, r.n_dofs)
    cei.set_tar_parameters(home.clone())
    p0 = r.get_functional_representation()[0, :, :3].clone()
    moved_q = home.clone()
    moved_q[0, 0], moved_q[0, 1] = -0.1, 0.05
    cei.set_tar_parameters(moved_q)
    p1 = r.get_functional_representation()[0, :, :3]
    check(torch.allclose(p1 - p0, torch.tensor([-0.1, 0.05, 0.0]).expand_as(p1), atol=1e-5),
          "SPACES kinematics: the base's slides translate every contact point")
    bidx = torch.tensor([0, 1, 2])
    cei.base_idx, cei.base_wts, cei.base_ref = bidx, 2.0, torch.zeros(1, 3)
    cei.posture_idx, cei.posture_ref, cei.posture_wts = torch.tensor([3, 4]), torch.tensor([0.5, -0.5]), 0.1
    batch = torch.zeros(2, r.n_dofs)
    batch[1, 0], batch[1, 3] = -0.1, 0.5
    cei.set_tar_parameters(batch)
    bl = cei.cal_body_loss()
    want0 = 0.1 * (0.5 ** 2 + 0.5 ** 2)
    want1 = 2.0 * 0.01 + 0.1 * (0.0 + 0.5 ** 2)
    check(cei._body_active() and abs(float(bl[0]) - want0) < 1e-6 and abs(float(bl[1]) - want1) < 1e-6,
          f"whole-body loss {bl.tolist()} vs {[want0, want1]}")
    out = torch.tensor([[0.5, -0.9, 1.0] + [0.0] * (r.n_dofs - 3)])
    cei._clamp_base(out)
    lo, hi = r.joints_lower[:3], r.joints_upper[:3]
    check(torch.allclose(out[0, :3], torch.stack([hi[0], lo[1], hi[2]])) and float(out[0, 3:].abs().sum()) == 0.0,
          f"base projected into its range: {out[0, :3].tolist()}")
    off = SliceCEI(emb.embodiment_params("franka_robotiq"), emb.embodiment_params("tidybot_leaphand"),
                   directional_chamfer_distance, device="cpu")
    off.set_tar_parameters(torch.zeros(1, off.tar_robot.n_dofs))
    check(not off._body_active() and float(off.cal_body_loss().abs().sum()) == 0.0,
          "whole-body terms off by default")


def test_film_demos() -> None:
    """spaces.sim.film_demos replays a recorded demonstration exactly: a scripted Franka demo on the floor, written
    with the recorder's per-frame fields, retraced from its seed, home noise and commands (filming stubbed)."""
    import tempfile
    from spaces.sim import eval as ev, film_demos as fd
    from spaces.sim.expert import PickPlaceExpert
    from spaces.sim.scene import SimScene

    sc = SimScene("franka_robotiq", "can_on_plate", wrist_camera=False, scene="floor")
    seed, noise = 200007, 0.03
    rng = sc.reset(seed, home_noise=noise)
    ex = PickPlaceExpert(sc, rng)
    frames = []
    while len(frames) < 40 * sc.control_hz:
        q = sc.robot_state()
        tgt = ex.act()
        fr = {"frame_index": len(frames), "joint_positions": [float(v) for v in q[:7]], "gripper_position": float(q[7])}
        if tgt is None:
            frames.append(fr)
            break
        fr.update(action_joint_targets=[float(v) for v in tgt[:7]], action_gripper_command=float(tgt[7]))
        frames.append(fr)
        sc.step(tgt)
    ok = bool(sc.task.success(sc)["success"])
    calls = {"frames": 0}

    class Stub:
        def __init__(self, scene, paths, size, fps):
            self.every = ev.film_rate(scene, fps)[0]

        def frame(self):
            calls["frames"] += 1

        def on_substep(self, k):
            if k % self.every == 0:
                calls["frames"] += 1

        def close(self):
            pass

        def discard(self):
            pass

    saved, ev.HDFilm = ev.HDFilm, Stub
    try:
        with tempfile.TemporaryDirectory() as td:
            j = Path(td) / "can_on_plate_0200007.json"
            j.write_text(json.dumps({"episode_name": "can_on_plate_0200007", "frames": frames, "sim": {
                "robot": "franka_robotiq", "task": "can_on_plate", "seed": seed, "home_noise": noise,
                "shadows": False, "scene": "floor"}}))
            import os as _os
            _os.environ["SPACES_SIM_SCENE"] = "floor"
            try:
                import importlib
                from spaces.sim import scene as _scn
                importlib.reload(_scn)
                r = fd.replay_film(j, Path(td) / "out", size=(32, 24), cameras=["ext1"], fps=30, tail_s=1.0)
            finally:
                del _os.environ["SPACES_SIM_SCENE"]
                importlib.reload(_scn)
    finally:
        ev.HDFilm = saved
    steps = len(frames) - 1
    check(ok and r["success"] and r["max_joint_deviation_rad"] == 0.0 and calls["frames"] == 1 + 2 * (steps + 15),
          f"demo replay: success {r['success']}, deviation {r['max_joint_deviation_rad']}, {calls['frames']} film frames")


def test_replay_films() -> None:
    """eval --mode replay with --hd_size: the open-loop replay is filmed (frames also between control steps,
    through the hold) and the film is kept only for a success that is clean (filming stubbed)."""
    import tempfile
    from spaces.sim import eval as ev
    from spaces.sim.expert import PickPlaceExpert
    from spaces.sim.scene import SimScene

    sc = SimScene("franka_robotiq", "cube_in_bowl", wrist_camera=False)
    rng = sc.reset(11, home_noise=0.03)
    ex = PickPlaceExpert(sc, rng)
    states = [sc.robot_state().copy()]
    while len(states) < 40 * sc.control_hz:
        tgt = ex.act()
        if tgt is None:
            break
        sc.step(tgt)
        states.append(sc.robot_state().copy())
    ep = {"name": "cube_in_bowl_0000011", "task": "cube_in_bowl", "seed": 11, "fps": 15.0,
          "joints": list(sc.robot.state_joints), "qpos": np.array(states)}
    log = {"frames": 0, "closed": 0, "discarded": 0}

    class Stub:
        def __init__(self, scene, paths, size, fps):
            self.every, self.paths = ev.film_rate(scene, fps)[0], paths

        def frame(self):
            log["frames"] += 1

        def on_substep(self, k):
            if k % self.every == 0:
                log["frames"] += 1

        def close(self):
            log["closed"] += 1

        def discard(self):
            log["discarded"] += 1

    saved, ev.HDFilm = ev.HDFilm, Stub
    try:
        with tempfile.TemporaryDirectory() as td:
            job = {"episode": ep, "target": "franka_robotiq", "camera": "ext1", "video": None, "hold_s": 1.0,
                   "film": {"dir": td, "size": [32, 24], "fps": 30, "cameras": ["ext1", "ext2"]}}
            r = ev.replay_one(job)
            ok_frames = log["frames"] == 1 + 2 * (len(states) - 1 + 15)
            kept = r.get("hd_videos") is not None
            r2 = ev.replay_one({**job, "film": None})
    finally:
        ev.HDFilm = saved
    check(r["success"] and r["clean"] and kept and ok_frames and log["closed"] == 1 and log["discarded"] == 0
          and len(r["hd_videos"]) == 2 and r2["success"] and "hd_videos" not in r2,
          f"replay film: success {r['success']}, clean {r.get('clean')}, {log}")


def test_lineup() -> None:
    """spaces.sim.lineup: two robots in one floor scene with their own objects; a scripted Franka floor demo
    replayed in its cell succeeds and is clean, while the TidyBot in the other cell holds still."""
    import tempfile
    from spaces.sim import lineup as lu
    from spaces.sim.expert import PickPlaceExpert
    from spaces.sim.scene import SimScene

    sc = SimScene("franka_robotiq", "cube_in_bowl", wrist_camera=False, scene="floor")
    rng = sc.reset(5, home_noise=0.03)
    ex = PickPlaceExpert(sc, rng)
    frames = []
    while len(frames) < 40 * sc.control_hz:
        tgt = ex.act()
        if tgt is None:
            break
        frames.append({"action_joint_targets": [float(v) for v in tgt[:7]], "action_gripper_command": float(tgt[7])})
        sc.step(tgt)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "demos" / "cube_in_bowl_0000005" / "cube_in_bowl_0000005"
        d.mkdir(parents=True)
        (d / "cube_in_bowl_0000005.json").write_text(json.dumps({"frames": frames, "sim": {
            "robot": "franka_robotiq", "task": "cube_in_bowl", "seed": 5, "home_noise": 0.03, "scene": "floor"}}))
        L = lu.Lineup(["franka_robotiq", "tidybot_leaphand_mobile"], "cube_in_bowl", width=64, height=48)
        check(L.model.nu == 8 + 26 and [len(c.joint_act) for c in L.cells] == [7, 26], "lineup: both robots' actuators")
        sim, cmds = lu.load_demo(Path(td) / "demos", "cube_in_bowl_0000005")
        L.cells[0].place(int(sim["seed"]), None, home_noise=0.03)
        L.cells[1].place(int(sim["seed"]), None)
        L.settle()
        hold = L.cells[1].state().copy()
        for c in cmds:
            L.step([c, L.cells[1].prev])
        for _ in range(15):
            L.step([cmds[-1], L.cells[1].prev])
        ok = L.cells[0].task.success(L.cells[0])["success"] and L.cells[0].task.clean(L.cells[0])["success"]
        other = L.cells[1].task.success(L.cells[1])["success"]
        drift = float(np.abs(L.cells[1].state() - hold).max())
    check(ok and not other and drift < 0.01, f"lineup: Franka demo replayed in its cell succeeds ({ok}); the idle cell "
          f"untouched (success {other}, drift {drift:.4f})")


def test_lineup_grid() -> None:
    """spaces.sim.lineup grids: packing puts neighbouring envelopes exactly the gap apart, the fitted cameras frame
    every cell, and a 2 x 2 grid (rows = tasks) builds with each cell at its place, its own task's objects and
    fixed lights."""
    import mujoco as mj
    from spaces.sim import lineup as lu

    lo = np.array([[-0.2, -0.3, 0.0], [-0.1, -0.4, 0.0], [-0.3, -0.2, 0.0], [-0.2, -0.5, 0.0]])
    hi = np.array([[0.7, 0.3, 0.8], [0.8, 0.6, 0.9], [0.6, 0.4, 0.7], [0.7, 0.2, 1.0]])
    row_x, col_y = lu.pack(lo, hi, 2, 2, 0.05, 0.1)
    gy = col_y[1] + min(lo[1, 1], lo[3, 1]) - (col_y[0] + max(hi[0, 1], hi[2, 1]))
    gx = row_x[1] + min(lo[2, 0], lo[3, 0]) - (row_x[0] + max(hi[0, 0], hi[1, 0]))
    check(abs(gy - 0.05) < 1e-9 and abs(gx - 0.1) < 1e-9 and row_x[0] < row_x[1], f"pack: gaps {gy:.3f} / {gx:.3f}")
    places = lu.cell_places(2, 2, row_x, col_y)
    boxes = [(lo[i] + [x, y, 0], hi[i] + [x, y, 0]) for i, (x, y) in enumerate(places)]
    pts = lu.box_corners(boxes)
    ok = True
    for az, el, fovy in lu.GRID_CAMERAS.values():
        pos, look = lu.fit_camera(pts, az, el, fovy, 16 / 9)
        x, y, z = lu.project(pts, pos, look, fovy, 16 / 9)
        ok &= bool((z > 0).all() and np.abs(x).max() <= 0.97 and np.abs(y).max() <= 0.97
                   and max(np.abs(x).max(), np.abs(y).max()) > 0.9)
    check(ok, "fitted grid cameras frame every cell, tightly")
    L = lu.Lineup(["franka_robotiq", "ur7e_xhand"], ["cube_in_bowl", "can_on_plate"], width=64, height=48,
                  row_x=row_x, col_y=col_y, boxes=boxes)
    m = L.model
    names = {mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)}
    check(L.grid == (2, 2) and [(c.row, c.col) for c in L.cells] == [(0, 0), (0, 1), (1, 0), (1, 1)]
          and np.allclose([c.offset[:2] for c in L.cells], places)
          and {"c0_obj_red_cube", "c1_obj_blue_bowl", "c2_obj_yellow_can", "c3_obj_white_plate"} <= names
          and "c2_obj_red_cube" not in names
          and (m.light_mode[m.light_bodyid == 0] == int(mj.mjtCamLight.mjCAMLIGHT_FIXED)).all()
          and set(L.cams) == {"front", "oblique"}, "2 x 2 grid: places, each row's own objects, fixed lights")


def main() -> int:
    test_seed_ranges()
    test_joint_map()
    test_episode_view()
    test_viewer()
    test_native_collector()
    test_hand_source()
    test_reverse_targets()
    test_h1_2_inspire()
    test_h1_2_inspire_cei()
    test_layouts()
    test_camera_convention()
    test_gripper_table()
    test_reference_appearance()
    test_hd_film()
    test_clean_checks()
    test_floor_scene()
    test_tidybot_leaphand()
    test_tidybot_mobile()
    test_film_demos()
    test_replay_films()
    test_lineup()
    test_lineup_grid()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
