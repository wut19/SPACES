"""Run SPACES on simulated demonstrations: Franka + Robotiq -> a target robot.

    python -m spaces.sim.convert --cei_root data/sim_franka_cei --target ur7e_xhand

Every stage is the production one, called the way ``spaces.pipeline.stream`` calls it and
reading its knobs from ``configs/spaces.yaml``. What differs:

* **extrinsics** are the simulator's exact camera poses (``<cei_root>/<cam>_ext_param``,
  written by ``spaces.sim.collect``) instead of a fit -- DROID's warm start needs DROID
  metadata, and an exact pose isolates the stages under test;
* **the target robot is drawn with MuJoCo** (``spaces.rendering.render_sim``) instead of
  RoboGS: the robot the policy later drives is a MuJoCo robot, so this is the renderer
  whose output it will see;
* **retargeting** moves the source contact points 1 cm into the grasp
  (``--functional_offset``) and groups the UR7e-XHand's thumb against its four fingers
  (``configs/cei/ur7e_xhand/contact_groups.sim.json``), so the hand closes onto the
  object; production retargeting uses neither;
* **SAM 3** is prompted at 2 frames instead of 3 (``--sam3_prompt_frames``).

Roots follow the pipeline's naming, which ``scripts/filter_final_data.py`` relies on::

    <name>_cei               input, from spaces.sim.collect
    <name>_cei_intermediate  masks/ inpainted/ extrinsic/ aligned/ renders/
    <name>_cei_final         <target>/<ep>/<ep>/{<ep>.json, ext1.mp4, ext2.mp4}

Stages (``--stages``, in order; each skips work that is already done):

    masks      SAM 3 ("robotic arm"), or --masks gt: the simulator's exact robot masks
    inpaint    ProPainter, or --inpaint gt: the scene rendered without the robot
    qa         masks and backgrounds scored against the simulator's truth (_sim_qa.json)
    extrinsic  per-episode copies of the ground-truth camera poses
    align      spaces.cei.align_dataset, --source (default franka_robotiq) -> --target
    render     MuJoCo render of the target + composite over the background
    finalize   deliverable tree (aligned json + task_instruction + sim metadata + mp4s)
    filter     scripts/filter_final_data.py, the production deliverable filter
    export     scripts/cei_to_lerobot.py --schema full --episode_unit camera
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parents[3]
CAMERAS = ("ext1", "ext2")
STAGES = ("masks", "inpaint", "qa", "extrinsic", "align", "render", "finalize", "filter",
          "export")
DEFAULT_SAM3 = Path("~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt").expanduser()


# ── roots and episodes ───────────────────────────────────────────────────────
def derive_roots(cei_root: Path) -> tuple[Path, Path]:
    cei_root = Path(cei_root).resolve()
    if not cei_root.name.endswith("_cei"):
        raise SystemExit(f"FATAL: {cei_root} must be named <name>_cei, as the pipeline and "
                         f"its filter derive <name>_cei_intermediate / _cei_final from it")
    return (cei_root.with_name(cei_root.name + "_intermediate"),
            cei_root.with_name(cei_root.name + "_final"))


def find_episodes(cei_root: Path) -> list[Path]:
    """Episode JSONs: ``<ep>/<ep>/<ep>.json`` (the dir holding ``<dirname>.json``)."""
    out = []
    for d in sorted(p for p in Path(cei_root).iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        for inner in sorted(p for p in d.iterdir() if p.is_dir()):
            j = inner / f"{inner.name}.json"
            if j.is_file():
                out.append(j)
    return out


def _run(cmd: list[str], log: Path, *, env: dict | None = None, retries: int = 0) -> int:
    """Run a pipeline tool, logging to ``log``. ``retries`` re-runs a failed invocation,
    which is cheap for the --skip_existing tools: only the failed items are redone (a
    ProPainter subprocess was seen to die with SIGSEGV once and succeed on the rerun)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    rc = 1
    for attempt in range(retries + 1):
        tag = "" if attempt == 0 else f"  (retry {attempt})"
        print(f"[convert] $ {' '.join(cmd)}{tag}\n[convert]   log -> {log}", flush=True)
        t0 = time.time()
        with log.open("a" if attempt else "w") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT),
                                env={**os.environ, **(env or {})}).returncode
        print(f"[convert]   exit {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
        if rc == 0:
            break
    return rc


def _tail(log: Path, n: int = 15) -> str:
    try:
        return "\n".join(log.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _frames(path: Path) -> int:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()


def episode_view(cei: Path, eps: list[Path], root: Path) -> Path:
    """A root holding ONLY ``eps``, in the CEI layout, for the dataset-mode tools.

    obtain_mask and inpainting take a whole root (``--input_dir``) and walk it, so a shard
    must hand them a root with just its own episodes, or every GPU would segment the whole
    dataset. Directories are real and the files are symlinks, because pathlib's ``rglob``
    (which both tools use) does not descend into symlinked directories. The relative path
    of each episode is unchanged, so outputs land exactly where the full root would put
    them.
    """
    if root.exists():
        shutil.rmtree(root)
    for j in eps:
        d = root / j.parent.relative_to(cei)
        d.mkdir(parents=True, exist_ok=True)
        for f in (j, *(j.parent / v for v in ("ext1.mp4", "ext2.mp4", "wrist1.mp4"))):
            if f.is_file():
                (d / f.name).symlink_to(f.resolve())
    return root


def _default_stage_root() -> str:
    """Scratch for the render's PNG staging: RAM when there is room, else /tmp.

    A render writes two PNGs per frame for the compositor to read back; on a container's
    overlayfs that I/O dominated the earlier simulation renders (moving it to /dev/shm was
    most of an 11x speed-up), so RAM is preferred whenever it has a few GB to spare.
    """
    try:
        st = os.statvfs("/dev/shm")
        if st.f_bavail * st.f_frsize > 8 * 1024 ** 3:
            return "/dev/shm/spaces_sim_render"
    except OSError:
        pass
    return str(Path(tempfile.gettempdir()) / "spaces_sim_render")


# ── stages ───────────────────────────────────────────────────────────────────
def stage_masks(a, cei: Path, inter: Path, eps: list[Path]) -> None:
    from spaces import layout

    if a.masks == "gt":
        n = 0
        for j in eps:
            rel = j.parent.relative_to(cei)
            for cam in CAMERAS:
                src = j.parent / "_gt" / cam / "masks"
                dst = layout.mask_dir(inter, rel, cam)
                if dst.is_dir() and len(list(dst.glob("*.png"))) == len(list(src.glob("*.png"))):
                    continue
                for png in sorted(src.glob("*.png")):
                    _link_or_copy(png, dst / png.name)
                shutil.copy2(src.parent / "mask_summary.txt", dst.parent / "mask_summary.txt")
                n += 1
        print(f"[convert] masks (ground truth): {n} camera(s) linked")
        return
    ckpt = Path(a.sam3_checkpoint).expanduser()
    if not ckpt.is_file():
        raise SystemExit(f"FATAL: SAM 3 checkpoint not found at {ckpt} (--sam3_checkpoint)")
    # The orchestrator's settings (configs/spaces.yaml, pipeline.stream), passed explicitly
    # because obtain_mask's own section does not carry them -- except the prompt frames,
    # see --sam3_prompt_frames.
    cmd = [a.python, "-u", "-m", "spaces.masking.obtain_mask",
           "--input_dir", str(a.tool_root), "--output_dir", str(inter),
           "--cameras", *CAMERAS, "--prompts", *a.sam3_prompt,
           "--sam3_checkpoint", str(ckpt),
           "--sam3_det_thresh", str(a.sam3_det_thresh), "--sam3_keep_top_k", "5",
           "--sam3_prompt_frames", str(a.sam3_prompt_frames),
           "--skip_existing", "--continue_on_error"]
    log = inter / "_sim_logs" / f"masks{a.log_suffix}.log"
    if _run(cmd, log, env={"CUDA_VISIBLE_DEVICES": str(a.gpu)}, retries=1) != 0:
        raise SystemExit(f"FATAL: SAM 3 failed\n{_tail(log)}")


def stage_inpaint(a, cei: Path, inter: Path, eps: list[Path]) -> None:
    from spaces import layout

    if a.inpaint == "gt":
        n = 0
        for j in eps:
            rel = j.parent.relative_to(cei)
            for cam in CAMERAS:
                dst = layout.inpaint_mp4(inter, rel, cam)
                if not dst.is_file():
                    _link_or_copy(j.parent / "_gt" / cam / "background.mp4", dst)
                    n += 1
        print(f"[convert] inpaint (ground-truth background): {n} camera(s) linked")
        return
    cmd = [a.python, "-u", "-m", "spaces.inpainting.inpainting",
           "--input_dir", str(a.tool_root), "--mask_root", str(inter), "--output_dir", str(inter),
           "--cameras", *CAMERAS, "--fp16", "--skip_existing", "--continue_on_error"]
    if a.propainter_dir:
        cmd += ["--propainter_dir", str(Path(a.propainter_dir).resolve())]
    log = inter / "_sim_logs" / f"inpaint{a.log_suffix}.log"
    env = {"CUDA_VISIBLE_DEVICES": str(a.gpu),
           # one ProPainter per shard runs at once on this node
           "SPACES_PROPAINTER_CONCURRENCY": os.environ.get("SPACES_PROPAINTER_CONCURRENCY",
                                                         str(a.num_shards))}
    if _run(cmd, log, env=env, retries=1) != 0:
        raise SystemExit(f"FATAL: ProPainter failed\n{_tail(log)}")


def stage_extrinsic(a, cei: Path, inter: Path, eps: list[Path]) -> None:
    from spaces import layout

    for cam in CAMERAS:
        src = layout.shared_extrinsic_json(cei, cam)
        if not src.is_file():
            raise SystemExit(f"FATAL: {src} missing -- collect with spaces.sim.collect")
        for j in eps:
            dst = layout.extrinsic_json(inter, j.parent.relative_to(cei), cam)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    print(f"[convert] extrinsic: ground-truth poses for {len(eps)} episode(s) x {len(CAMERAS)}")


def _align_one(job: tuple) -> tuple[str, int, float]:
    python, cei, inter, source, target, ep_json, gpu, log, threads, extra = job
    t0 = time.time()
    cmd = [python, "-u", "-m", "spaces.cei.align_dataset", "--in_root", cei, "--out_root", inter,
           "--source", source, "--target", target, "--episode_json", ep_json,
           "--skip_existing", *extra]
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, str(threads))
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT),
                            env=env).returncode
    return ep_json, rc, time.time() - t0


def stage_align(a, cei: Path, inter: Path, eps: list[Path]) -> None:
    from spaces import layout

    todo = []
    for j in eps:
        rel = j.parent.relative_to(cei)
        aj = layout.aligned_json(inter, rel, j.stem, a.target)
        if not (aj.is_file() and aj.with_suffix("").with_suffix(".qpos.npy").is_file()):
            todo.append(j)
    print(f"[convert] align: {len(todo)} of {len(eps)} episode(s) to do, "
          f"{a.align_workers} at a time on GPU {a.gpu}")
    from spaces.cpu_budget import usable_cores

    logs = inter / "_sim_logs" / "align"
    # Every shard on the node runs align_workers of these at once, and torch would
    # otherwise give each one a thread per core.
    threads = max(1, usable_cores() // max(1, a.num_shards * a.align_workers))
    # The simulation's retargeting settings; production's defaults are no offset and no
    # contact-group variant (see --functional_offset). --align_arg comes last, so it wins.
    extra = ["--functional_offset", f"{a.functional_offset:g}",
             "--contact_groups_variant", "sim", *a.align_arg]
    jobs = [(a.python, str(cei), str(inter), a.source, a.target, str(j), a.gpu,
             str(logs / f"{j.stem}.log"), threads, extra) for j in todo]
    failed = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, a.align_workers)) as pool:
        for k, fut in enumerate(as_completed([pool.submit(_align_one, jb) for jb in jobs]), 1):
            ep, rc, dt = fut.result()
            if rc != 0:
                failed.append(ep)
            print(f"[convert]   align {k}/{len(jobs)} {'ok  ' if rc == 0 else 'FAIL'} "
                  f"{Path(ep).stem}  {dt:.0f}s  (elapsed {(time.time() - t0) / 60:.1f} min)",
                  flush=True)
    if failed:
        print(f"[convert] align FAILED for {len(failed)}: see {logs}", file=sys.stderr)
        for ep in failed[:5]:
            print(_tail(logs / f"{Path(ep).stem}.log", 8), file=sys.stderr)
    return len(failed)


def target_mjcf(target: str) -> Path:
    """The target robot's MJCF, from the embodiment registry (franka_robotiq's is
    panda_2f85.xml; the others are assets/<target>/mjcf/<target>.xml)."""
    from spaces.cei.embodiments import EMBODIMENTS

    return Path(str(EMBODIMENTS[target]["model"]))


def _render_one(job: dict) -> dict:
    """Target render + composite for one (episode, camera), in the RoboGS layout."""
    import cv2
    import numpy as np

    from spaces import layout
    from spaces.rendering import render_cei_episode as R
    from spaces.rendering.render_sim import render_episode_frames
    from spaces.sim.appearance import render_hook
    from spaces.sim.recorder import VideoWriter

    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(job["gpu"])
    cei, inter, ep_json, cam, target = (Path(job["cei"]), Path(job["inter"]),
                                        Path(job["ep_json"]), job["camera"], job["target"])
    rel = ep_json.parent.relative_to(cei)
    res = {"ep": rel.parts[0], "camera": cam, "status": "ok", "frames": 0}
    t0 = time.time()
    stage = Path(job["stage_root"]) / f"{rel.parts[0]}_{cam}_{os.getpid()}"
    try:
        rdir = layout.render_dir(inter, rel, target, cam)
        comp = rdir / "composite_over_inpainted.mp4"
        robot_mp4 = rdir / "videos" / f"cei_{cam}_deform_robot.mp4"
        if comp.is_file() and robot_mp4.is_file() and not job["overwrite"]:
            res["status"] = "skip (exists)"
            return res
        ext_json = layout.extrinsic_json(inter, rel, cam)
        aligned = layout.aligned_json(inter, rel, ep_json.stem, target)
        aligned_npy = aligned.with_suffix("").with_suffix(".qpos.npy")
        bg = layout.inpaint_mp4(inter, rel, cam)
        for p in (ext_json, aligned, aligned_npy, bg):
            if not p.is_file():
                res["status"] = f"missing input: {p}"
                return res
        ext = json.loads(ext_json.read_text())
        T = np.asarray(ext["T_cam_in_urdf_root"], dtype=float)
        k = ext["intrinsics"]
        K = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]], dtype=float)
        qpos = np.load(aligned_npy)
        joints = json.loads(aligned.read_text()).get("qpos_joints")
        mjcf = target_mjcf(target)
        view = f"cei_{cam}"
        src = json.loads(ep_json.read_text())
        # the composited robot casts / receives no shadows, like the source scene it replaces
        # and the robot in the evaluation scene the data is meant for
        n = render_episode_frames(mjcf_path=mjcf, T_cam_in_root=T, K=K,
                                  width=int(k["width"]), height=int(k["height"]),
                                  qpos=qpos, joint_names=joints, out_dir=stage / view,
                                  appearance=render_hook(target), shadows=False)
        fps = float(src.get("fps") or 15.0)
        rdir.mkdir(parents=True, exist_ok=True)
        tmp = rdir / f".composite.{os.getpid()}.mp4"
        # relight OFF: source and target are drawn by the same renderer under the same
        # lights, so there is no photometric gap for it to correct.
        R._composite_over_inpainted(
            episode_rel=rel / f"{ep_json.stem}.json", camera=cam, out_dir=stage, view=view,
            out_mp4=tmp, inpainted_root=inter, inpainted_mp4=bg, fps=int(round(fps)),
            mask_source="alpha", mask_threshold=6, mask_hard=False, mask_dilate=0,
            target=target, aligned_npy=aligned_npy, ext_json=ext_json, device="cpu",
            relight=False)
        if not tmp.is_file():
            res["status"] = "composite produced no mp4"
            return res
        os.replace(tmp, comp)
        # The robot-only render, where the pipeline's own tools look for it
        # (filter_final_data's pixel checks read videos/cei_<cam>_deform_robot.mp4).
        frames = sorted((stage / view).glob("sim_robot_step*.png"),
                        key=lambda p: int(p.stem.split("step")[1].split("_")[0]))
        frames = [p for p in frames if not p.stem.endswith("_alpha")]
        vw = VideoWriter(robot_mp4.with_name(f".{robot_mp4.name}.{os.getpid()}.mp4"),
                         int(k["width"]), int(k["height"]), fps)
        for p in frames:
            vw.write(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
        vw.close()
        os.replace(vw.path, robot_mp4)
        res["frames"] = n
        res["composite_frames"] = _frames(comp)
    except Exception as exc:                                         # noqa: BLE001
        import traceback

        res["status"] = f"{type(exc).__name__}: {exc}"
        res["traceback"] = traceback.format_exc(limit=5)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        res["seconds"] = round(time.time() - t0, 1)
    return res


def stage_render(a, cei: Path, inter: Path, eps: list[Path]) -> None:
    import multiprocessing as mp
    import xml.etree.ElementTree as ET

    from spaces.rendering.render_sim import apply_sim_appearance
    from spaces.sim.appearance import (appearance_path, has_reference_appearance, load_reference_appearance,
                                     render_hook)

    # render_cei_episode sizes the compositor's threads by this (cores // concurrency);
    # the spawned workers inherit it. Every shard on the node runs render_workers of them.
    os.environ.setdefault("SPACES_RENDER_CONCURRENCY",
                          str(max(1, a.num_shards * a.render_workers)))
    # The renderer derives palette textures next to the MJCF on first use; deriving them
    # once here means the workers find them instead of all writing the same files at once.
    # A target with a reference appearance does not use them; loading it here instead
    # fails fast, before any worker starts, if its files are missing.
    mjcf = target_mjcf(a.target)
    hook = render_hook(a.target)
    if has_reference_appearance(a.target):
        load_reference_appearance()
        print(f"[convert] render: reference appearance {appearance_path()}")
    elif hook is not None:
        print(f"[convert] render: {a.target}'s own MJCF materials (as in its simulator scene)")
    else:
        apply_sim_appearance(ET.parse(mjcf).getroot(), mjcf.parent)
    jobs = [{"cei": str(cei), "inter": str(inter), "ep_json": str(j), "camera": cam,
             "target": a.target, "gpu": a.gpu, "overwrite": a.overwrite_render,
             "stage_root": a.stage_root} for j in eps for cam in CAMERAS]
    print(f"[convert] render: {len(jobs)} (episode, camera) pair(s), {a.render_workers} worker(s)")
    bad = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, a.render_workers),
                             mp_context=mp.get_context("spawn")) as pool:
        for k, fut in enumerate(as_completed([pool.submit(_render_one, jb) for jb in jobs]), 1):
            r = fut.result()
            ok = r["status"] in ("ok", "skip (exists)")
            if not ok:
                bad.append(r)
            if not ok or k % 10 == 0 or k == len(jobs):
                print(f"[convert]   render {k}/{len(jobs)} {r['ep']}[{r['camera']}] "
                      f"{r['status']} frames={r.get('frames')} {r.get('seconds')}s  "
                      f"(elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)
    for r in bad[:5]:
        print(r.get("traceback", ""), file=sys.stderr)
    if bad:
        print(f"[convert] render FAILED for {len(bad)} pair(s)", file=sys.stderr)
    return len(bad)


def stage_finalize(a, cei: Path, inter: Path, final: Path, eps: list[Path]) -> None:
    """The deliverable tree, with the language instruction and the sim provenance.

    The aligned json carries the target trajectory but not the instruction (the aligner
    copies only a few top-level keys), and cei_to_lerobot takes the LeRobot ``task`` from
    ``task_instruction``. It is written into BOTH the aligned json and the deliverable, so
    a later re-finalize by any tool keeps it.
    """
    from spaces import layout

    done = missing = 0
    for j in eps:
        rel = j.parent.relative_to(cei)
        src = json.loads(j.read_text())
        aligned = layout.aligned_json(inter, rel, j.stem, a.target)
        comps = {cam: layout.render_dir(inter, rel, a.target, cam) / "composite_over_inpainted.mp4"
                 for cam in CAMERAS}
        if not aligned.is_file() or not any(p.is_file() for p in comps.values()):
            missing += 1
            continue
        blob = json.loads(aligned.read_text())
        extra = {"task_instruction": src.get("task_instruction"),
                 "sim": src.get("sim"),
                 "source_episode": str(j)}
        if any(blob.get(k) != v for k, v in extra.items()):
            blob.update(extra)
            tmp = aligned.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(blob, indent=1))
            os.replace(tmp, aligned)
        dst = final / a.target / rel
        dst.mkdir(parents=True, exist_ok=True)
        deliverable = gripper_deliverable(a.target, blob)
        if deliverable is None:
            shutil.copy2(aligned, dst / aligned.name)
        else:
            (dst / aligned.name).write_text(json.dumps(deliverable, indent=1))
        for cam, p in comps.items():
            if p.is_file():
                shutil.copy2(p, dst / f"{cam}.mp4")
        done += 1
    print(f"[convert] finalize: {done} episode(s) delivered to {final / a.target}"
          + (f", {missing} incomplete (not aligned or not rendered)" if missing else ""))


def gripper_deliverable(target: str, blob: dict) -> dict | None:
    """The aligned blob with qpos in the simulated robot's own state, what spaces.sim's scene
    steps and what a policy for that robot reads and commands (eval.gripper_state), for a
    target whose SPACES model has more joints than that state:

    * a parallel gripper (franka_robotiq): arm joints + the gripper's measured opening, 8
      values, instead of the 2F-85 linkage the SPACES kinematic model solves;
    * a hand with coupled joints (h1_2_inspire): arm joints + the actuated hand joints, 13
      values, the coupled followers dropped.

    The intermediate aligned json, which the renderer and the filter read, keeps the model's
    full joint vector. None for every other target."""
    import numpy as np

    from spaces.sim.eval import gripper_state
    from spaces.sim.robots import get_robot

    joints = list(blob.get("qpos_joints") or [])
    q = np.asarray([f["qpos"] for f in blob.get("frames", [])], dtype=float)
    if not joints or q.ndim != 2:
        return None
    joints2, q2 = gripper_state(target, joints, q)
    if joints2 == joints:
        return None
    out = dict(blob)
    n_arm = len(get_robot(target).arm_joints)
    out.update(qpos_dim=len(joints2), qpos_joints=joints2, arm_joints=joints2[:n_arm],
               hand_joints=joints2[n_arm:], model_joints=joints)
    if get_robot(target).is_gripper:
        out["gripper_linkage_joints"] = joints
    frames = []
    for f, row in zip(blob["frames"], q2):
        g = dict(f)
        g.update(qpos=[float(v) for v in row], arm_positions=[float(v) for v in row[:n_arm]],
                 hand_positions=[float(v) for v in row[n_arm:]])
        frames.append(g)
    out["frames"] = frames
    return out


def _qa_one(job: tuple) -> dict:
    """Masks and background of one (episode, camera) against the simulator's truth."""
    import cv2
    import numpy as np

    from spaces import layout

    cei, inter, ep_json, cam = (Path(job[0]), Path(job[1]), Path(job[2]), job[3])
    rel = ep_json.parent.relative_to(cei)
    gt_dir = ep_json.parent / "_gt" / cam
    out = {"ep": rel.parts[0], "camera": cam}
    mdir = layout.mask_dir(inter, rel, cam)
    gts = sorted((gt_dir / "masks").glob("*.png"))
    if not gts or not mdir.is_dir():
        out["note"] = "no masks to score"
        return out
    k5 = np.ones((11, 11), np.uint8)
    ious, foreign = [], []
    gt_masks = []
    for g in gts:
        G = cv2.imread(str(g), cv2.IMREAD_GRAYSCALE) > 127
        S = cv2.imread(str(mdir / g.name), cv2.IMREAD_GRAYSCALE)
        S = np.zeros_like(G) if S is None else S > 127
        gt_masks.append(G)
        ious.append((G & S).sum() / max(1, (G | S).sum()))
        # Mask pixels well away from the robot are something ELSE that ProPainter will
        # now erase -- typically the object the gripper held. Precision cannot show it
        # (a 300 px cube against a 20k px arm is 1.5%), the largest such blob can.
        extra = (S & ~(cv2.dilate(G.astype(np.uint8), k5) > 0)).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(extra, connectivity=8)
        foreign.append(int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0)
    ious = np.asarray(ious)
    foreign = np.asarray(foreign)
    out.update(mask_iou_mean=round(float(ious.mean()), 4),
               mask_iou_min=round(float(ious.min()), 4),
               foreign_blob_frames=int((foreign > 150).sum()), frames=len(gts),
               foreign_blob_px_max=int(foreign.max()))
    bg_gt, bg = gt_dir / "background.mp4", layout.inpaint_mp4(inter, rel, cam)
    if bg.is_file() and bg_gt.is_file() and bg.resolve() != bg_gt.resolve():
        ca, cb = cv2.VideoCapture(str(bg)), cv2.VideoCapture(str(bg_gt))
        errs, t = [], 0
        while True:
            oa, fa = ca.read()
            ob, fb = cb.read()
            if not (oa and ob) or t >= len(gt_masks):
                break
            if t % 5 == 0:
                M = cv2.dilate(gt_masks[t].astype(np.uint8), k5) > 0
                if M.any():
                    d = (fa.astype(np.float32) - fb.astype(np.float32))[M]
                    errs.append(float(np.sqrt((d ** 2).mean())))
            t += 1
        if errs:
            out["inpaint_rmse_in_robot_region"] = round(float(np.mean(errs)), 2)
    return out


def stage_qa(a, cei: Path, inter: Path, eps: list[Path]) -> None:
    """How far the pipeline's masks and backgrounds are from the truth, per view."""
    jobs = [(str(cei), str(inter), str(j), cam) for j in eps for cam in CAMERAS
            if (j.parent / "_gt" / cam / "masks").is_dir()]
    if not jobs:
        print("[convert] qa: no ground truth recorded (collected with --no_gt)")
        return
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as pool:
        rows = list(pool.map(_qa_one, jobs))
    scored = [r for r in rows if "mask_iou_mean" in r]
    report = {"masks": a.masks, "inpaint": a.inpaint, "items": rows}
    if scored:
        import numpy as np

        bad = [r for r in scored if r["foreign_blob_frames"] > 0.2 * r["frames"]]
        report["summary"] = {
            "views": len(scored),
            "mask_iou_mean": round(float(np.mean([r["mask_iou_mean"] for r in scored])), 4),
            "mask_iou_worst_view": round(float(min(r["mask_iou_min"] for r in scored)), 4),
            "views_with_foreign_object_masked": len(bad),
            "inpaint_rmse_in_robot_region": (round(float(np.mean(
                [r["inpaint_rmse_in_robot_region"] for r in scored
                 if "inpaint_rmse_in_robot_region" in r])), 2)
                if any("inpaint_rmse_in_robot_region" in r for r in scored) else None),
        }
        print(f"[convert] qa: {json.dumps(report['summary'])}")
        for r in bad[:10]:
            print(f"[convert]   foreign object in the mask: {r['ep']}[{r['camera']}] "
                  f"{r['foreign_blob_frames']}/{r['frames']} frames, blob up to "
                  f"{r['foreign_blob_px_max']} px")
    out = inter / f"_sim_qa{a.log_suffix}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"[convert] qa report -> {out}")


def stage_filter(a, final: Path) -> None:
    # --rescan: the filter otherwise reuses <final>/_review_catalogue.json, which only lists
    # the deliverables present when it was written -- a second target finalized into the same
    # root later was never judged, and the export then admitted none of it.
    cmd = [a.python, "-u", str(REPO_ROOT / "scripts" / "filter_final_data.py"),
           "--final_root", str(final), "--workers", str(a.workers), "--procs",
           str(max(1, a.workers // 2)), "--source", a.source, "--rescan", *a.filter_arg]
    log = final.parent / f"{final.name}_filter.log"
    if _run(cmd, log) != 0:
        raise SystemExit(f"FATAL: filter failed\n{_tail(log, 30)}")
    print(_tail(log, 40))


def stage_export(a, final: Path) -> None:
    report = final / "_filter_report.json"
    if not report.is_file() and not a.no_filter:
        raise SystemExit(f"FATAL: {report} missing. Run the filter stage, or pass --no_filter "
                         f"to export every deliverable unjudged.")
    out = Path(a.lerobot_root).resolve()
    cmd = [a.python, "-u", str(REPO_ROOT / "scripts" / "cei_to_lerobot.py"),
           "--final_root", str(final), "--out_root", str(out), "--schema", "full",
           "--episode_unit", "camera", "--targets", a.target, "--workers", str(a.workers),
           "--cameras", *a.export_cameras,
           "--default_prompt", "pick up the object and place it"]
    if a.no_filter:
        cmd.append("--no_filter")
    if a.export_include:
        cmd += ["--include", a.export_include]
    if a.lerobot_python:
        cmd += ["--lerobot_python", a.lerobot_python]
    log = out.parent / f"{out.name}_export.log"
    if _run(cmd, log) != 0:
        raise SystemExit(f"FATAL: export failed\n{_tail(log, 30)}")
    print(_tail(log, 25))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cei_root", required=True, help="<name>_cei, from spaces.sim.collect")
    ap.add_argument("--source", default="franka_robotiq",
                    help="robot that recorded the demonstrations: franka_robotiq (spaces.sim.collect), "
                         "or a dexterous robot recorded by spaces.sim.collect_robot --layout cei")
    ap.add_argument("--target", default="ur7e_xhand")
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    ap.add_argument("--masks", choices=("sam3", "gt"), default="sam3")
    ap.add_argument("--inpaint", choices=("propainter", "gt"), default="propainter")
    ap.add_argument("--sam3_checkpoint", default=os.environ.get("SPACES_SAM3_CHECKPOINT",
                                                                 str(DEFAULT_SAM3)))
    ap.add_argument("--sam3_prompt", nargs="+", default=["robotic arm"],
                    help="SAM 3 text prompt(s); with several, the robot mask is their union "
                         "(spaces.masking.obtain_mask --prompts)")
    ap.add_argument("--sam3_det_thresh", type=float, default=0.7)
    ap.add_argument("--sam3_prompt_frames", type=int, default=2,
                    help="frames SAM 3 is prompted at, evenly spaced (production: 3). With 3 "
                         "the middle prompt lands while the gripper HOLDS the object, and SAM 3 "
                         "then tracks the object as part of the 'robotic arm' through the whole "
                         "clip, so ProPainter erases it from every frame (measured on the smoke "
                         "set: 89-99%% of the cube/can covered in 2 of 3 tasks). 2 prompts at the "
                         "first and last frame, where the arm is clear of the objects: mask "
                         "precision 0.999 and no object.")
    ap.add_argument("--lerobot_root", default=None,
                    help="LeRobot export root (default: data/lerobot_<name>)")
    ap.add_argument("--export_cameras", nargs="+", default=list(CAMERAS), choices=CAMERAS,
                    help="cameras exported to LeRobot, one training episode per camera "
                         "(default: ext1 ext2)")
    ap.add_argument("--export_include", default=None,
                    help="export only episodes whose name matches this regex, e.g. "
                         "'^cube_in_bowl_' for a one-task dataset")
    ap.add_argument("--lerobot_python", default=None,
                    help="python with LeRobot installed, to verify the export loads")
    ap.add_argument("--no_filter", action="store_true",
                    help="export without a filter report (every deliverable, unjudged)")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--align_workers", type=int, default=2)
    ap.add_argument("--functional_offset", type=float, default=0.01,
                    help="cei.align_dataset --functional_offset (m): the source contact points "
                         "move this far into the grasp in the similarity, so the target's fingers "
                         "close onto the object (production's default is 0; 0 here reproduces it)")
    ap.add_argument("--filter_arg", action="append", default=[],
                    help="one extra filter_final_data argument for this run, as a single token "
                         "(repeatable), e.g. --filter_arg=--min_grasp_cover=0.10")
    ap.add_argument("--align_arg", action="append", default=[],
                    help="one extra cei.align_dataset argument for this run, as a single token "
                         "(repeatable), e.g. --align_arg=--per_frame_epochs=100")
    ap.add_argument("--render_workers", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8, help="CPU workers (filter, export)")
    ap.add_argument("--overwrite_render", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N episodes only")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--stage_root", default=None,
                    help="scratch for the render's PNG staging (default: /dev/shm when it has "
                         "over 8 GB free, else the system temp dir)")
    ap.add_argument("--propainter_dir", default=None,
                    help="ProPainter checkout holding weights/ (default: the inpainting tool's "
                         "own, thirdparty/ProPainter)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1,
                    help="process only episodes[shard::num_shards]. Run the per-episode stages "
                         "(masks inpaint extrinsic align render) once per shard, each on its "
                         "own --gpu, then qa finalize filter export once without sharding")
    a = ap.parse_args(argv)
    if not 0 <= a.shard < a.num_shards:
        raise SystemExit(f"FATAL: --shard {a.shard} is outside 0..{a.num_shards - 1}")
    whole = {"filter", "export"} & set(a.stages)
    if a.num_shards > 1 and whole:
        raise SystemExit(f"FATAL: {sorted(whole)} judge the whole final root; run them once "
                         f"without --num_shards after every shard has finished")
    if a.stage_root is None:
        a.stage_root = _default_stage_root()

    cei = Path(a.cei_root).resolve()
    inter, final = derive_roots(cei)
    if a.lerobot_root is None:
        a.lerobot_root = str(cei.parent / f"lerobot_{cei.name[: -len('_cei')]}")
    eps = find_episodes(cei)
    if a.limit:
        eps = eps[: a.limit]
    n_all = len(eps)
    eps = eps[a.shard::a.num_shards]
    if not eps:
        raise SystemExit(f"FATAL: no episodes under {cei}"
                         + (f" for shard {a.shard}/{a.num_shards}" if a.num_shards > 1 else ""))
    a.log_suffix = f".shard{a.shard}of{a.num_shards}" if a.num_shards > 1 else ""
    print(f"[convert] {len(eps)} episode(s)"
          + (f" (shard {a.shard} of {a.num_shards}, {n_all} in all)" if a.num_shards > 1 else "")
          + f": {cei.name} ({a.source}) -> {a.target}   masks={a.masks} inpaint={a.inpaint}")
    print(f"[convert] intermediate {inter}\n[convert] final        {final}")
    inter.mkdir(parents=True, exist_ok=True)
    # SAM 3 and ProPainter walk a whole root; this one holds exactly these episodes (the
    # shard, --limit, and never a crashed collection's .staging/).
    view = Path(tempfile.gettempdir()) / "spaces_sim_views" / f"{cei.name}{a.log_suffix}.{os.getpid()}"
    a.tool_root = episode_view(cei, eps, view)
    (inter / "_sim_convert.json").write_text(json.dumps(
        {"masks": a.masks, "inpaint": a.inpaint, "source": a.source, "target": a.target,
         "extrinsic": "ground_truth", "renderer": "mujoco (spaces.rendering.render_sim)"},
        indent=1))
    t0 = time.time()
    failures: dict[str, int] = {}
    try:
        for s in STAGES:
            if s not in a.stages:
                continue
            ts = time.time()
            print(f"\n[convert] ===== {s} =====", flush=True)
            n_failed = None
            if s == "masks":
                stage_masks(a, cei, inter, eps)
            elif s == "inpaint":
                stage_inpaint(a, cei, inter, eps)
            elif s == "qa":
                stage_qa(a, cei, inter, eps)
            elif s == "extrinsic":
                stage_extrinsic(a, cei, inter, eps)
            elif s == "align":
                n_failed = stage_align(a, cei, inter, eps)
            elif s == "render":
                n_failed = stage_render(a, cei, inter, eps)
            elif s == "finalize":
                stage_finalize(a, cei, inter, final, eps)
            elif s == "filter":
                stage_filter(a, final)
            elif s == "export":
                stage_export(a, final)
            if n_failed:
                failures[s] = n_failed
            print(f"[convert] {s} took {(time.time() - ts) / 60:.1f} min", flush=True)
    finally:
        shutil.rmtree(view, ignore_errors=True)
    print(f"\n[convert] all stages done in {(time.time() - t0) / 60:.1f} min")
    if failures:
        print(f"[convert] INCOMPLETE: {failures} item(s) failed; rerun to retry them "
              f"(finished work is skipped)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
