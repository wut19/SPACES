"""Robot preview: a robot in the simulation scene at given joint configurations.

For checking a new robot's placement and look before converting data to it. ``--poses`` is a
JSON file {"<label>": {"<joint>": value, ...}, ...} (joints not named stay at 0; the robot's
state joints and any other joint of its model, e.g. coupled finger joints, may be named);
each pose is rendered in the scene of ``--task`` with layout ``--seed`` from ext1, ext2 and a
wide view from the robot's left-front, and tiled into one image per pose under ``--out``.
Physics is not stepped (kinematics only), so objects stay where the layout put them. Needs a
renderer (EGL).

    python -m spaces.sim.robot_preview --robot xarm7_dex3-1 --poses poses.json --out data/sim_robot_preview
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

WIDE = {"name": "wide", "pos": (1.05, 1.15, 0.95), "lookat": (0.25, 0.10, 0.20), "fovy": 60.0}


def main(argv=None) -> int:
    import cv2
    import mujoco as mj

    from .scene import EXTERIOR_CAMERAS, CameraSpec, SimScene

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True)
    ap.add_argument("--poses", required=True, help="JSON file {label: {joint: value}}")
    ap.add_argument("--tasks", nargs="+", default=["cube_in_bowl", "can_on_plate"])
    ap.add_argument("--seed", type=int, default=5000000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    poses = json.loads(Path(a.poses).read_text())
    out = Path(a.out) / a.robot
    out.mkdir(parents=True, exist_ok=True)
    cams = tuple(EXTERIOR_CAMERAS) + (CameraSpec(WIDE["name"], WIDE["pos"], WIDE["lookat"], WIDE["fovy"]),)
    report = {}
    for task in a.tasks:
        sc = SimScene(a.robot, task, cameras=cams, wrist_camera=False)
        for label, q in poses.items():
            sc.reset(a.seed)
            m, d = sc.model, sc.data
            for name, v in q.items():
                j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
                if j < 0:
                    raise SystemExit(f"FATAL: {a.robot} has no joint {name}")
                d.qpos[m.jnt_qposadr[j]] = float(v)
            mj.mj_forward(m, d)
            tiles = []
            for c in cams:
                img = cv2.cvtColor(sc.render(c.name), cv2.COLOR_RGB2BGR)
                cv2.putText(img, f"{c.name} {task} {label}", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                tiles.append(img)
                cv2.imwrite(str(out / f"{task}_{label}_{c.name}.png"), img)
            cv2.imwrite(str(out / f"{task}_{label}.jpg"),
                        np.concatenate([cv2.resize(t, (480, 360)) for t in tiles], axis=1),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            contacts = sum(1 for i in range(d.ncon) if sc.robot_geom[d.contact[i].geom1] != sc.robot_geom[d.contact[i].geom2]
                           and d.contact[i].dist < -0.002)
            report[f"{task}/{label}"] = {"robot_scene_penetrations": contacts}
            print(f"[robot_preview] {a.robot} {task} {label}: robot-scene penetrations > 2 mm: "
                  f"{contacts}", flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"[robot_preview] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
