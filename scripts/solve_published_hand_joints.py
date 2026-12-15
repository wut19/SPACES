#!/usr/bin/env python3
"""Reconcile the published hand's joint parameterisation with this repo's.

THE PROBLEM
    The published XHand1 chain and this repo's hand are the same robot from the same
    official URDF, but they do not share a zero pose: driven with this repo's qpos the
    published fingers land elsewhere, 54-234 mm per link, giving a hand silhouette IoU of
    0.42 against ours. That is a correctness problem and not a cosmetic one -- the dataset
    stores this repo's qpos as the ACTION, so a hand rendered in a different pose than the
    action describes corrupts exactly the pairing a policy learns.

THE APPROACH
    Rather than guess signs and offsets, solve for them. For each hand joint, in
    topological order so that ancestors are already solved, search the published joint
    value that best reproduces the position of the corresponding link under this repo's
    model. Positions are used, not orientations, because a link's origin is a point: it is
    independent of whatever frame convention each model gives that link, whereas
    orientations differ by per-link conventions that are irrelevant here.

    Doing this at several input values then TESTS the assumption rather than assuming it:
    if the two parameterisations really differ by a sign and an offset, the solved values
    must lie on a straight line against the input, with slope +-1. The fit residual is
    reported, and a joint whose residual is large is flagged rather than silently encoded.

    Descendants cannot affect an ancestor's link position, so each joint is solved
    independently of the joints below it.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

# joint -> the link whose ORIGIN that joint actually moves. A hinge sits at its own body's
# origin, so rotating it leaves that body's origin fixed and moves the link BELOW it; an
# earlier version measured the joint's own body and got a perfectly flat objective, which
# the optimiser answered with slope 0 and the grid edge as the offset.
CHAINS = {
    "thumb":  [("xhand_right_hand_thumb_bend_joint",  "thumb_rota_link1"),
               ("xhand_right_hand_thumb_rota_joint1", "thumb_rota_link2"),
               ("xhand_right_hand_thumb_rota_joint2", "thumb_rota_tip")],
    "index":  [("xhand_right_hand_index_bend_joint",  "index_rota_link1"),
               ("xhand_right_hand_index_joint1",      "index_rota_link2"),
               ("xhand_right_hand_index_joint2",      "index_rota_tip")],
    "mid":    [("xhand_right_hand_mid_joint1",        "mid_link2"),
               ("xhand_right_hand_mid_joint2",        "mid_tip")],
    "ring":   [("xhand_right_hand_ring_joint1",       "ring_link2"),
               ("xhand_right_hand_ring_joint2",       "ring_tip")],
    "pinky":  [("xhand_right_hand_pinky_joint1",      "pinky_link2"),
               ("xhand_right_hand_pinky_joint2",      "pinky_tip")],
}
SAMPLES = (-0.3, 0.0, 0.3, 0.6, 0.9)


class Model:
    """One MuJoCo model with name-addressed hand joints and links."""

    def __init__(self, mjcf: Path, grafted: bool):
        import mujoco

        os.environ["SPACES_SIM_PUBLISHED_HAND"] = "on" if grafted else "off"
        os.environ["SPACES_SIM_PUBLISHED_PARTS"] = "off"
        import spaces.rendering.render_sim as RS
        import importlib

        importlib.reload(RS)
        # the camera is irrelevant here; any valid pose will do
        self.r = RS.SimRobotRenderer(mjcf, np.eye(4),
                                     np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]]),
                                     640, 480)
        self.mj = mujoco
        self.m, self.d = self.r.model, self.r.data
        self.prefix = "xhand_right_hand_hand_" if grafted else "xhand_right_hand_"
        self.root = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY,
                                      "xhand_right_hand_link")

    def link_pos(self, qmap: dict, link_suffix: str) -> np.ndarray:
        self.d.qpos[:] = 0
        for name, value in qmap.items():
            jid = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                self.d.qpos[self.m.jnt_qposadr[jid]] = value
        self.mj.mj_forward(self.m, self.d)
        bid = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_BODY,
                                 self.prefix + link_suffix)
        if bid < 0:
            raise KeyError(self.prefix + link_suffix)
        R = self.d.xmat[self.root].reshape(3, 3)
        return (self.d.xpos[bid] - self.d.xpos[self.root]) @ R

    def close(self):
        self.r.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mjcf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_residual_mm", type=float, default=1.5,
                    help="per-joint line-fit residual above which the joint is flagged")
    a = ap.parse_args()

    mjcf = Path(a.mjcf)
    ours = Model(mjcf, grafted=False)
    pub = Model(mjcf, grafted=True)

    solved: dict[str, dict] = {}
    print(f"{'joint':<38} {'slope':>7} {'offset':>8} {'line fit':>9} {'match':>9}")
    for _, chain in CHAINS.items():
        ancestors: list[str] = []
        for joint, link in chain:
            xs, ys, errs = [], [], []
            for q in SAMPLES:
                # ancestors held at zero in ours, and at their solved image in the published
                q_ours = {j: 0.0 for j in ancestors}
                q_ours[joint] = q
                target = ours.link_pos(q_ours, link)

                q_pub = {j: solved[j]["offset"] for j in ancestors}
                def err(x: float) -> float:
                    qq = dict(q_pub)
                    qq[joint] = x
                    return float(np.linalg.norm(pub.link_pos(qq, link) - target))

                # coarse sweep then a golden-section refinement: the objective is smooth
                # and one-dimensional, and a hinge can only trace a circle
                grid = np.linspace(-2.0, 2.0, 81)
                best = min(grid, key=err)
                lo, hi = best - 0.05, best + 0.05
                for _ in range(40):
                    m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
                    if err(m1) < err(m2):
                        hi = m2
                    else:
                        lo = m1
                x = 0.5 * (lo + hi)
                xs.append(q)
                ys.append(x)
                errs.append(err(x))

            A = np.vstack([np.asarray(xs), np.ones(len(xs))]).T
            (slope, offset), res, *_ = np.linalg.lstsq(A, np.asarray(ys), rcond=None)
            fit = float(np.sqrt(res[0] / len(xs))) if len(res) else 0.0
            match_mm = float(np.mean(errs)) * 1000
            flag = ""
            if fit > 0.02 or abs(abs(slope) - 1.0) > 0.05:
                flag = "  <-- not a sign+offset relation"
            if match_mm > a.max_residual_mm:
                flag += f"  <-- {match_mm:.1f} mm residual"
            solved[joint] = {"slope": round(float(slope), 6),
                             "offset": round(float(offset), 6),
                             "line_fit_rad": round(fit, 6),
                             "match_mm": round(match_mm, 3)}
            print(f"{joint:<38} {slope:+7.3f} {offset:+8.3f} {fit:9.4f} {match_mm:8.2f}mm{flag}")
            ancestors.append(joint)

    ours.close()
    pub.close()
    Path(a.out).write_text(json.dumps({
        "note": ("published_value = slope * our_value + offset, solved by matching the "
                 "position of each link's origin under this repo's model, in topological "
                 "order; line_fit_rad is the residual of the sign+offset assumption and "
                 "match_mm how closely the link positions coincide at the solution"),
        "samples_rad": list(SAMPLES),
        "joints": solved,
    }, indent=2) + "\n")
    print(f"\nwrote {a.out}")
    worst = max(v["match_mm"] for v in solved.values())
    print(f"worst per-joint position match: {worst:.2f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
