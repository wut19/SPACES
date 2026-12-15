#!/usr/bin/env python
"""The embodiment registry agrees with what is actually on disk.

Every entry is a set of promises that nothing else checks, and each one fails quietly:

* ``ee_link`` names a body. If it is misspelled, ``mj_name2id`` returns -1 and the
  end-effector pose regulariser silently regularises nothing, while the filter's arm checks
  silently measure nothing. Neither raises.
* the model resolves under ``assets/<name>/mjcf/``. The resolver falls back to the old flat
  layout on purpose, so a half-migrated tree keeps working -- which also means a genuinely
  missing model surfaces later as a MuJoCo parse error deep inside a render.
* rendering needs ``data/config``, ``data/initial_poses`` and ``robogs/``; ALIGNING
  additionally needs authored ``configs/cei/<name>/contact_points.json``. An embodiment can
  legitimately have the first without the second -- it is then renderable but not
  retargetable -- so that is reported rather than failed.

Entries whose model is absent are skipped, not failed: the registry deliberately lists more
embodiments than any one checkout holds.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

try:
    import mujoco
except Exception:
    print("SKIP: mujoco not installed", file=sys.stderr)
    raise SystemExit(0)

from spaces.cei.embodiments import (  # noqa: E402
    ASSET_ROOT,
    EMBODIMENTS,
    contact_points_path,
)

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  ok: {msg}")
    else:
        raise AssertionError(msg)


def main() -> int:
    present, absent, renderable, alignable = [], [], [], []
    for name, spec in EMBODIMENTS.items():
        model = Path(str(spec["model"]))
        (present if model.is_file() else absent).append(name)

    check(bool(present), f"{len(present)} registered embodiment(s) resolve a model on disk")
    if absent:
        print(f"  note: {len(absent)} entr(ies) have no model here and are skipped: "
              f"{', '.join(absent)}")

    print("\n[test] every present model loads and its ee_link names a real body")
    for name in present:
        spec = EMBODIMENTS[name]
        model = Path(str(spec["model"]))
        if model.suffix.lower() == ".urdf":
            # URDFs are not loaded by MuJoCo -- the registry auto-detects the format, and
            # these go to the extrinsic fitter's own loader. MuJoCo cannot even decode their
            # .dae meshes. What matters here is that their mesh references resolve, which is
            # exactly what an asset move breaks.
            import re
            refs = sorted(set(re.findall(r'filename="([^"]+)"', model.read_text())))
            bad = [r for r in refs if not (model.parent / r).exists()]
            check(not bad,
                  f"{name}: URDF, {len(refs)} mesh ref(s) all resolve"
                  + (f" — MISSING {bad[:2]}" if bad else ""))
            continue
        try:
            m = mujoco.MjModel.from_xml_path(str(model))
        except Exception as exc:
            raise AssertionError(f"{name}: {model} failed to load: {exc}")
        ee = spec.get("ee_link")
        if ee is None:
            print(f"  note: {name} declares no ee_link (no EE regulariser, no arm checks)")
            continue
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ee)
        check(bid >= 0, f"{name}: ee_link {ee!r} is body {bid}")

    print("\n[test] the model lives under mjcf/ after the asset reorganisation")
    for name in present:
        model = Path(str(EMBODIMENTS[name]["model"]))
        # The flat fallback is intentional, so this is a note when it is taken rather than a
        # failure -- an unmigrated tree is valid, just not the current shape.
        if model.parent.name == "mjcf":
            check(True, f"{name}: {model.parent.parent.name}/mjcf/{model.name}")
        else:
            print(f"  note: {name} resolved via the FLAT fallback ({model.parent.name}/"
                  f"{model.name}) — that tree has not been migrated")

    print("\n[test] render inputs vs alignment inputs, per embodiment")
    for name in present:
        d = ASSET_ROOT / name
        have_render = all([
            (d / "data" / "config" / f"{name}_semantics.json").is_file(),
            (d / "data" / "initial_poses" / f"{name}_initial.npy").is_file(),
            (d / "robogs").is_dir(),
        ])
        have_align = bool(contact_points_path(name))
        if have_render:
            renderable.append(name)
        if have_align:
            alignable.append(name)
        state = ("render+align" if have_render and have_align else
                 "RENDER ONLY — needs configs/cei/%s/contact_points.json" % name
                 if have_render else
                 "align only" if have_align else "neither")
        print(f"  {name:22s} {state}")
    check(bool(renderable), f"{len(renderable)} embodiment(s) have complete render inputs")
    only_render = sorted(set(renderable) - set(alignable))
    if only_render:
        print(f"\n  note: {len(only_render)} embodiment(s) can be rendered but NOT "
              f"retargeted until contact points are authored: {', '.join(only_render)}")
        print("        python -m spaces.cei.functional_calibration --embodiment "
              f"{only_render[0]}")

    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
