#!/usr/bin/env python3
"""Tests for the unified spaces YAML config (src/spaces/config.py + configs/spaces.yaml).

Runs on plain CPython with only PyYAML — it does NOT import the heavy CLI
modules (torch / mujoco / cv2 ...). Instead it:

  * exercises ``apply_config`` against synthetic argparse parsers to prove the
    CLI > config > default precedence, required-arg relaxation, required
    mutually-exclusive-group relaxation, and ``~`` expansion;
  * statically parses every wired CLI module's source with ``ast`` to collect
    its real argparse ``dest`` names, then checks that every key in the module's
    YAML section is a valid dest (no typos) and that the module actually calls
    ``apply_config("<the section id>")``.

Run:  python tests/test_config.py
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from spaces import config as cfg  # noqa: E402

CONFIG_PATH = _REPO_ROOT / "configs" / "spaces.yaml"        # lean, pipeline-focused
FULL_CONFIG_PATH = _REPO_ROOT / "configs" / "spaces.full.yaml"   # exhaustive reference

# The modules a `pipeline.stream` run spawns. The shipped (lean) config must
# cover these, because that is what it is for; the full config must cover
# everything.
PIPELINE_MODULES = {
    "pipeline.stream",
    "dataset.droid2cei",
    "masking.obtain_mask",
    "inpainting.inpainting",
    "fitting.fit_cei",
    "extrinsic.fit_extrinsic",
    "cei.align_dataset",
    "rendering.render_cei_episode",
}

# module section id  ->  source file implementing that CLI
MODULE_FILES = {
    "dataset.droid2cei": "src/spaces/dataset/droid2cei.py",
    "masking.obtain_mask": "src/spaces/masking/obtain_mask.py",
    "inpainting.inpainting": "src/spaces/inpainting/inpainting.py",
    "fitting.fit_cei": "src/spaces/fitting/fit_cei.py",
    "extrinsic.fit_extrinsic": "src/spaces/extrinsic/fit_extrinsic.py",
    "extrinsic.gui_web": "src/spaces/extrinsic/gui_web.py",
    "rendering.render_embodiment": "src/spaces/rendering/render_embodiment.py",
    "rendering.render_cei_episode": "src/spaces/rendering/render_cei_episode.py",
    "cei.align_dataset": "src/spaces/cei/align_dataset.py",
    "cei.functional_alignment": "src/spaces/cei/functional_alignment.py",
    "cei.functional_calibration": "src/spaces/cei/functional_calibration.py",
    "cei.functional_visualizer": "src/spaces/cei/functional_visualizer.py",
    "cei.trajectory_visualizer": "src/spaces/cei/trajectory_visualizer.py",
    "pipeline.stream": "src/spaces/pipeline/stream.py",
    "pipeline.final_review": "src/spaces/pipeline/final_review.py",
    "pipeline.label_review": "src/spaces/pipeline/label_review.py",
    "scripts.filter_final_data": "scripts/filter_final_data.py",
    "scripts.cei_to_lerobot": "scripts/cei_to_lerobot.py",
}


# --------------------------------------------------------------------------- #
# tiny assert helpers
# --------------------------------------------------------------------------- #
_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if not cond:
        raise AssertionError(msg)
    _passed += 1
    print(f"  ok: {msg}")


# --------------------------------------------------------------------------- #
# static argparse-dest extraction (no heavy imports)
# --------------------------------------------------------------------------- #
def _dest_from_add_argument(call: ast.Call) -> str | None:
    # explicit dest= wins
    for kw in call.keywords:
        if kw.arg == "dest" and isinstance(kw.value, ast.Constant):
            return kw.value.value
    opt_strings = [a.value for a in call.args
                   if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    if not opt_strings:
        return None
    longs = [o for o in opt_strings if o.startswith("--")]
    shorts = [o for o in opt_strings if o.startswith("-") and not o.startswith("--")]
    positionals = [o for o in opt_strings if not o.startswith("-")]
    if longs:
        return longs[0][2:].replace("-", "_")
    if positionals:
        return positionals[0].replace("-", "_")
    if shorts:
        return shorts[0][1:].replace("-", "_")
    return None


def dests_in_file(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    out: set[str] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            d = _dest_from_add_argument(node)
            if d:
                out.add(d)
    return out


def apply_config_ids_in_file(path: Path) -> list[str]:
    """Return the section ids passed to apply_config(...) in a module."""
    tree = ast.parse(path.read_text())
    ids = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "apply_config" and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)):
            ids.append(node.args[1].value)
    return ids


# --------------------------------------------------------------------------- #
# 1. functional precedence tests against synthetic parsers
# --------------------------------------------------------------------------- #
def _write_tmp_yaml(text: str) -> Path:
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    f.write(text)
    f.close()
    return Path(f.name)


def test_precedence():
    print("[test] precedence CLI > config > default")
    yaml_path = _write_tmp_yaml(
        "common:\n"
        "  device: cuda\n"
        "demo.mod:\n"
        "  device: cpu\n"          # module overrides common
        "  epochs: 42\n"
        "  home_path: ~/models/x.pt\n"
    )

    def build():
        p = argparse.ArgumentParser()
        p.add_argument("--device", default="mps")
        p.add_argument("--epochs", type=int, default=1)
        p.add_argument("--home_path", default=None)
        p.add_argument("--untouched", default="keep")
        return p

    # config supplies values, no CLI -> config wins over hard-coded default
    p = build()
    cfg.apply_config(p, "demo.mod", argv=["--config", str(yaml_path)])
    a = p.parse_args(["--config", str(yaml_path)])
    check(a.device == "cpu", "module section overrides common (device=cpu)")
    check(a.epochs == 42, "config value used when no CLI (epochs=42)")
    check(a.untouched == "keep", "arg absent from config keeps argparse default")
    check(a.home_path.endswith("/models/x.pt") and "~" not in a.home_path,
          "~ expanded in config path value")

    # CLI overrides config
    p = build()
    cfg.apply_config(p, "demo.mod", argv=["--config", str(yaml_path), "--epochs", "7"])
    a = p.parse_args(["--config", str(yaml_path), "--epochs", "7"])
    check(a.epochs == 7, "CLI overrides config (epochs=7)")
    check(a.device == "cpu", "config still applies to non-CLI args (device=cpu)")

    # common applies when module lacks its own section for a key
    p = build()
    cfg.apply_config(p, "other.mod", argv=["--config", str(yaml_path)])
    a = p.parse_args(["--config", str(yaml_path)])
    check(a.device == "cuda", "common applies to a module with no own section")

    yaml_path.unlink()


def test_required_relaxation():
    print("[test] required-arg + required-group relaxation")
    yaml_path = _write_tmp_yaml(
        "demo.req:\n"
        "  out: data/out\n"
        "  input_dir: data/in\n"
    )

    def build():
        p = argparse.ArgumentParser()
        p.add_argument("--out", required=True)
        grp = p.add_mutually_exclusive_group(required=True)
        grp.add_argument("--video")
        grp.add_argument("--input_dir")
        return p

    # Without config: parsing with no args must fail (required not satisfied).
    p_noconf = build()
    failed = False
    try:
        p_noconf.parse_args([])
    except SystemExit:
        failed = True
    check(failed, "baseline: required args error when neither CLI nor config give them")

    # With config satisfying both the required arg and the required group.
    p = build()
    cfg.apply_config(p, "demo.req", argv=["--config", str(yaml_path)])
    a = p.parse_args(["--config", str(yaml_path)])
    check(a.out == "data/out", "config satisfies required --out")
    check(a.input_dir == "data/in", "config satisfies required mutually-exclusive group")

    # CLI member of the group still works and overrides.
    p = build()
    cfg.apply_config(p, "demo.req", argv=["--config", str(yaml_path), "--video", "v.mp4"])
    a = p.parse_args(["--config", str(yaml_path), "--video", "v.mp4"])
    check(a.video == "v.mp4", "CLI group member honored after relaxation")

    yaml_path.unlink()


def test_unknown_keys_ignored():
    print("[test] unknown/foreign config keys are ignored for a parser")
    yaml_path = _write_tmp_yaml("demo.mod:\n  device: cpu\n  not_a_flag: 5\n")
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    cfg.apply_config(p, "demo.mod", argv=["--config", str(yaml_path)])
    a = p.parse_args(["--config", str(yaml_path)])
    check(a.device == "cpu", "known key applied")
    check(not hasattr(a, "not_a_flag"), "unknown key not injected into namespace")
    yaml_path.unlink()


# --------------------------------------------------------------------------- #
# 2. validate the shipped configs/spaces.yaml against real module dests
# --------------------------------------------------------------------------- #
def _module_dests() -> tuple[dict[str, set[str]], set[str]]:
    all_dests: set[str] = set()
    module_dests: dict[str, set[str]] = {}
    for mod, rel in MODULE_FILES.items():
        d = dests_in_file(_REPO_ROOT / rel)
        module_dests[mod] = d
        all_dests |= d
    return module_dests, all_dests


def _check_config_file(path: Path, required: set[str], label: str) -> None:
    """Every section is a real module, every key a real flag of that module."""
    check(path.is_file(), f"{label} exists: {path}")
    data = cfg.load_config(path)
    check(isinstance(data, dict), f"{label}: top-level YAML is a mapping")
    module_dests, all_dests = _module_dests()

    for sec in [k for k in data if k != cfg.COMMON_SECTION]:
        check(sec in MODULE_FILES, f"{label}: section '{sec}' is a known module id")
    for mod in sorted(required):
        check(mod in data, f"{label}: module '{mod}' has a section")
    for mod, sec in data.items():
        if mod == cfg.COMMON_SECTION or mod not in module_dests:
            continue
        for key in (sec or {}):
            check(key in module_dests[mod],
                  f"{label}: {mod}: key '{key}' matches a real --flag dest")
    for key in (data.get(cfg.COMMON_SECTION) or {}):
        check(key in all_dests,
              f"{label}: common key '{key}' is used by at least one module")


def test_shipped_config_matches_modules():
    print("[test] configs/spaces.yaml (lean) keys map to real argparse dests")
    # The shipped config is deliberately pipeline-focused: it must cover every
    # stage a stream run spawns, and may omit the standalone-only tools.
    _check_config_file(CONFIG_PATH, PIPELINE_MODULES, "spaces.yaml")

    print("[test] configs/spaces.full.yaml documents every wired CLI")
    _check_config_file(FULL_CONFIG_PATH, set(MODULE_FILES), "spaces.full.yaml")


# Which flags the orchestrator passes itself for each stage it spawns. A key the
# orchestrator passes can never be set from the config (an explicit flag wins), so
# the shipped config must NOT list it — otherwise it looks configurable and
# silently is not.
_STAGE_OWNERS = {
    "dataset.droid2cei": [("src/spaces/pipeline/stream.py", "cmd_droid2cei")],
    "masking.obtain_mask": [("src/spaces/pipeline/stream.py", "cmd_sam3"),
                            ("src/spaces/pipeline/stream.py", "_fused_worker_cmd")],
    "inpainting.inpainting": [("src/spaces/pipeline/stream.py", "cmd_propainter"),
                              ("src/spaces/pipeline/stream.py", "_fused_worker_cmd")],
    "cei.align_dataset": [("src/spaces/pipeline/stream.py", "cmd_align")],
    "fitting.fit_cei": [("src/spaces/pipeline/stream.py", "cmd_fit_cei"),
                        ("src/spaces/pipeline/stream.py", "cmd_ensure_extrinsic")],
    # fit_extrinsic is spawned by fit_cei, so that command owns its flags
    "extrinsic.fit_extrinsic": [("src/spaces/fitting/fit_cei.py", "_build_fit_cmd")],
    "rendering.render_cei_episode": [("src/spaces/pipeline/stream.py", "cmd_render")],
}


def _flags_passed(rel: str, fn: str) -> set[str]:
    src = (_REPO_ROOT / rel).read_text()
    m = re.search(r"\ndef " + fn + r"\(.*?(?=\ndef )", src, re.S)
    return set(re.findall(r'"--([A-Za-z_0-9]+)"', m.group(0))) if m else set()


def _owned_settable(mod: str) -> tuple[set[str], set[str]]:
    dests = dests_in_file(_REPO_ROOT / MODULE_FILES[mod])
    owned = set()
    for rel, fn in _STAGE_OWNERS[mod]:
        owned |= _flags_passed(rel, fn)
    owned &= dests
    return owned, dests - owned - {"config", "help"}


def test_pipeline_config_is_honest():
    """spaces.yaml must not advertise keys the orchestrator overrides.

    This is the invariant that matters for the file people edit: a key listed
    here that the orchestrator passes itself looks configurable and silently is
    not (an explicit flag always beats the config). Users are free to trim the
    file, so *coverage* is checked against the reference config instead.
    """
    print("[test] spaces.yaml lists no key the orchestrator overrides")
    data = cfg.load_config(CONFIG_PATH)
    for mod in _STAGE_OWNERS:
        owned, _ = _owned_settable(mod)
        section = data.get(mod) or {}
        for key in sorted(owned):
            check(key not in section,
                  f"{mod}: key '{key}' is passed by the orchestrator, so it must "
                  f"NOT be an active key in spaces.yaml")


def test_reference_config_documents_every_stage_param():
    """spaces.full.yaml must document every stage param a stream run can set."""
    print("[test] spaces.full.yaml documents every settable stage param")
    data = cfg.load_config(FULL_CONFIG_PATH)
    raw = FULL_CONFIG_PATH.read_text()
    commented = set(re.findall(r"^\s*#\s*([A-Za-z_0-9]+):", raw, re.M))
    shared = set(data.get(cfg.COMMON_SECTION) or {})
    # Per-invocation values the README documents as "must still be passed":
    # a warm-start pose and the dashboard URL only exist for one specific run.
    per_invocation = {"init_extrinsic", "warmstart_server"}
    for mod in _STAGE_OWNERS:
        _, settable = _owned_settable(mod)
        section = data.get(mod) or {}
        for key in sorted(settable - per_invocation):
            check(key in section or key in commented or key in shared,
                  f"{mod}: settable key '{key}' is documented in spaces.full.yaml")


def test_modules_wired_correctly():
    print("[test] each module imports and calls apply_config with its own id")
    for mod, rel in MODULE_FILES.items():
        src = (_REPO_ROOT / rel).read_text()
        check("apply_config" in src and "from spaces.config import apply_config" in src,
              f"{rel} imports apply_config")
        ids = apply_config_ids_in_file(_REPO_ROOT / rel)
        check(mod in ids, f"{rel} calls apply_config(..., '{mod}')")


def main() -> int:
    test_precedence()
    test_required_relaxation()
    test_unknown_keys_ignored()
    test_shipped_config_matches_modules()
    test_pipeline_config_is_honest()
    test_reference_config_documents_every_stage_param()
    test_modules_wired_correctly()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
