#!/usr/bin/env python
"""The label/fit loop: does the fitter recover a threshold that was planted?

The whole point of labelling is that every cutoff in the filter is currently a guess, twice
already measurably wrong. So the fitter has to be verified the same way the measurements
were: plant a decision boundary in synthetic data, and check it is recovered. A fitter that
cannot recover a known boundary cannot be trusted to find an unknown one.

Also pins the two things most likely to be silently wrong:
  * the objective. Maximising ACCURACY on mostly-good data is maximised by flagging
    nothing, which would return a useless threshold while reporting a high score.
  * refusing to fit. Three positives must produce "not fitted", not a confident number.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

_spec = importlib.util.spec_from_file_location(
    "fit_filter_thresholds", _REPO / "scripts" / "fit_filter_thresholds.py")
fit = importlib.util.module_from_spec(_spec)
sys.modules["fit_filter_thresholds"] = fit
_spec.loader.exec_module(fit)

from spaces.pipeline import label_review as lr  # noqa: E402

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  ok: {msg}")
    else:
        raise AssertionError(msg)


def _report(items: list) -> dict:
    return {"format": "cei_filter_report", "n_items": len(items), "items": items}


def _mk(n: int, true_cut: float, noise: float, rng) -> tuple:
    """Items whose label is decided by ``grasp_shift_excess_px`` crossing ``true_cut``."""
    items, labels = [], {}
    for i in range(n):
        v = float(rng.uniform(0, 100))
        it = {"dataset": "d", "target": "t", "ep": f"e{i}", "inner": f"i{i}",
              "camera": "ext1", "grasp_shift_excess_px": v, "reasons": [],
              "bytes": 999_999}
        bad = v > true_cut
        if rng.random() < noise:                      # a few mislabelled, as in real life
            bad = not bad
        items.append(it)
        labels[lr.item_key(it)] = {"truth": ["extrinsic"] if bad else ["good"],
                                   "predicted": ["good"], "accepted": False}
    return items, labels


def test_endpoints_work_under_a_proxy_prefix() -> None:
    """The viewer is reached through a reverse proxy on a cluster, under a path prefix.

    Observed: 'loading items failed: Unexpected token N, "Not found." is not valid JSON'.
    That body is not Python's -- send_error(404) returns HTML starting with <!DOCTYPE -- so
    the PROXY answered. The page was served at .../proxy/PORT/ while the script fetched an
    absolute /api/items, which escapes the prefix and lands on the proxy's own root.

    Two halves, both pinned: the client must build every URL from location.pathname, and
    the server must still recognise an endpoint if the proxy forwards the prefix instead of
    stripping it.
    """
    print("[test] endpoints survive a reverse-proxy path prefix")
    src = (_REPO / "src" / "spaces" / "pipeline" / "label_review.py").read_text()
    js = src[src.index("<script>"):]
    check("location.pathname.replace" in js,
          "the client derives a BASE from location.pathname")
    import re
    absolute = re.findall(r"""fetch\(\s*['"]/""", js)
    check(not absolute,
          f"no fetch uses an absolute path, which would escape the prefix "
          f"({len(absolute)} found)")
    check('src="${BASE}media/' in js or "src=`${BASE}media/" in js
          or '${BASE}media/' in js,
          "video sources are BASE-relative too")

    # server side: the same handler must answer under a prefix
    items = [{"dataset": "d", "target": "t", "ep": "e", "inner": "i", "camera": "ext1",
              "iou": 0.5, "reasons": [], "bytes": 9}]
    for it in items:
        it["_pred"] = lr.predicted(it)
        it["_bnd"] = lr.boundary_score(it)
    import threading
    from http.server import ThreadingHTTPServer
    import urllib.request
    with tempfile.TemporaryDirectory() as td:
        H = lr.make_handler(items, {}, Path(td) / "l.json", threading.Lock())
        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        port = srv.server_address[1]
        try:
            for prefix in ("", "/proxy/6007", "/a/b/c"):
                for ep in ("api/items?only=all&target=all&order=boundary",
                           "api/health"):
                    url = f"http://127.0.0.1:{port}{prefix}/{ep}"
                    d = json.loads(urllib.request.urlopen(url, timeout=10).read())
                    ok = ("items" in d) or ("items_loaded" in d)
                    check(ok, f"{prefix or '(no prefix)'} /{ep.split('?')[0]} answers JSON")
                idx = urllib.request.urlopen(
                    f"http://127.0.0.1:{port}{prefix}/", timeout=10).read()
                check(b"label review" in idx,
                      f"{prefix or '(no prefix)'}/ serves the page")
        finally:
            srv.shutdown()


def test_payload_is_always_parseable_and_small() -> None:
    """A single NaN in the report blanked the whole viewer, with no error anywhere.

    json.dumps writes BARE NaN for a non-finite float. That is not valid JSON: the
    browser's JSON.parse throws, the fetch promise rejects, and the page keeps its
    placeholder text -- indistinguishable from "no data" and invisible in the server log.
    Reproduced at cluster scale (12,084 items): the old payload was 2.1 MB and contained
    bare NaN; the slim one is 185 KB and parses.

    Two defences, both pinned here: the filter must not WRITE non-finite values, and the
    viewer must not SEND them even if it reads an older report.
    """
    print("[test] the payload is always parseable, and slim")
    import math
    poisoned = {"dataset": "d", "target": "t", "ep": "e", "inner": "i",
                "camera": "ext1", "iou": float("nan"),
                "grasp_shift_excess_px": float("inf"), "reasons": [],
                "seed_off_mask_px": -12.5, "bytes": 9,
                "grasp_pts_tgt": [[1.0, 2.0, 3.0]] * 2}
    poisoned["_pred"] = lr.predicted(poisoned)
    poisoned["_bnd"] = lr.boundary_score(poisoned)
    d = lr.slim(poisoned)
    blob = json.dumps(d, allow_nan=False)          # would raise on a bare NaN
    check(json.loads(blob) is not None, "the slimmed item serialises under allow_nan=False")
    check(d["iou"] is None, "NaN became null")
    check(d["grasp_shift_excess_px"] is None, "Infinity became null")
    check(d["seed_off_mask_px"] == -12.5, "finite values are untouched")
    check("grasp_pts_tgt" not in d,
          "bulky fields the page never shows are not sent at all")
    check(len(d) < 20, f"the slim item carries {len(d)} fields, not the report's full set")
    # and the filter itself must refuse to emit invalid JSON
    src = (_REPO / "scripts" / "filter_final_data.py").read_text()
    check("allow_nan=False" in src,
          "filter_final_data writes the report with allow_nan=False, so an unscrubbed "
          "non-finite value fails loudly instead of producing a file no parser accepts")


def test_fitter_recovers_a_planted_boundary() -> None:
    print("[test] the fitter recovers a planted decision boundary")
    rng = np.random.default_rng(0)
    for true_cut in (20.0, 55.0, 80.0):
        items, labels = _mk(400, true_cut, 0.03, rng)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "x_cei_final"
            root.mkdir(parents=True)
            (root / "_filter_report.json").write_text(json.dumps(_report(items)))
            (root / "_filter_labels.json").write_text(
                json.dumps({"labels": labels}))
            r = subprocess.run(
                [sys.executable, str(_REPO / "scripts" / "fit_filter_thresholds.py"),
                 "--final_root", str(root), "--bootstrap", "0", "--folds", "3"],
                capture_output=True, text=True, timeout=300)
            check(r.returncode == 0, f"cut={true_cut}: the fitter ran")
            got = None
            for line in r.stdout.splitlines():
                if "--max_grasp_shift_excess_px" in line and "->" in line:
                    got = float(line.split("->")[1].split()[0])
            check(got is not None,
                  f"cut={true_cut}: a threshold was reported ({got})")
            check(abs(got - true_cut) < 6.0,
                  f"cut={true_cut}: recovered {got:.1f}, within 6 of the truth")


def test_accuracy_objective_is_the_trap_it_is_warned_about() -> None:
    """With mostly-good data, accuracy is maximised by flagging nothing."""
    print("[test] the default objective is not fooled by class imbalance")
    rng = np.random.default_rng(1)
    items, labels = [], {}
    for i in range(400):
        bad = i < 12                                   # 3 % positives
        v = float(rng.uniform(70, 100) if bad else rng.uniform(0, 40))
        it = {"dataset": "d", "target": "t", "ep": f"e{i}", "inner": f"i{i}",
              "camera": "ext1", "grasp_shift_excess_px": v, "reasons": [],
              "bytes": 9}
        items.append(it)
        labels[lr.item_key(it)] = {"truth": ["extrinsic"] if bad else ["good"],
                                   "predicted": ["good"]}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "x_cei_final"
        root.mkdir(parents=True)
        (root / "_filter_report.json").write_text(json.dumps(_report(items)))
        (root / "_filter_labels.json").write_text(json.dumps({"labels": labels}))

        def run(obj):
            r = subprocess.run(
                [sys.executable, str(_REPO / "scripts" / "fit_filter_thresholds.py"),
                 "--final_root", str(root), "--objective", obj, "--bootstrap", "0",
                 "--folds", "3"], capture_output=True, text=True, timeout=300)
            rec = None
            for line in r.stdout.splitlines():
                if "recall" in line and "precision" in line:
                    rec = float(line.split("recall")[1].split()[0])
            return r, rec
        r_f1, rec_f1 = run("f1")
        check(rec_f1 is not None and rec_f1 > 0.8,
              f"f1 finds the 3% positives (recall {rec_f1})")
        r_acc, _ = run("accuracy")
        check("WARNING" in r_acc.stderr and "flagging nothing" in r_acc.stderr,
              "--objective accuracy warns that it is maximised by flagging nothing")


def test_too_few_positives_refuses_to_fit() -> None:
    print("[test] too few labels refuses to fit rather than inventing a cutoff")
    rng = np.random.default_rng(2)
    items, labels = _mk(40, 50.0, 0.0, rng)
    # keep only 3 positives labelled
    kept, n_pos = {}, 0
    for k, v in labels.items():
        if v["truth"] == ["extrinsic"]:
            if n_pos >= 3:
                continue
            n_pos += 1
        kept[k] = v
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "x_cei_final"
        root.mkdir(parents=True)
        (root / "_filter_report.json").write_text(json.dumps(_report(items)))
        (root / "_filter_labels.json").write_text(json.dumps({"labels": kept}))
        r = subprocess.run(
            [sys.executable, str(_REPO / "scripts" / "fit_filter_thresholds.py"),
             "--final_root", str(root), "--bootstrap", "0"],
            capture_output=True, text=True, timeout=300)
        check("NOT FITTED" in r.stdout,
              "reports NOT FITTED for a rule with 3 positive labels")
        check("Keeping the current default" in r.stdout,
              "and says it is keeping the current default")


def test_boundary_ordering_prioritises_informative_items() -> None:
    """Labelling a subset only pays off if the subset is the informative one."""
    print("[test] boundary ordering puts near-cutoff items first")
    near = {"grasp_shift_excess_px": 30.5}
    far = {"grasp_shift_excess_px": 300.0}
    none = {}
    check(lr.boundary_score(near) < lr.boundary_score(far),
          f"an item at 30.5 px scores lower (more informative) than one at 300 "
          f"({lr.boundary_score(near):.3f} < {lr.boundary_score(far):.3f})")
    check(lr.boundary_score(none) > 1e6,
          "an item with nothing measured sorts last, since it teaches nothing")
    check(lr.boundary_score({"surround_error": -46.0}) < 1.0,
          "the signed brightness measure is scored on its magnitude")


def test_predicted_labels_map_every_rule() -> None:
    """A rule missing from the vocabulary would be silently unscoreable."""
    print("[test] every filter reason maps to a label")
    mapped = {r for spec in lr.MODES.values() for r in spec["reasons"]}
    emitted = set()
    src = (_REPO / "scripts" / "filter_final_data.py").read_text()
    import re
    for m in re.finditer(r'r\.append\("([a-z_]+)"\)', src):
        emitted.add(m.group(1))
    missing = emitted - mapped
    check(not missing,
          f"every reason the filter emits has a label: {sorted(emitted)}")
    check(lr.predicted({"reasons": ["relight_too_dark", "extrinsic_low_iou"]})
          == ["extrinsic", "dark"] or
          set(lr.predicted({"reasons": ["relight_too_dark", "extrinsic_low_iou"]}))
          == {"extrinsic", "dark"},
          "several reasons collapse to several labels")
    check(lr.predicted({"reasons": []}) == ["good"],
          "no reason means the filter predicts good")
    for rule in fit.RULES:
        for _f, _d, flag in fit.RULES[rule][1]:
            check(flag in fit.DEFAULTS, f"{rule}: {flag} has a recorded default")


def main() -> int:
    test_predicted_labels_map_every_rule()
    test_boundary_ordering_prioritises_informative_items()
    test_too_few_positives_refuses_to_fit()
    test_accuracy_objective_is_the_trap_it_is_warned_about()
    test_endpoints_work_under_a_proxy_prefix()
    test_payload_is_always_parseable_and_small()
    test_fitter_recovers_a_planted_boundary()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
