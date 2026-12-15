#!/usr/bin/env python3
"""Fit the filter's thresholds to reviewed labels, honestly.

    python scripts/fit_filter_thresholds.py
    python scripts/fit_filter_thresholds.py --objective balanced --folds 5
    python scripts/fit_filter_thresholds.py --write_config my_run.yaml

Reads ``_filter_report.json`` (measurements for everything) and ``_filter_labels.json``
(ground truth for the reviewed subset, from ``python -m spaces.pipeline.label_review``) and
prints the threshold for each rule, the command line to use them, and how much to believe
it.

WHY NOT JUST MAXIMISE ACCURACY
==============================
Because accuracy is the wrong objective here and would give a useless answer. If 95 % of
the data is good, "flag nothing" scores 95 % accuracy while catching zero defects. So the
default objective is F1 over the positive class, and ``--objective balanced`` (mean of
recall and specificity) and ``youden`` are offered as alternatives; raw ``accuracy`` is
available but warned about.

WHAT THIS DOES AND DOES NOT ESTABLISH
=====================================
Each rule is one threshold on one measurement, so sweeping every observed value finds the
GLOBAL optimum for that rule -- there is no local minimum to get stuck in and no
initialisation to worry about. A rule with two measures is a 2-D grid, because they
combine with OR.

The honest caveats, all reported per rule rather than buried:

* THE OPTIMUM IS OPTIMISTIC. Picking the best cutoff on the same labels used to score it
  overfits, badly when positives are few. So k-fold cross-validation is reported next to
  the in-sample score: fit on k-1 folds, score on the held-out one. Trust the CV number.
* FEW POSITIVES MEANS NO FIT. Under ``--min_positives`` (default 8) the rule is reported
  as unfittable and the current default is kept, rather than inventing a threshold from
  three examples.
* A BOOTSTRAP INTERVAL shows how much the chosen cutoff moves under resampling. A wide
  interval means the labels do not determine it, whatever the point estimate says.
* LABELS ARE NOT A RANDOM SAMPLE if they were collected in ``boundary`` order, which is
  the sensible way to collect them. That deliberate concentration near the cutoff is good
  for locating a boundary and bad for estimating prevalence, so counts like "% of the
  dataset flagged" are computed from the FULL report, never from the labelled subset.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spaces.pipeline.label_review import MODES, item_key  # noqa: E402

# rule -> (label it should predict, measures with direction)
# A measure is (report field, "above"|"below", the CLI flag that sets it).
RULES: dict = {
    # Each rule is fitted against the label it CAN predict. IoU is a whole-arm silhouette
    # overlap, so it is scored against gross misplacement only; the grasp offset is scored
    # against the offset label. 'extrinsic' is accepted for the offset rule too, because
    # labels made before the two were separated could have meant either -- reported when
    # it happens, since those are ambiguous evidence.
    "extrinsic_low_iou": ("extrinsic", [("iou", "below", "--min_iou")]),
    "extrinsic_gripper_offmask": ("extrinsic", [("seed_off_mask_px", "above",
                                                "--max_seed_off_mask_px")]),
    "extrinsic_grasp_offset": ("offset|extrinsic",
                               [("grasp_shift_excess_px", "above",
                                 "--max_grasp_shift_excess_px")]),
    "extrinsic_gripper_misaligned": ("extrinsic",
                                    [("ext_gripper_cover", "below",
                                      "--min_ext_gripper_cover")]),
    "grasp_pad_offset": ("offset", [("pad_tip_max_mm", "above",
                                    "--max_pad_tip_mm")]),
    "grasp_no_contact": ("offset", [("grasp_cover", "below",
                                     "--min_grasp_cover")]),
    "arm_descend_up": ("arm", [("descend_up_excess", "above",
                                "--max_descend_up_excess")]),
}
DEFAULTS = {"--min_iou": 0.45, "--max_grasp_shift_excess_px": 40.0,
            "--min_grasp_cover": 0.25, "--max_pad_tip_mm": 50.0, "--min_ext_gripper_cover": 0.40, "--max_seed_off_mask_px": 25.0,
            "--max_descend_up_excess": 0.15}


def score(tp: int, fp: int, fn: int, tn: int, objective: str) -> float:
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    if objective == "f1":
        return 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    if objective == "balanced":
        return 0.5 * (rec + spec)
    if objective == "youden":
        return rec + spec - 1.0
    return (tp + tn) / max(1, tp + fp + fn + tn)


def confusion(vals: np.ndarray, pos: np.ndarray, cuts, directions) -> tuple:
    """OR across measures, which is how the filter combines them."""
    fire = np.zeros(len(pos), dtype=bool)
    for j, (cut, d) in enumerate(zip(cuts, directions)):
        col = vals[:, j]
        ok = ~np.isnan(col)
        fire[ok] |= (col[ok] < cut) if d == "below" else (col[ok] > cut)
    tp = int((fire & pos).sum())
    fp = int((fire & ~pos).sum())
    fn = int((~fire & pos).sum())
    tn = int((~fire & ~pos).sum())
    return tp, fp, fn, tn


def candidates(col: np.ndarray, direction: str, n_max: int = 60) -> np.ndarray:
    v = col[~np.isnan(col)]
    if not len(v):
        return np.array([])
    qs = np.unique(np.percentile(v, np.linspace(0, 100, min(n_max, len(v) + 1))))
    # midpoints between observed values, so a cutoff never sits exactly on a sample
    mid = (qs[:-1] + qs[1:]) / 2 if len(qs) > 1 else qs
    return np.unique(np.concatenate([mid, qs]))


def best_threshold(vals: np.ndarray, pos: np.ndarray, directions, objective: str,
                   grid_max: int = 40) -> tuple:
    """Exhaustive sweep (1-D) or grid (2-D). Returns (cuts, score)."""
    grids = [candidates(vals[:, j], directions[j], grid_max)
             for j in range(vals.shape[1])]
    grids = [g if len(g) else np.array([np.inf if d == "below" else -np.inf])
             for g, d in zip(grids, directions)]
    best, best_s = None, -1.0
    if len(grids) == 1:
        for c in grids[0]:
            s = score(*confusion(vals, pos, [c], directions), objective)
            if s > best_s:
                best, best_s = [float(c)], s
    else:
        for c0 in grids[0]:
            for c1 in grids[1]:
                s = score(*confusion(vals, pos, [c0, c1], directions), objective)
                if s > best_s:
                    best, best_s = [float(c0), float(c1)], s
    return best, best_s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final_root", nargs="+", default=None)
    ap.add_argument("--objective", default="f1",
                    choices=["f1", "balanced", "youden", "accuracy"],
                    help="what to maximise. NOT accuracy by default: with mostly-good "
                         "data, flagging nothing already scores high on it")
    ap.add_argument("--folds", type=int, default=5,
                    help="cross-validation folds; the CV score is the one to trust")
    ap.add_argument("--bootstrap", type=int, default=200,
                    help="resamples for the threshold's confidence interval (0 skips)")
    ap.add_argument("--min_positives", type=int, default=8,
                    help="below this many labelled positives a rule is reported as "
                         "unfittable rather than fitted to noise")
    ap.add_argument("--write_config", default=None,
                    help="also write the fitted values as a YAML fragment")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    roots = ([Path(r) for r in a.final_root] if a.final_root
             else [q.parent for q in sorted(Path("data").glob(
                 "*_cei_final/_filter_report.json"))])
    items, labels = [], {}
    for r in roots:
        try:
            for it in json.loads((r / "_filter_report.json").read_text())["items"]:
                items.append(it)
        except Exception as exc:
            print(f"[fit] {r}: {type(exc).__name__}: {exc}", file=sys.stderr)
        p = r / "_filter_labels.json"
        if p.is_file():
            try:
                labels.update(json.loads(p.read_text()).get("labels") or {})
            except Exception as exc:
                print(f"[fit] {p}: {exc}", file=sys.stderr)
    if not items:
        print("FATAL: no _filter_report.json found", file=sys.stderr)
        return 1
    if not labels:
        print("FATAL: no _filter_labels.json found. Label some items first:\n"
              "  python -m spaces.pipeline.label_review --order boundary",
              file=sys.stderr)
        return 1

    # last write wins; a duplicate key means the same deliverable in two reports
    by_key = {}
    for it in items:
        by_key[item_key(it)] = it
    lab_items = [(by_key[k], v) for k, v in labels.items() if k in by_key]
    print(f"[fit] {len(items)} measured item(s), {len(labels)} labelled, "
          f"{len(lab_items)} matched")
    if not lab_items:
        print("FATAL: no labelled item matches the report — was the report regenerated "
              "with different roots?", file=sys.stderr)
        return 1
    legacy = sum(1 for _, v in lab_items
                 if "extrinsic" in (v.get("truth") or [])
                 and "offset" not in (v.get("truth") or []))
    if legacy:
        print(f"[fit] {legacy} label(s) use 'extrinsic' without 'offset'. Those predate "
              f"the split between gross misplacement and a grasp offset, so they count as "
              f"ambiguous evidence for the offset rule. Re-label them with 'o' if the "
              f"robot's overall pose was fine.")
    n_corr = sum(1 for _, v in lab_items
                 if sorted(v.get("truth") or []) != sorted(v.get("predicted") or []))
    print(f"[fit] you corrected the filter on {n_corr} of {len(lab_items)} "
          f"({100 * n_corr / len(lab_items):.0f}%)")
    if a.objective == "accuracy":
        print("[fit] WARNING: --objective accuracy is maximised by flagging nothing when "
              "most data is good. Prefer f1 or balanced.", file=sys.stderr)

    rng = np.random.default_rng(a.seed)
    fitted, report = {}, []
    print()
    for rule, (label_spec, measures) in RULES.items():
        want = set(label_spec.split("|"))
        keep, pos_l = [], []
        for it, lv in lab_items:
            row = [it.get(m[0]) for m in measures]
            if all(v is None for v in row):
                continue           # nothing measured: cannot inform this rule
            keep.append([np.nan if v is None else float(v) for v in row])
            pos_l.append(bool(want & set(lv.get("truth") or [])))
        vals = np.asarray(keep, dtype=float) if keep else np.zeros((0, len(measures)))
        pos = np.asarray(pos_l, dtype=bool)
        directions = [m[1] for m in measures]
        flags = [m[2] for m in measures]
        n_pos = int(pos.sum())
        head = f"{rule}  ->  label {label_spec!r}"
        print(head)
        print("-" * len(head))
        if n_pos < a.min_positives or (len(pos) - n_pos) < a.min_positives:
            print(f"   NOT FITTED: {n_pos} positive / {len(pos) - n_pos} negative "
                  f"labelled item(s), under --min_positives {a.min_positives}.")
            print(f"   Keeping the current default(s): "
                  f"{', '.join(f'{f}={DEFAULTS[f]}' for f in flags)}")
            print(f"   Label more items where this rule is undecided "
                  f"(label_review --order boundary).\n")
            report.append((rule, None, None, None, n_pos, len(pos) - n_pos))
            continue

        cuts, s_in = best_threshold(vals, pos, directions, a.objective)
        # cross-validated: fit on k-1 folds, score on the held-out one
        cv = []
        idx = rng.permutation(len(pos))
        folds = max(2, min(a.folds, n_pos, len(pos) - n_pos))
        for f in range(folds):
            te = idx[f::folds]
            tr = np.setdiff1d(idx, te)
            if not len(tr) or not len(te) or pos[tr].sum() == 0:
                continue
            c, _ = best_threshold(vals[tr], pos[tr], directions, a.objective)
            cv.append(score(*confusion(vals[te], pos[te], c, directions), a.objective))
        tp, fp, fn, tn = confusion(vals, pos, cuts, directions)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        # bootstrap the cutoff itself
        boots = []
        for _ in range(a.bootstrap):
            b = rng.integers(0, len(pos), len(pos))
            if pos[b].sum() == 0 or (~pos[b]).sum() == 0:
                continue
            c, _ = best_threshold(vals[b], pos[b], directions, a.objective,
                                  grid_max=25)
            boots.append(c)

        for j, flag in enumerate(flags):
            lo = hi = None
            if boots:
                col = [b[j] for b in boots]
                lo, hi = (float(np.percentile(col, 5)), float(np.percentile(col, 95)))
            was = DEFAULTS[flag]
            print(f"   {flag:26s} {was:>8.3g}  ->  {cuts[j]:>8.3g}"
                  + (f"   [90% CI {lo:.3g} .. {hi:.3g}]" if lo is not None else ""))
            fitted[flag] = round(float(cuts[j]), 4)
        print(f"   in-sample {a.objective}={s_in:.3f}   "
              f"cross-validated={np.mean(cv):.3f} (±{np.std(cv):.3f}, {len(cv)} folds)"
              if cv else f"   in-sample {a.objective}={s_in:.3f}   CV unavailable")
        print(f"   on the labelled set: precision {prec:.2f} recall {rec:.2f} "
              f"(tp {tp}, fp {fp}, fn {fn}, tn {tn})")
        # prevalence from the FULL report, never from the labelled subset
        allv = np.asarray([[it.get(m[0]) if it.get(m[0]) is not None else np.nan
                            for m in measures] for it in items], dtype=float)
        if len(allv):
            f_all, _, _, _ = confusion(allv, np.zeros(len(allv), dtype=bool), cuts,
                                       directions)
            fire = f_all + _
            print(f"   would flag {fire} of {len(items)} deliverables "
                  f"({100 * fire / len(items):.1f}% of the dataset)")
        if cv and s_in - float(np.mean(cv)) > 0.15:
            print(f"   WARNING: in-sample beats CV by "
                  f"{s_in - float(np.mean(cv)):.2f} — the cutoff is fitted to these "
                  f"labels more than to the problem. Label more.")
        print()
        report.append((rule, cuts, s_in, float(np.mean(cv)) if cv else None,
                       n_pos, len(pos) - n_pos))

    if fitted:
        print("=" * 78)
        print("RUN THE FILTER WITH THE FITTED THRESHOLDS")
        print("=" * 78)
        print("python scripts/filter_final_data.py \\\n    "
              + " \\\n    ".join(f"{k} {v}" for k, v in fitted.items()))
        kept = [r[0] for r in report if r[1] is None]
        if kept:
            print(f"\nUnfitted, still on defaults: {', '.join(kept)}")
        if a.write_config:
            out = Path(a.write_config)
            body = ["# fitted by scripts/fit_filter_thresholds.py from "
                    f"{len(lab_items)} reviewed label(s)",
                    f"# objective={a.objective}", "filter_final_data:"]
            body += [f"  {k.lstrip('-')}: {v}" for k, v in fitted.items()]
            out.write_text("\n".join(body) + "\n")
            print(f"\nwrote {out}")
    else:
        print("Nothing could be fitted. Label more items, prioritising the ones "
              "label_review shows first in 'boundary' order.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
