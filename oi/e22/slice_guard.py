"""slice_guard.py — E22's S4g slice guard: E21's S4 (R0) plus the whole-template paths P1 and P3x.

Why: E21's guard
R0 puts the leave-one-template-out jackknife variance in its se, so a loss concentrated on one or two templates widens its
own se and can never block (0/610 injected whole-template losses caught on A's seeds). S4g keeps R0 and adds:
  P1   the seed term alone, diff + z * sqrt(s2_A * (1/kx + 1/ka)) < -0.02, AND every X seed's slice F1 is below the lowest
       reference seed's slice F1 ("real on these dev templates, on every seed");
  P3x  for field_type slices except gst: a seed LOSES a (field x template) cell with >= 20 gold if its cell F1 < 0.90;
       BLOCK if on some cell every X seed loses it and no reference seed loses it, AND diff < -0.02. The diff clause is a
       policy choice (a block always means a slice drop above 2 points), not a calibration need.
gst is excluded from P3x because A loses every gst template on some seed: P3 on gst blocked A against itself in 2/10
splits. Every claim that uses S4g carries, verbatim, GST_LINE.
Calibration (on A's pinned dev passes, before any E22 run): 0/10 A-vs-A splits for R0 | P1 | P3x. Exact per-cell P3x false-block bound with a
shared iid seed loss probability p: max_p p^kx (1-p)^ka (3 vs 5: 0.0050; 5 vs 5: 0.0010; 3 vs 3: 0.0156).
P1 uses the reference's s2 for both arms, so X's own seed variance is ignored; the "every X seed" clauses partly cover it.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from oi.e21 import slice_guard as G

THRESHOLD = G.THRESHOLD  # 0.02
ALPHA = G.ALPHA  # 0.02
LOST = 0.90  # a seed loses a cell when its cell F1 is below this
CELL_MIN_GOLD = 20  # the size rule, applied per cell
P3X_EXCLUDED = frozenset({"field_type:gst"})
GST_LINE = "gst is not guarded against whole-template losses: A itself loses every gst template on some seed"


def p3x_bound(kx: int, ka: int) -> float:
    """max over p of p^kx (1-p)^ka: the per-cell P3x false-block probability when every seed loses with one p."""
    p = kx / (kx + ka)
    return float(p**kx * (1 - p) ** ka)


def per_seed_templates(x: np.ndarray, templates: list[str]) -> tuple[list[str], np.ndarray]:
    """[k, docs, slices, 3] -> (template names, [k, templates, slices, 3]) summed per template and seed."""
    names = sorted(set(templates))
    lab = np.array(templates)
    return names, np.stack([np.stack([s[lab == n].sum(axis=0) for n in names]) for s in x])


def guard(
    x: np.ndarray,
    a: np.ndarray,
    templates: list[str],
    keys: list[str],
    eligible: np.ndarray,
    s2: np.ndarray,
    alpha: float = ALPHA,
) -> dict[str, np.ndarray]:
    """S4g for every slice. x: [kx, docs, slices, 3]; a (reference): [ka, docs, slices, 3]; s2: reference seed variance.

    Returns R0 / P1 / P3x / block (all masked to eligible slices), diff, and the P3x cells [templates, slices].
    """
    kx, ka = x.shape[0], a.shape[0]
    z = NormalDist().inv_cdf(1 - alpha / 2)
    r0 = G.guard(x, a, templates, s2, kx, ka, alpha)
    diff = r0["diff"]
    xs, as_ = G.f1(x.sum(axis=1)), G.f1(a.sum(axis=1))  # [k, slices]
    p1 = (diff + z * np.sqrt(s2 * (1 / kx + 1 / ka)) < -THRESHOLD) & (xs < as_.min(axis=0)).all(axis=0)
    _, xt = per_seed_templates(x, templates)
    _, at = per_seed_templates(a, templates)
    gold = at[0, :, :, 0] + at[0, :, :, 2]  # tp + fn = gold per template and slice (equal for every seed)
    xc, ac = G.f1(xt), G.f1(at)  # [k, templates, slices]
    p3_ok = np.array([k.startswith("field_type:") and k not in P3X_EXCLUDED for k in keys])
    cells = (gold >= CELL_MIN_GOLD) & (xc < LOST).all(axis=0) & ~(ac < LOST).any(axis=0) & p3_ok
    p3x = cells.any(axis=0) & (diff < -THRESHOLD)
    out = {
        "diff": diff,
        "se_r0": r0["se"],
        "R0": r0["block"] & eligible,
        "P1": p1 & eligible,
        "P3x": p3x & eligible,
        "cells": cells & eligible,
    }
    out["block"] = out["R0"] | out["P1"] | out["P3x"]
    return out


def lost_reference_cells(
    a: np.ndarray, templates: list[str], keys: list[str], eligible: np.ndarray
) -> list[str]:
    """field x template cells (>= 20 gold) that some reference seed loses: P3x can never fire there (disclosed, D1)."""
    names, at = per_seed_templates(a, templates)
    gold = at[0, :, :, 0] + at[0, :, :, 2]
    lost = (G.f1(at) < LOST).any(axis=0) & (gold >= CELL_MIN_GOLD)
    return [
        f"{keys[s]}@{names[t]}"
        for t, s in zip(*np.nonzero(lost), strict=True)
        if eligible[s] and keys[s].startswith("field_type:")
    ]


def calibrate(a: np.ndarray, templates: list[str], keys: list[str], eligible: np.ndarray) -> dict:
    """A-vs-A: the 10 3-vs-2 splits of 5 reference seeds, both directions; s2 = all 5 seeds (in-sample, as E21)."""
    import itertools

    s2 = G.seed_var(a)
    n = a.shape[0]
    splits, per_slice = [], {}
    for g3 in itertools.combinations(range(n), 3):
        g2 = tuple(i for i in range(n) if i not in g3)
        hits = []
        for xs, rs in ((g3, g2), (g2, g3)):
            r = guard(a[list(xs)], a[list(rs)], templates, keys, eligible, s2)
            b = [keys[i] for i in np.flatnonzero(r["block"])]
            for k in b:
                per_slice[k] = per_slice.get(k, 0) + 1
            hits.append(b)
        splits.append({"x3": list(g3), "x2": list(g2), "blocks_3_as_X": hits[0], "blocks_2_as_X": hits[1]})
    return {
        "splits": splits,
        "splits_with_any_block": sum(1 for s in splits if s["blocks_3_as_X"] or s["blocks_2_as_X"]),
        "per_slice_blocks": per_slice,
        "lost_reference_cells": lost_reference_cells(a, templates, keys, eligible),
    }


def main(
    argv: list[str] | None = None,
) -> None:  # pragma: no cover - needs the FATURA2 dev export + A's files
    """Re-run the S4g A-vs-A calibration with this module's code (the evidence the prereg cites)."""
    import argparse
    import json
    from pathlib import Path

    from oi.data.fatura import TEMPLATE_CONSTANT_FIELDS
    from oi.eval.manifest import git_sha
    from oi.train.fatura_io import export_dir, read_export

    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    gold, info = read_export(export_dir(), "dev")
    templates = [g["layout"] for g in gold]
    keys, sinfo = G.slice_keys(gold, TEMPLATE_CONSTANT_FIELDS)
    eligible = np.array([sinfo[k]["eligible"] for k in keys])
    res, checks = G.load_a(args.project, gold)
    a = np.stack([G.doc_slice_counts(r, keys, TEMPLATE_CONSTANT_FIELDS) for r in res])
    out = {
        "schema": "e22_guard_calibration_v1",
        "rule": "oi/e22/slice_guard.py header (S4g = R0 | P1 | P3x)",
        "code_git_sha": git_sha(),
        "dev_export_sha256": info["files"]["dev"],
        "a_inputs": checks,
        "gst_line": GST_LINE,
        "p3x_bounds": {
            "3v5": p3x_bound(3, 5),
            "5v5": p3x_bound(5, 5),
            "3v3": p3x_bound(3, 3),
            "3v2": p3x_bound(3, 2),
        },
        **calibrate(a, templates, keys, eligible),
    }
    args.out.write_text(json.dumps(out, indent=1))
    print(
        json.dumps({k: out[k] for k in ("splits_with_any_block", "per_slice_blocks", "lost_reference_cells")})
    )


if __name__ == "__main__":  # pragma: no cover
    main()
