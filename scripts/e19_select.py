#!/usr/bin/env python3
"""e19_select.py — apply E19's pre-registered pick rules to scored dev manifests.

grid:  the 3 epoch cells of the seed-42 run (e19-a-g1-s42-ep1/2/3). Default ep3. ep1 or ep2 replaces it only if its
       PAIRED TEMPLATE t-INTERVAL (7 dev templates, df 6, t = 2.447) for dev f1_fatura_v1 minus ep3's has
       a lower bound > 0; if both do, the higher point estimate; exact tie -> fewer epochs. The paired document
       bootstrap (10,000, rng 0) is reported beside it, labelled as ignoring template correlation; it never decides.
seeds: 5 seed manifests of the chosen cell. A-v1-f = the highest dev f1_fatura_v1; exact tie -> lower seed. Reports each
       seed's F1 with its template and doc CIs (from the manifests), the per-template table, the 5-seed mean and SD.
Why from manifests: per-doc tp/fp/fn and templates are stored in every E19 manifest, so these rules re-run from git.
Usage: python scripts/e19_select.py grid  <manifest> x3  --out <json>
       python scripts/e19_select.py seeds <manifest> x5  --out <json>
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import numpy as np

from oi.eval.bootstrap import paired_bootstrap_f1
from oi.train.score_fatura import paired_template_t

CELL_RE = re.compile(r"e19-a-g1-s42-ep([123])-dev")
SEED_RE = re.compile(r"-s(4[2-6])(?:-ep[123])?-dev")


def load(path: str) -> dict:
    m = json.loads(Path(path).read_text())
    docs = m["per_doc"]
    return {
        "run_id": m["run_id"],
        "f1": m["metrics"]["official"]["f1"],
        "ids": [d["doc_id"] for d in docs],
        "templates": [d["layout"] for d in docs],
        "counts": np.array([[d["tp"], d["fp"], d["fn"]] for d in docs], dtype=float),
    }


def pick_cell(rows: dict[str, dict]) -> tuple[str, list[str]]:
    """The rule on precomputed rows {cell: {"f1": float, "vs_ep3_template_t": {...}}}; returns (chosen, winners)."""
    winners = [k for k in ("ep1", "ep2") if rows[k]["vs_ep3_template_t"]["ci95"][0] > 0]
    if not winners:
        return "ep3", winners
    best = max(rows[k]["f1"] for k in winners)
    return sorted(k for k in winners if rows[k]["f1"] == best)[0], winners  # tie -> fewer epochs (ep1 < ep2)


def grid(paths: list[str]) -> dict:
    cells = {}
    for p in paths:
        m = load(p)
        g = CELL_RE.search(m["run_id"])
        if not g:
            raise SystemExit(f"{m['run_id']}: not an E19 grid cell")
        cells[f"ep{g.group(1)}"] = m
    if sorted(cells) != ["ep1", "ep2", "ep3"]:
        raise SystemExit(f"need exactly ep1, ep2, ep3, got {sorted(cells)}")
    ref = cells["ep3"]
    rows = {}
    for k, m in sorted(cells.items()):
        if m["ids"] != ref["ids"]:
            raise SystemExit(f"{k}: doc order differs from ep3")
        row: dict = {"run_id": m["run_id"], "f1": m["f1"]["value"]}
        if k != "ep3":
            row["vs_ep3_template_t"] = paired_template_t(m["counts"], ref["counts"], ref["templates"])
            row["vs_ep3_doc_bootstrap"] = {
                **paired_bootstrap_f1(m["counts"], ref["counts"]),
                "note": "never decides",
            }
        rows[k] = row
    chosen, winners = pick_cell(rows)
    return {
        "rule": "prereg/E19-fatura2-g1.yaml grid.selection_rule (paired template t-interval vs ep3, lower bound > 0; ADR-040)",
        "cells": rows,
        "beat_default": winners,
        "chosen": chosen,
    }


def seeds(paths: list[str]) -> dict:
    ms = [load(p) for p in paths]
    seed_of = {}
    for m in ms:
        g = SEED_RE.search(m["run_id"])
        if not g:
            raise SystemExit(f"{m['run_id']}: no seed in run id")
        seed_of[m["run_id"]] = int(g.group(1))
    if sorted(seed_of.values()) != [42, 43, 44, 45, 46]:
        raise SystemExit(f"need seeds 42-46, got {sorted(seed_of.values())}")
    if any(m["ids"] != ms[0]["ids"] for m in ms):
        raise SystemExit("doc order differs between seeds")
    ms.sort(key=lambda m: seed_of[m["run_id"]])
    f1s = [m["f1"]["value"] for m in ms]
    best = max(ms, key=lambda m: (m["f1"]["value"], -seed_of[m["run_id"]]))
    return {
        "rule": "prereg/E19-fatura2-g1.yaml gates E19-a-v1-f (dev-best seed, tie -> lower seed)",
        "seeds": {seed_of[m["run_id"]]: {"run_id": m["run_id"], "f1": m["f1"]} for m in ms},
        "mean_of_seed_f1": statistics.mean(f1s),
        "sd_of_seed_f1": statistics.stdev(f1s),
        "a_v1_f": {"seed": seed_of[best["run_id"]], "run_id": best["run_id"], "f1": best["f1"]},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["grid", "seeds"])
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = grid(a.manifests) if a.mode == "grid" else seeds(a.manifests)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("cells", "seeds")}, indent=1))


if __name__ == "__main__":
    main()
