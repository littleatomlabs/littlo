"""slice_guard.py — E21's seed-aware slice guard (S4) on FATURA2, and its A-vs-A calibration.

Why: E16's v2 guard (oi.e16.
slice_guard) adapted to FATURA2's template-level uncertainty:
  slices  = field types + the two field groups with >= 20 dev gold fields AND >= 2 dev templates (the size rule);
            layouts are one template each, so they never block.
  diff    = F1_s(X, seed-averaged per-doc counts) - F1_s(A, seed-averaged per-doc counts)    (E19's multi-seed rule)
  se^2    = tvar + s2_A * (1/k_X + 1/k_A)
            tvar = leave-one-TEMPLATE-out jackknife variance of the paired diff over the 7 dev templates. Why a
                   jackknife and not E19's template bootstrap: slices with 2-3 gold templates give a
                   bootstrap only a few distinct resamples and shrink its variance by (n-1)/n; the jackknife is
                   deterministic and has no such shrinkage. The template bootstrap (2,000 resamples, rng 0) is
                   reported beside it in the calibration file, never used to decide.
                   All 7 templates are the clusters (not only the slice's gold templates), so false positives a model
                   writes on templates without that field stay in the statistic.
            s2_A = the slice's sample variance (ddof 1) of per-seed F1 over A's five E19 dev seeds: fixed before any
                   E21 result; the calibration below uses the same data (in-sample, disclosed as E16 did).
  BLOCK if diff + z(1 - alpha/2) * se < -0.02 (a demonstrated drop of more than 2 points), alpha 0.02 -> z 2.326.
Calibration: the 10 splits of A's five seeds into 3 vs 2. Each split is checked in BOTH directions
(the 3-seed group as "X" against the 2-seed group as "A", and the reverse), with the formula exactly as applied, except
k_X/k_A = the split's 3 and 2 (factor 1/3 + 1/2) and tvar from that split's own paired diff. Reported: per-slice block
counts, the any-slice A-vs-A block rate over the 10 splits (15 slices at alpha 0.02 is not a 2% family-wise rate), and
each slice's MDD in the gate's 3-vs-5 configuration = 0.02 + z * sqrt(median calibration tvar + s2_A * (1/3 + 1/5)).
The pinned A files (sha256) and the M3 re-score check (official F1 and per_doc equal to each manifest) run first; the
guard refuses any A file whose hash differs.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

THRESHOLD = 0.02  # "no slice drops > 2 points", unchanged since E16
MIN_GOLD = 20  # size rule
MIN_TEMPLATES = 2  # size rule: >= 2 templates
ALPHA = 0.02  # proposed; calibration ladder below
ALPHA_LADDER = (0.02, 0.01, 0.005)
N_BOOT = 2000

# A's five E19 dev passes (2026-12-12; read-only). s42 = the ep3 pass (the kept cell).
A_ROOT = "worktrees/code-train-e19/runs/aws/oi-train"
A_SEEDS: dict[str, dict[str, str]] = {
    "s42": {
        "dir": "<instance-id>/e19-a-g1-s42-ep3-dev",
        "sha256": "485fbceec4bbbe3f4ae030579b54909ba0dbf65f4e7cd40514fb5e54fd982879",
        "manifest": "runs/manifests/E19-train-e19-a-g1-s42-ep3-dev-20261211-1148.json",
    },
    "s43": {
        "dir": "<instance-id>/e19-a-g1-s43-dev",
        "sha256": "493c9c5c6875572bca78552006ed6013709f4517a48c5cf42c08a2e971bbd2ae",
        "manifest": "runs/manifests/E19-train-e19-a-g1-s43-dev-20261211-1457.json",
    },
    "s44": {
        "dir": "<instance-id>/e19-a-g1-s44-dev",
        "sha256": "267fbffe94a7ea25510b24aa036e131b73e25bc75d5b0042237990adb74d2bd9",
        "manifest": "runs/manifests/E19-train-e19-a-g1-s44-dev-20261211-1801.json",
    },
    "s45": {
        "dir": "<instance-id>/e19-a-g1-s45-dev",
        "sha256": "4ed0e3caa02431133398c2e7c7a5e10d0351a965b0c15f91be26bf38e5b53274",
        "manifest": "runs/manifests/E19-train-e19-a-g1-s45-dev-20261211-1520.json",
    },
    "s46": {
        "dir": "<instance-id>/e19-a-g1-s46-dev",
        "sha256": "fbf4967f55bd2d04c75e640b6730580d7b8a97283bea2a24ce1baaddd5f6c8e7",
        "manifest": "runs/manifests/E19-train-e19-a-g1-s46-dev-20261211-1516.json",
    },
}


def f1(c: np.ndarray) -> np.ndarray:
    """F1 over the last axis (tp, fp, fn); 1.0 where there is nothing to score (as f1_fatura_v1)."""
    d = 2 * c[..., 0] + c[..., 1] + c[..., 2]
    return np.where(d == 0, 1.0, 2 * c[..., 0] / np.where(d == 0, 1, d))


def slice_keys(gold_rows: list[dict], constant_fields: frozenset[str]) -> tuple[list[str], dict[str, dict]]:
    """Every field type with gold in dev, plus the two groups; and each one's n_gold, n_templates, eligibility."""
    gold_n: dict[str, int] = {}
    tmpl: dict[str, set[str]] = {}
    for g in gold_rows:
        for f, vals in g["target"].get("fields", {}).items():
            if vals:
                gold_n[f] = gold_n.get(f, 0) + len(vals)
                tmpl.setdefault(f, set()).add(g["layout"])
    info: dict[str, dict] = {}
    for f in sorted(gold_n):
        info[f"field_type:{f}"] = {"n_gold": gold_n[f], "n_templates": len(tmpl[f])}
    for grp, member in (("group:per_document", False), ("group:template_constant", True)):
        fs = [f for f in gold_n if (f in constant_fields) == member]
        info[grp] = {
            "n_gold": sum(gold_n[f] for f in fs),
            "n_templates": len(set().union(*(tmpl[f] for f in fs))),
        }
    for v in info.values():
        v["eligible"] = v["n_gold"] >= MIN_GOLD and v["n_templates"] >= MIN_TEMPLATES
    return list(info), info


def doc_slice_counts(results: list[dict], keys: list[str], constant_fields: frozenset[str]) -> np.ndarray:
    """[docs, slices, 3] tp/fp/fn per doc and slice, from oi.train.score_fatura.doc_results' per-field counts."""
    idx = {k: i for i, k in enumerate(keys)}
    out = np.zeros((len(results), len(keys), 3))
    for d, r in enumerate(results):
        for f, c in r["fields"].items():
            grp = "group:template_constant" if f in constant_fields else "group:per_document"
            for k in (f"field_type:{f}", grp):
                if k in idx:
                    out[d, idx[k]] += c
    return out


def template_sums(t: np.ndarray, templates: list[str]) -> tuple[list[str], np.ndarray]:
    """[docs, slices, 3] -> (template names, [templates, slices, 3]) summed per template."""
    names = sorted(set(templates))
    lab = np.array(templates)
    return names, np.stack([t[lab == n].sum(axis=0) for n in names])


def jackknife_var(tx: np.ndarray, ta: np.ndarray) -> np.ndarray:
    """Leave-one-template-out jackknife variance of F1(X) - F1(A) per slice; inputs [templates, slices, 3]."""
    n = tx.shape[0]
    sx, sa = tx.sum(axis=0), ta.sum(axis=0)
    th = np.stack([f1(sx - tx[i]) - f1(sa - ta[i]) for i in range(n)])  # [n, slices]
    return (n - 1) / n * ((th - th.mean(axis=0)) ** 2).sum(axis=0)


def bootstrap_var(tx: np.ndarray, ta: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """Paired template-bootstrap variance of F1(X) - F1(A) per slice (reported beside; never decides)."""
    rng = np.random.default_rng(seed)
    n = tx.shape[0]
    pick = rng.integers(0, n, size=(n_boot, n))
    d = f1(tx[pick].sum(axis=1)) - f1(ta[pick].sum(axis=1))  # [n_boot, slices]
    return d.var(axis=0, ddof=1)


def guard(
    x: np.ndarray, a: np.ndarray, templates: list[str], s2: np.ndarray, kx: int, ka: int, alpha: float = ALPHA
) -> dict[str, np.ndarray]:
    """S4 for every slice. x: [kx, docs, slices, 3], a: [ka, docs, slices, 3]; s2: A's per-slice seed variance."""
    z = NormalDist().inv_cdf(1 - alpha / 2)
    _, tx = template_sums(x.mean(axis=0), templates)
    _, ta = template_sums(a.mean(axis=0), templates)
    diff = f1(tx.sum(axis=0)) - f1(ta.sum(axis=0))
    tvar = jackknife_var(tx, ta)
    se = np.sqrt(tvar + s2 * (1 / kx + 1 / ka))
    upper = diff + z * se
    return {
        "diff": diff,
        "tvar": tvar,
        "bvar": bootstrap_var(tx, ta),
        "se": se,
        "upper": upper,
        "block": upper < -THRESHOLD,
    }


def seed_var(a: np.ndarray) -> np.ndarray:
    """Per-slice sample variance (ddof 1) of per-seed slice F1; a: [seeds, docs, slices, 3]."""
    return f1(a.sum(axis=1)).var(axis=0, ddof=1)


def calibrate(a: np.ndarray, templates: list[str], eligible: np.ndarray, alpha: float) -> dict[str, Any]:
    """The 10 3-vs-2 splits of A's 5 seeds, both directions, eligible slices only."""
    s2 = seed_var(a)
    n = a.shape[0]
    per_slice = np.zeros(a.shape[2], dtype=int)
    tvars, bvars, splits = [], [], []
    margin = np.full(a.shape[2], np.inf)  # closest approach: min over checks of upper - (-THRESHOLD)
    for g3 in itertools.combinations(range(n), 3):
        g2 = tuple(i for i in range(n) if i not in g3)
        hit = []
        for xs, as_ in ((g3, g2), (g2, g3)):
            r = guard(a[list(xs)], a[list(as_)], templates, s2, len(xs), len(as_), alpha)
            b = r["block"] & eligible
            per_slice += b
            tvars.append(r["tvar"])
            bvars.append(r["bvar"])
            margin = np.minimum(margin, r["upper"] + THRESHOLD)
            hit.append(int(b.sum()))
        splits.append({"x3": list(g3), "x2": list(g2), "blocks_3_as_X": hit[0], "blocks_2_as_X": hit[1]})
    any_block = sum(1 for s in splits if s["blocks_3_as_X"] or s["blocks_2_as_X"])
    return {
        "alpha": alpha,
        "splits": splits,
        "per_slice_blocks": per_slice,
        "tvar_median": np.median(tvars, axis=0),
        "bvar_median": np.median(bvars, axis=0),
        "min_margin": margin,
        "splits_with_any_block": any_block,
        "s2": s2,
    }


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_a(project: Path, gold_rows: list[dict]) -> tuple[list[list[dict]], list[dict]]:
    """A's five dev passes: hash check, then the M3 re-score check (official F1 and per_doc equal to the manifest)."""
    from oi.train.score_fatura import counts, doc_results, summary

    results, checks = [], []
    for seed, v in A_SEEDS.items():
        pred = project / A_ROOT / v["dir"] / "predictions.jsonl"
        got = sha256(pred)
        if got != v["sha256"]:
            raise SystemExit(f"refusing: {pred} sha256 {got} != pinned {v['sha256']}")
        raw = {
            json.loads(line)["doc_id"]: json.loads(line)["raw"]
            for line in pred.read_text().splitlines()
            if line
        }
        res = doc_results(raw, gold_rows)
        man = json.loads((project / "code" / v["manifest"]).read_text())
        f = summary(res, [g["layout"] for g in gold_rows], n_boot=10)["f1"]["value"]
        per_doc = [
            {"doc_id": g["doc_id"], "layout": g["layout"], "tp": r["tp"], "fp": r["fp"], "fn": r["fn"]}
            for g, r in zip(gold_rows, res, strict=True)
        ]
        ok_f1, ok_doc = f == man["metrics"]["official"]["f1"]["value"], per_doc == man["per_doc"]
        if not (ok_f1 and ok_doc):
            raise SystemExit(
                f"refusing: {seed} re-score differs from its manifest (f1 {ok_f1}, per_doc {ok_doc})"
            )
        checks.append(
            {
                "seed": seed,
                "lines": len(raw),
                "sha256": got,
                "f1": f,
                "f1_equals_manifest": ok_f1,
                "per_doc_equals_manifest": ok_doc,
                "tp_fp_fn": counts(res).sum(axis=0).tolist(),
            }
        )
        results.append(res)
    return results, checks


def main(
    argv: list[str] | None = None,
) -> None:  # pragma: no cover - needs the FATURA2 dev export + A's files
    import argparse

    from oi.data.fatura import TEMPLATE_CONSTANT_FIELDS
    from oi.eval.manifest import git_sha
    from oi.train.fatura_io import export_dir, read_export

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project", type=Path, required=True, help="project root (holds worktrees/, data/, code/)"
    )
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    gold, info = read_export(export_dir(), "dev")
    templates = [g["layout"] for g in gold]
    keys, sinfo = slice_keys(gold, TEMPLATE_CONSTANT_FIELDS)
    results, checks = load_a(a.project, gold)
    arr = np.stack([doc_slice_counts(r, keys, TEMPLATE_CONSTANT_FIELDS) for r in results])
    elig = np.array([sinfo[k]["eligible"] for k in keys])
    runs = [calibrate(arr, templates, elig, al) for al in ALPHA_LADDER]
    z0 = NormalDist().inv_cdf(1 - ALPHA / 2)
    base = runs[0]
    rows = {}
    for i, k in enumerate(keys):
        rows[k] = {
            **sinfo[k],
            "a_seed_f1": f1(arr[:, :, i].sum(axis=1)).round(6).tolist(),
            "s2_A": float(base["s2"][i]),
            "tvar_median_jackknife": float(base["tvar_median"][i]),
            "tvar_median_bootstrap_beside": float(base["bvar_median"][i]),
            "mdd_3v5": float(
                THRESHOLD + z0 * np.sqrt(base["tvar_median"][i] + base["s2"][i] * (1 / 3 + 1 / 5))
            ),
            "mdd_3v5_seed_term_only": float(THRESHOLD + z0 * np.sqrt(base["s2"][i] * (1 / 3 + 1 / 5))),
            "closest_margin_alpha_0.02": float(base["min_margin"][i]),
            "blocks_per_alpha": {str(r["alpha"]): int(r["per_slice_blocks"][i]) for r in runs},
        }
    out = {
        "schema": "e21_guard_calibration_v1",
        "rule": "experiments/E21-fatura2-base-swap/PLAN.md §6 S4; oi/e21/slice_guard.py header",
        "code_git_sha": git_sha(),
        "dev_export_sha256": info["files"]["dev"],
        "a_inputs": checks,
        "n_eligible": int(elig.sum()),
        "eligible": [k for k in keys if sinfo[k]["eligible"]],
        "calibration": [
            {
                "alpha": r["alpha"],
                "splits_with_any_block": r["splits_with_any_block"],
                "n_splits": 10,
                "splits": r["splits"],
            }
            for r in runs
        ],
        "slices": rows,
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_eligible", "eligible")}, indent=1))
    for r in runs:
        print(f"alpha {r['alpha']}: splits with any block {r['splits_with_any_block']}/10")


if __name__ == "__main__":  # pragma: no cover
    main()
