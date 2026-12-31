"""score.py — raw frontier outputs -> the E19 metric block on FATURA2.

Uses only shared, confirmed code: f1_fatura_v1 (oi.eval.fatura_metrics; confirmed by the lead), the
document and layout (template) bootstraps (oi.eval.bootstrap), and the E11 parser rule (oi.e11.score.parse_e11 =
parse_e11_v1: think-strip, fence, first "{" to last "}", else empty), the same for the fine-tuned arms, so both parse alike.
Uncertainty (the lead's decision): docs inside a template share layout, seller and labels, so the template is the unit.
Reported for every arm: per-template F1 (7 dev or test templates), the TEMPLATE t-INTERVAL of the mean per-template F1
(oi.eval.fatura_stats.template_t), plus the template and document bootstraps. Comparisons use
oi.eval.fatura_stats.paired_template_t (re-exported here). Point estimates decide arm selection.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from oi.e11.score import parse_e11, strip_think
from oi.eval.bootstrap import bootstrap_mean, bootstrap_micro_f1
from oi.eval.fatura_metrics import METRIC_STATUS, METRIC_VERSIONS, f1_fatura_v1
from oi.eval.fatura_stats import (  # noqa: F401  (paired_template_t re-exported)
    STATS_VERSION,
    paired_template_t,
    per_template_f1,
    template_bootstrap,
    template_t,
)
from oi.eval.metrics import json_valid_v1

PARSE_VERSION = "parse_e11_v1"
# Template statistics come from the ONE shared implementation, oi.eval.fatura_stats:
# per_template_f1, template_t (df 1..120, else ValueError; score()
# below still calls it only for 2..11 templates, df 1..10, so E19's behaviour is unchanged), paired_template_t.
# Re-exported here so callers of oi.e19.score keep working; this module adds no statistics of its own.


def _f1(c) -> float:
    d = 2 * c[0] + c[1] + c[2]
    return 1.0 if d == 0 else float(2 * c[0] / d)


def score(raws: list[str], exs: list):
    """Returns (metrics, per_doc). per_doc carries tp/fp/fn + template so any comparison can be recomputed."""
    preds = [parse_e11(r) for r in raws]
    per = [f1_fatura_v1(p, e.target) for p, e in zip(preds, exs, strict=True)]
    counts = np.array([[r["tp"], r["fp"], r["fn"]] for r in per])
    templates = [e.layout for e in exs]
    f1, lo, hi = bootstrap_micro_f1(counts)
    llo, lhi = template_bootstrap(
        counts, templates
    )  # shared; = bootstrap_micro_f1_layout, n_boot 10000, seed 0
    pt = per_template_f1(counts, templates)
    valid = np.array([float(json_valid_v1(strip_think(r))) for r in raws])
    parsed = np.array([float(p is not None) for p in preds])
    v, pz = bootstrap_mean(valid), bootstrap_mean(parsed)
    ft: dict[str, list[int]] = {}
    ft_templates: dict[str, set] = {}
    for r, t, e in zip(per, templates, exs, strict=True):
        for k, c in r["fields"].items():
            acc = ft.setdefault(k, [0, 0, 0])
            for i in range(3):
                acc[i] += c[i]
        for k, vals in (e.target.get("fields") or {}).items():
            if vals:
                ft_templates.setdefault(k, set()).add(t)
    out = {
        "n_docs": len(exs),
        "f1": {
            "value": f1,
            "ci95_doc": [lo, hi],
            "ci95_template_bootstrap": [llo, lhi],
            # needs >= 2 templates (df >= 1); a smoke on a few docs of one template reports None, never a guess
            "template_t": template_t(list(pt.values())) if 2 <= len(pt) <= 11 else None,
            "n_templates": len(pt),
        },
        "per_template_f1": pt,
        "counts": {k: int(x) for k, x in zip(("tp", "fp", "fn"), counts.sum(axis=0), strict=True)},
        "json_valid": {"value": v[0], "ci95": [v[1], v[2]], "rule": "json_valid_v1 on think-stripped text"},
        "json_parsed": {"value": pz[0], "ci95": [pz[1], pz[2]], "rule": PARSE_VERSION},
        "metric_versions": {**METRIC_VERSIONS, "parse": PARSE_VERSION, "template_stats": STATS_VERSION},
        "metric_status": METRIC_STATUS,
        "slices_field": {
            k: {
                "n_gold": c[0] + c[2],
                "n_templates": len(ft_templates.get(k, ())),
                "f1": _f1(c),
                "tp": c[0],
                "fp": c[1],
                "fn": c[2],
                "readable": c[0] + c[2] >= 20 and len(ft_templates.get(k, ())) >= 2,  # size rule
            }
            for k, c in sorted(ft.items(), key=lambda kv: -(kv[1][0] + kv[1][2]))
        },
    }
    per_doc = [
        {"template": e.layout, "parsed": p is not None, "tp": r["tp"], "fp": r["fp"], "fn": r["fn"]}
        for p, r, e in zip(preds, per, exs, strict=True)
    ]
    return out, per_doc


def latency_stats(lats: list[float]) -> dict:
    a = np.array(lats)
    return {"p50_s": float(np.percentile(a, 50)), "p95_s": float(np.percentile(a, 95)), "n": len(a)}


def tally(per_doc: list[dict]) -> Counter:
    c: Counter = Counter()
    for r in per_doc:
        c.update({k: r[k] for k in ("tp", "fp", "fn")})
    return c
