"""score.py — raw model outputs -> the E11 metric block on DocILE (shared by the API and local runners).

Uses ONLY merged, confirmed shared code: f1_docile_v1 (oi.eval.docile_metrics), the document bootstrap and the
layout bootstrap (oi.eval.bootstrap, the second CI column), the de-dup set (oi.data.docile.dedup_ids). No metric
behaviour is defined here; this file only parses outputs and pools counts.

Parsing (`parse_e11_v1`, pre-registered in prereg/E11-*.yaml): strip one leading <think>…</think> block (a model that
thinks despite thinking=off), then the Phase 1 rule (oi.eval.metrics.parse_output: optional ```json fence, must be a JSON
object); if that fails, the substring from the first "{" to the last "}" is tried. Why the fallback: a model that adds a
sentence before the JSON still hands a downstream system usable JSON, and the same rule applies to every arm. Anything
still unparseable is an empty prediction (all gold fields false negatives), as the metric says. `json_valid` (strict,
Phase 1 json_valid_v1 on the think-stripped text) and `json_parsed` (after the fallback) are both reported.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np

from oi.eval.bootstrap import bootstrap_mean, bootstrap_micro_f1, bootstrap_micro_f1_layout
from oi.eval.docile_metrics import METRIC_STATUS, METRIC_VERSIONS, f1_docile_v1
from oi.eval.metrics import json_valid_v1, parse_output

PARSE_VERSION = "parse_e11_v1"
SLICES_VERSION = "docile_slices_v1"  # E10 bins
LI_BINS = ((0, 0, "0"), (1, 2, "1-2"), (3, 5, "3-5"), (6, 15, "6-15"), (16, 10**9, "16+"))
SHOT_BINS = ((0, 0, "0"), (1, 3, "1-3"), (4, 10**9, "4+"))
SIZE_RULE_MIN = 20  # size rule: a slice blocks a gate only with >= 20 gold fields / >= 20 docs
_THINK = re.compile(r"^\s*<think>.*?</think>\s*", flags=re.S)


def strip_think(t: str) -> str:
    return _THINK.sub("", t or "")


def parse_e11(raw: str) -> dict | None:
    s = strip_think(raw)
    v = parse_output(s)
    if v is not None:
        return v
    i, j = s.find("{"), s.rfind("}")
    if 0 <= i < j:
        try:
            v = json.loads(s[i : j + 1])
        except (json.JSONDecodeError, ValueError):
            return None
        return v if isinstance(v, dict) else None
    return None


def binname(n: int, bins) -> str:
    return next(name for lo, hi, name in bins if lo <= n <= hi)


def doc_labels(ex, vendor_shots: dict[str, int] | None = None) -> dict[str, str]:
    """Doc-slice labels of one Example (E10): line items, pages, source, document type, vendor shots (proxy)."""
    lab = {
        "line_items": binname(len(ex.target["line_items"]), LI_BINS),
        "pages": str(ex.meta.get("page_count")),
        "source": str(ex.meta.get("source")),
        "document_type": str(ex.meta.get("document_type")),
    }
    if vendor_shots is not None:
        lab["vendor_shots_in_train"] = binname(vendor_shots.get(ex.doc_id, 0), SHOT_BINS)
    return lab


def _f1(c) -> float:
    d = 2 * c[0] + c[1] + c[2]
    return 1.0 if d == 0 else float(2 * c[0] / d)


def score(
    raws: list[str], exs: list, vendor_shots: dict[str, int] | None = None, dedup: set[str] | None = None
):
    """Returns (metrics, per_doc). per_doc rows carry tp/fp/fn + parts + layout so paired comparisons (input-order
    test, gates) can be recomputed from preds.jsonl alone."""
    preds = [parse_e11(r) for r in raws]
    per = [f1_docile_v1(p, e.target) for p, e in zip(preds, exs, strict=True)]
    counts = np.array([[r["tp"], r["fp"], r["fn"]] for r in per])
    layouts = [e.layout for e in exs]
    f1, lo, hi = bootstrap_micro_f1(counts)
    _, llo, lhi = bootstrap_micro_f1_layout(counts, layouts)
    tot: Counter = Counter()
    for r in per:
        tot.update({k: v for k, v in r.items() if isinstance(v, int)})
    valid = np.array([float(json_valid_v1(strip_think(r))) for r in raws])
    parsed = np.array([float(p is not None) for p in preds])
    v, pz = bootstrap_mean(valid), bootstrap_mean(parsed)
    out = {
        "n_docs": len(exs),
        "f1": {"value": f1, "ci95_doc": [lo, hi], "ci95_layout": [llo, lhi], "n_layouts": len(set(layouts))},
        "kile_f1": _f1((tot["kile_tp"], tot["kile_fp"], tot["kile_fn"])),
        "li_f1": _f1((tot["li_tp"], tot["li_fp"], tot["li_fn"])),
        "li_flat_f1": _f1((tot["li_flat_tp"], tot["li_flat_fp"], tot["li_flat_fn"])),
        "counts": {"tp": tot["tp"], "fp": tot["fp"], "fn": tot["fn"]},
        "json_valid": {"value": v[0], "ci95": [v[1], v[2]], "rule": "json_valid_v1 on think-stripped text"},
        "json_parsed": {"value": pz[0], "ci95": [pz[1], pz[2]], "rule": PARSE_VERSION},
        "metric_versions": {**METRIC_VERSIONS, "parse": PARSE_VERSION, "slices": SLICES_VERSION},
        "metric_status": METRIC_STATUS,
    }
    if dedup:
        keep = [i for i, e in enumerate(exs) if e.doc_id not in dedup]
        dc = counts[keep]
        d1, dlo, dhi = bootstrap_micro_f1(dc)
        _, dllo, dlhi = bootstrap_micro_f1_layout(dc, [layouts[i] for i in keep])
        out["f1_dedup"] = {
            "value": d1,
            "ci95_doc": [dlo, dhi],
            "ci95_layout": [dllo, dlhi],
            "n_docs": len(keep),
            "removed": len(exs) - len(keep),
        }
    # field-type slices: n = gold fields of that type (tp + fn)
    ft: dict[str, list[int]] = {}
    for r in per:
        for k, c in r["fields"].items():
            acc = ft.setdefault(k, [0, 0, 0])
            for i in range(3):
                acc[i] += c[i]
    out["slices_field_type"] = {
        k: {
            "n_gold": c[0] + c[2],
            "f1": _f1(c),
            "tp": c[0],
            "fp": c[1],
            "fn": c[2],
            "blocking": c[0] + c[2] >= 20,
        }
        for k, c in sorted(ft.items(), key=lambda kv: -(kv[1][0] + kv[1][2]))
    }
    labels = [doc_labels(e, vendor_shots) for e in exs]
    sl: dict[str, dict] = {}
    for dim in labels[0] if labels else []:
        for val in sorted({lab[dim] for lab in labels}):
            idx = [i for i, lab in enumerate(labels) if lab[dim] == val]
            c = counts[idx].sum(axis=0)
            sl[f"{dim}={val}"] = {"n_docs": len(idx), "f1": _f1(c), "blocking": len(idx) >= SIZE_RULE_MIN}
    out["slices_doc"] = sl
    per_doc = [
        {
            "layout": e.layout,
            "parsed": p is not None,
            **{
                k: r[k]
                for k in ("tp", "fp", "fn", "kile_tp", "kile_fp", "kile_fn", "li_tp", "li_fp", "li_fn")
            },
        }
        for p, r, e in zip(preds, per, exs, strict=True)
    ]
    return out, per_doc


def latency_stats(lats: list[float]) -> dict:
    a = np.array(lats)
    return {"p50_s": float(np.percentile(a, 50)), "p95_s": float(np.percentile(a, 95)), "n": len(a)}
