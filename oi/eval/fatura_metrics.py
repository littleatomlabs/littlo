"""fatura_metrics.py — the frozen grader for FATURA2 (E19): f1_fatura_v1.

STATUS: CONFIRMED by the lead (2026-12-11), as proposed in E19 at main
9a36956. The behaviour is frozen from here: any change is f1_fatura_v2 beside this one.

Definition: f1_docile_v1's KILE part, unchanged in shape, with these differences (and only these):
1. Normaliser norm_fatura_v1 instead of norm_docile_v1 (':' as space; FATURA amount fields; discount by absolute value).
2. Schema `{"fields": {field: [value, ...]}}` (the one E19 schema: the fine-tuned model's target = frontier output = this scorer,
   for the E19 frontier arms too). No line-item part: FATURA2 has no line-item labels. Other top-level keys are ignored; a
   prediction without a "fields" object scores as empty. (Changed from the first draft's DocILE-style
   {"kile", "line_items"} shape on 2026-12-11, before any confirmation or scoring.)
3. Fields: the 20 fields of oi.data.fatura.FIELDS. As in f1_docile_v1, any other predicted field name is a false
   positive, and a value repeated within a field counts once (set per document).
Unit = a (field, normalised value) pair; per document TP/FP/FN; corpus score = micro F1 pooled over documents; per-field
counts for field slices. Unparseable output (None) = empty prediction: every gold field is a false negative.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from oi.data.normalize_fatura import NORMALIZE_VERSION, norm_value

METRIC_VERSION = "f1_fatura_v1"
METRIC_STATUS = "confirmed (ADR-040)"
METRIC_VERSIONS = {"f1_fatura": METRIC_VERSION, "normalize": NORMALIZE_VERSION}


def _as_list(v: Any) -> list:
    if v is None:
        return []
    return list(v) if isinstance(v, list | tuple) else [v]


def field_pairs(doc: Any) -> set[tuple[str, str]]:
    """Set of (field, normalised value) pairs of a target/prediction's "fields" dict."""
    out: set[tuple[str, str]] = set()
    fields = doc.get("fields") if isinstance(doc, dict) else None
    if not isinstance(fields, dict):
        return out
    for f, vals in fields.items():
        for v in _as_list(vals):
            if isinstance(v, dict | list):
                continue
            n = norm_value(str(f), v)
            if n:
                out.add((str(f), n))
    return out


def _f1(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else 2 * tp / d


def f1_fatura_v1(pred: Any, gold: Any) -> dict[str, Any]:
    """Per-document counts: tp, fp, fn, f1 and `fields` {field: [tp, fp, fn]} for field slices."""
    pred = pred if isinstance(pred, dict) else {}
    p, g = field_pairs(pred), field_pairs(gold)
    fields: dict[str, list[int]] = {}
    for k, pairs in ((0, p & g), (1, p - g), (2, g - p)):
        for f, _ in pairs:
            fields.setdefault(f, [0, 0, 0])[k] += 1
    tp, fp, fn = len(p & g), len(p - g), len(g - p)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": _f1(tp, fp, fn),
        "fields": fields,
    }


def micro_f1_fatura_v1(preds: list[Any], golds: list[Any]) -> dict[str, float]:
    """Corpus micro F1 (`f1`) and `n_docs`."""
    tot: Counter = Counter()
    for pr, g in zip(preds, golds, strict=True):
        r = f1_fatura_v1(pr, g)
        tot.update({k: v for k, v in r.items() if k in ("tp", "fp", "fn")})
    return {
        "f1": _f1(tot["tp"], tot["fp"], tot["fn"]),
        "n_docs": len(golds),
    }
