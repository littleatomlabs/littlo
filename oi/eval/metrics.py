"""metrics.py — Phase 1 grader metrics for CORD receipt parsing. Versioned: see METRIC_VERSIONS.

Metrics are SACRED: never edit a *_v1 function's behaviour; add *_v2 beside it.

Design notes (the why):
* f1_v1 (primary): micro F1 over the multiset of (key-path-without-list-indices, normalised value) pairs.
  List indices are dropped so a correctly-parsed line item is not punished for a shifted position; grouping errors
  (merging/splitting line items) are caught by ted_acc_v1 instead. Multiset (not set) so duplicated items count.
* ted_acc_v1: Donut-style 1 - TED/max(|T_pred|,|T_gt|) with Zhang–Shasha tree edit distance on the JSON trees
  (dict keys sorted, list items kept in order). It is sensitive to structure, complementing the flat F1.
* json_valid_v1: share of raw model outputs that parse to a JSON object.
* arith_consistent_v1: share of docs (where checkable) whose parsed values satisfy the line-item/subtotal/total
  identities. Reported ALONGSIDE ground truth's own rate, since CORD receipts are not always internally consistent.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import zss

from oi.data.normalize import NORMALIZE_VERSION, norm_value, parse_number

METRIC_VERSIONS = {
    "f1": "f1_v1",
    "ted_acc": "ted_acc_v1",
    "json_valid": "json_valid_v1",
    "arith": "arith_consistent_v1",
    "normalize": NORMALIZE_VERSION,
}


def flatten(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Flatten nested JSON into (path, normalised value) leaves. Lists share their parent's path (no indices)."""
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for v in obj:
            out += flatten(v, prefix)
    elif obj is not None:
        out.append((prefix, norm_value(obj)))
    return out


def f1_v1(pred: Any, gold: Any) -> dict[str, float]:
    """Per-document counts and F1. Both empty -> F1 1.0. Returns tp/fp/fn so corpus micro-F1 can be pooled."""
    p, g = Counter(flatten(pred)), Counter(flatten(gold))
    tp = sum((p & g).values())
    fp = sum(p.values()) - tp
    fn = sum(g.values()) - tp
    denom = 2 * tp + fp + fn
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 1.0 if denom == 0 else 2 * tp / denom}


def micro_f1_v1(preds: list[Any], golds: list[Any]) -> float:
    """Corpus micro-F1: pool tp/fp/fn over documents (primary reported number)."""
    tp = fp = fn = 0
    for p, g in zip(preds, golds, strict=True):
        r = f1_v1(p, g)
        tp, fp, fn = tp + r["tp"], fp + r["fp"], fn + r["fn"]
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else 2 * tp / d


class _Node:
    def __init__(self, label: str, children: list[_Node] | None = None):
        self.label = label
        self.children = children or []


def _tree(obj: Any, label: str = "root") -> _Node:
    if isinstance(obj, dict):
        return _Node(label, [_tree(obj[k], str(k)) for k in sorted(obj)])
    if isinstance(obj, list):
        return _Node(label, [_tree(v, "[]") for v in obj])
    return _Node(label, [_Node(norm_value(obj))])


def _size(n: _Node) -> int:
    return 1 + sum(_size(c) for c in n.children)


def ted_acc_v1(pred: Any, gold: Any) -> float:
    """Donut-style TED accuracy in [0,1]; 1.0 for identical trees. Unparseable pred (None) -> 0.0 vs non-empty gold."""
    tg = _tree(gold)
    tp = _tree(pred if pred is not None else {})
    d = zss.simple_distance(
        tp,
        tg,
        get_children=lambda n: n.children,
        get_label=lambda n: n.label,
        label_dist=lambda a, b: 0 if a == b else 1,
    )
    return max(0.0, 1 - d / max(_size(tp), _size(tg)))


def json_valid_v1(raw: str) -> bool:
    """True iff `raw` is a JSON object. Strips a single ```json fence since chat models commonly add one."""
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[4:] if s.lower().startswith("json") else s
    try:
        return isinstance(json.loads(s), dict)
    except (json.JSONDecodeError, ValueError):
        return False


def parse_output(raw: str) -> dict | None:
    """Parse model output to a dict (same fence rule as json_valid_v1) or None."""
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[4:] if s.lower().startswith("json") else s
    try:
        v = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return None
    return v if isinstance(v, dict) else None


def _num(d: Any, *path: str) -> float | None:
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return parse_number(d) if d is not None else None


def arith_consistent_v1(doc: Any, tol: float = 0.01) -> bool | None:
    """Check identities where the needed fields exist; None if nothing is checkable.

    (1) sum(menu[].price) == sub_total.subtotal_price  (2) subtotal + tax (+ service) - discount ~= total.total_price
    Relative tolerance `tol` absorbs rounding. A doc passes only if every checkable identity holds.
    """
    if not isinstance(doc, dict):
        return None
    checks: list[bool] = []
    menu = doc.get("menu")
    items = menu if isinstance(menu, list) else ([menu] if isinstance(menu, dict) else [])
    prices = [_num(it, "price") for it in items if isinstance(it, dict)]
    sub = _num(doc, "sub_total", "subtotal_price")
    tot = _num(doc, "total", "total_price")
    if sub is not None and prices and all(p is not None for p in prices):
        checks.append(abs(sum(prices) - sub) <= tol * max(1.0, abs(sub)))  # type: ignore[arg-type]
    if sub is not None and tot is not None:
        tax = _num(doc, "sub_total", "tax_price") or 0.0
        svc = _num(doc, "sub_total", "service_price") or 0.0
        disc = abs(_num(doc, "sub_total", "discount_price") or 0.0)
        checks.append(abs(sub + tax + svc - disc - tot) <= tol * max(1.0, abs(tot)))
    return all(checks) if checks else None
