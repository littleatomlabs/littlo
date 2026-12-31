"""docile_metrics.py — Phase 2 grader for DocILE: f1_docile_v1 (confirmed by the project lead).

STATUS: CONFIRMED by the lead (2026-12-02), exactly as proposed. The behaviour is frozen from here on (metrics are
sacred): any change is f1_docile_v2 beside this one, never an edit of this file's logic.
The flip from "proposed" was a status-only commit; no line of the scoring code changed.

Input shape (both gold and prediction; gold comes from oi.data.docile.to_target):
  {"kile": {fieldtype: [value, ...] | value}, "line_items": [{fieldtype: value | [value, ...]}, ...]}

Design (the why):
* Unit = a FIELD: a (fieldtype, normalised value) pair, normalised by oi.data.normalize_docile (norm_docile_v1).
  Empty values after normalisation are ignored on both sides.
* KILE part: per document, the SET of (fieldtype, value) pairs. A set (not a multiset) because the gold lists
  distinct values per fieldtype: a text model cannot tell two places of the same printed value apart, and repeating
  a value must neither earn nor cost anything. Fieldtypes not in the gold count as false positives.
* Line-item part: each line item is a set of (fieldtype, value) pairs. Predicted items are matched ONE-TO-ONE to gold
  items by maximum total number of equal pairs (Hungarian algorithm; the same idea as DocILE's official LIR
  matching, which maximises matched fields per item pair). TP = pairs equal within matched item pairs;
  FP = every other predicted line-item pair; FN = every other gold line-item pair. So merging two gold items into
  one, or splitting one into two, costs the fields that end up in the wrong item: grouping errors are penalised,
  which the Phase 1 index-free f1_v1 did not do (it needed ted_acc_v1 for that). Item ORDER does not matter.
* A list value inside a line item (a model may emit two dates) is joined with a space, as the gold does.
* Score = micro F1 pooled over KILE + line-item fields (one number), with the KILE-only and line-item-only F1 reported
  beside it. Unparseable prediction (None) = empty prediction: every gold field is a false negative.
* Diagnostic, not a gate metric: li_flat = the Phase 1 style index-free multiset of line-item pairs (grouping ignored).
  The gap between line-item F1 and li_flat F1 measures grouping errors.
* Corpus score = pool tp/fp/fn over documents (micro). Per-fieldtype counts come back for field-type slices.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from oi.data.normalize_docile import NORMALIZE_VERSION, norm_value

METRIC_VERSION = "f1_docile_v1"
METRIC_STATUS = "confirmed (ADR-026)"  # lead confirmed 2026-12-02; logic unchanged, frozen
METRIC_VERSIONS = {"f1_docile": METRIC_VERSION, "normalize": NORMALIZE_VERSION}


def _as_list(v: Any) -> list:
    if v is None:
        return []
    return list(v) if isinstance(v, list | tuple) else [v]


def kile_pairs(doc: Any) -> set[tuple[str, str]]:
    """Set of (fieldtype, normalised value) KILE pairs of a target/prediction dict."""
    out: set[tuple[str, str]] = set()
    kile = doc.get("kile") if isinstance(doc, dict) else None
    if not isinstance(kile, dict):
        return out
    for ft, vals in kile.items():
        for v in _as_list(vals):
            if isinstance(v, dict | list):
                continue  # malformed nesting: not a value
            n = norm_value(str(ft), v)
            if n:
                out.add((str(ft), n))
    return out


def item_pairs(doc: Any) -> list[set[tuple[str, str]]]:
    """One set of (fieldtype, normalised value) pairs per line item; non-dict items and empty items are dropped."""
    items = doc.get("line_items") if isinstance(doc, dict) else None
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        s = set()
        for ft, v in it.items():
            vals = [str(x) for x in _as_list(v) if not isinstance(x, dict | list)]
            n = norm_value(str(ft), " ".join(vals))
            if n:
                s.add((str(ft), n))
        if s:
            out.append(s)
    return out


def max_weight_matching(w: list[list[int]]) -> list[tuple[int, int]]:
    """Maximum-weight one-to-one matching of rows to columns of a non-negative integer matrix (Hungarian algorithm,
    O(n^3), square-padded with zeros). Returns (row, col) pairs with weight > 0. Pure Python: no scipy dependency.
    The maximum total weight is unique, so the metric does not depend on how ties are broken."""
    nr = len(w)
    nc = len(w[0]) if nr else 0
    n = max(nr, nc)
    if n == 0:
        return []
    big = max((x for row in w for x in row), default=0)
    # cost matrix for minimisation: a[i][j] = big - w[i][j] (1-indexed for the classic e-maxx formulation)
    a = [[0] * (n + 1)] + [
        [0] + [big - (w[i][j] if i < nr and j < nc else 0) for j in range(n)] for i in range(n)
    ]
    inf = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = a[i0][j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = []
    for j in range(1, n + 1):
        i = p[j] - 1
        if i < nr and j - 1 < nc and w[i][j - 1] > 0:
            out.append((i, j - 1))
    return sorted(out)


def _f1(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else 2 * tp / d


def f1_docile_v1(pred: Any, gold: Any) -> dict[str, Any]:
    """Per-document counts. Returns tp/fp/fn (all fields), kile_*/li_* parts, li_flat_* diagnostic, f1, and
    `fields`: {fieldtype: [tp, fp, fn]} for field-type slices. pred=None or a non-dict counts as empty."""
    pred = pred if isinstance(pred, dict) else {}
    fields: dict[str, list[int]] = {}

    def add(ft: str, k: int) -> None:
        fields.setdefault(ft, [0, 0, 0])[k] += 1

    pk, gk = kile_pairs(pred), kile_pairs(gold)
    for ft, _ in pk & gk:
        add(ft, 0)
    for ft, _ in pk - gk:
        add(ft, 1)
    for ft, _ in gk - pk:
        add(ft, 2)
    k_tp, k_fp, k_fn = len(pk & gk), len(pk - gk), len(gk - pk)

    pi, gi = item_pairs(pred), item_pairs(gold)
    w = [[len(a & b) for b in gi] for a in pi]
    matched_p: dict[int, int] = dict(max_weight_matching(w)) if pi and gi else {}
    matched_g = {j: i for i, j in matched_p.items()}
    l_tp = l_fp = l_fn = 0
    for i, a in enumerate(pi):
        b = gi[matched_p[i]] if i in matched_p else set()
        for ft, _ in a & b:
            add(ft, 0)
        for ft, _ in a - b:
            add(ft, 1)
        l_tp += len(a & b)
        l_fp += len(a - b)
    for j, b in enumerate(gi):
        a = pi[matched_g[j]] if j in matched_g else set()
        for ft, _ in b - a:
            add(ft, 2)
        l_fn += len(b - a)

    fp_flat, fg_flat = Counter(x for s in pi for x in s), Counter(x for s in gi for x in s)
    f_tp = sum((fp_flat & fg_flat).values())
    f_fp, f_fn = sum(fp_flat.values()) - f_tp, sum(fg_flat.values()) - f_tp

    tp, fp, fn = k_tp + l_tp, k_fp + l_fp, k_fn + l_fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": _f1(tp, fp, fn),
        "kile_tp": k_tp,
        "kile_fp": k_fp,
        "kile_fn": k_fn,
        "li_tp": l_tp,
        "li_fp": l_fp,
        "li_fn": l_fn,
        "li_flat_tp": f_tp,
        "li_flat_fp": f_fp,
        "li_flat_fn": f_fn,
        "fields": fields,
    }


def micro_f1_docile_v1(preds: list[Any], golds: list[Any]) -> dict[str, float]:
    """Corpus micro F1 (primary number `f1`) plus `kile_f1`, `li_f1` and the `li_flat_f1` diagnostic."""
    tot: Counter = Counter()
    for p, g in zip(preds, golds, strict=True):
        r = f1_docile_v1(p, g)
        tot.update({k: v for k, v in r.items() if isinstance(v, int)})
    return {
        "f1": _f1(tot["tp"], tot["fp"], tot["fn"]),
        "kile_f1": _f1(tot["kile_tp"], tot["kile_fp"], tot["kile_fn"]),
        "li_f1": _f1(tot["li_tp"], tot["li_fp"], tot["li_fn"]),
        "li_flat_f1": _f1(tot["li_flat_tp"], tot["li_flat_fp"], tot["li_flat_fn"]),
        "n_docs": len(golds),
    }
