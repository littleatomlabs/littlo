"""bootstrap.py — document-level bootstrap CIs and paired significance (CIs on every number).

Why document-level resampling: the 100-doc dev/test sets are small; docs (not fields) are the independent unit, and
resampling docs keeps field-level micro-F1 honest (pooled tp/fp/fn per resample). Seeds are fixed for reproducibility.
Paired = same resampled doc indices for both systems, so doc difficulty cancels.
"""

from __future__ import annotations

import numpy as np


def _f1_from_counts(c: np.ndarray) -> float:
    tp, fp, fn = c[:, 0].sum(), c[:, 1].sum(), c[:, 2].sum()
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else float(2 * tp / d)


def bootstrap_micro_f1(counts: np.ndarray, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05):
    """counts: (n_docs, 3) array of tp,fp,fn. Returns (point, lo, hi) percentile CI of pooled micro-F1."""
    rng = np.random.default_rng(seed)
    n = len(counts)
    pt = _f1_from_counts(counts)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        stats[i] = _f1_from_counts(counts[rng.integers(0, n, n)])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return pt, float(lo), float(hi)


def bootstrap_mean(values: np.ndarray, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05):
    """CI for a per-doc mean metric (TED acc, validity, arithmetic consistency)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def paired_bootstrap_f1(counts_a: np.ndarray, counts_b: np.ndarray, n_boot: int = 10000, seed: int = 0):
    """Paired bootstrap of F1(A) - F1(B). Returns dict: diff, ci_lo, ci_hi, p_two_sided (share of resamples with
    opposite sign, doubled; a bootstrap approximation, not an exact test)."""
    assert counts_a.shape == counts_b.shape
    rng = np.random.default_rng(seed)
    n = len(counts_a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = _f1_from_counts(counts_a[idx]) - _f1_from_counts(counts_b[idx])
    d = _f1_from_counts(counts_a) - _f1_from_counts(counts_b)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(d), "ci_lo": float(lo), "ci_hi": float(hi), "p_two_sided": float(min(1.0, p))}


# ------------------------------------------------------------------------------------------- layout-level -------
# Why a second CI column: DocILE dev/test hold whole held-out layouts (clusters), and docs of one layout are not
# independent (same template, often the same sender), so a document bootstrap understates the uncertainty about
# "a new layout". The project asks for the document CI and, beside it, a CI that resamples LAYOUTS with replacement and
# pools every doc of each drawn layout (a cluster bootstrap). Point estimates are identical to the document version;
# only the interval changes. Layout IDs come from oi.data.docile.split_layouts(split) (doc_id -> cluster ID).
# Added later; the functions above are unchanged.


def _group_sums(counts: np.ndarray, groups) -> np.ndarray:
    """Sum per-doc (tp, fp, fn) rows within each group label. Returns (n_groups, 3), groups in first-seen order."""
    counts = np.asarray(counts)
    labels = list(groups)
    if len(labels) != len(counts):
        raise ValueError(f"groups ({len(labels)}) and counts ({len(counts)}) differ in length")
    index: dict = {}
    gid = np.array([index.setdefault(g, len(index)) for g in labels], dtype=np.int64)
    out = np.zeros((len(index), counts.shape[1]), dtype=float)
    np.add.at(out, gid, counts)
    return out


def _weighted_f1(sums: np.ndarray, w: np.ndarray) -> np.ndarray:
    """F1 for each row of draw weights w (n_boot, n_groups) over group sums (n_groups, 3)."""
    tot = w @ sums  # (n_boot, 3): pooled tp, fp, fn of each resample
    d = 2 * tot[:, 0] + tot[:, 1] + tot[:, 2]
    return np.where(d == 0, 1.0, 2 * tot[:, 0] / np.where(d == 0, 1, d))


def _draw_weights(rng: np.random.Generator, n_groups: int, n_boot: int) -> np.ndarray:
    """How often each group is drawn in each of n_boot resamples of n_groups groups with replacement."""
    draws = rng.integers(0, n_groups, (n_boot, n_groups))
    w = np.zeros((n_boot, n_groups))
    np.add.at(w, (np.repeat(np.arange(n_boot), n_groups), draws.ravel()), 1)
    return w


def bootstrap_micro_f1_layout(counts, groups, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05):
    """Layout (cluster) bootstrap of pooled micro-F1. counts: (n_docs, 3) tp,fp,fn; groups: layout ID per doc, same
    order. Returns (point, lo, hi); the point equals bootstrap_micro_f1's point."""
    sums = _group_sums(counts, groups)
    rng = np.random.default_rng(seed)
    stats = _weighted_f1(sums, _draw_weights(rng, len(sums), n_boot))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return _f1_from_counts(np.asarray(counts)), float(lo), float(hi)


def paired_bootstrap_f1_layout(counts_a, counts_b, groups, n_boot: int = 10000, seed: int = 0):
    """Paired layout bootstrap of F1(A) - F1(B): the same resampled layouts for both systems. Same return dict as
    paired_bootstrap_f1 (diff, ci_lo, ci_hi, p_two_sided)."""
    counts_a, counts_b = np.asarray(counts_a), np.asarray(counts_b)
    assert counts_a.shape == counts_b.shape
    sa, sb = _group_sums(counts_a, groups), _group_sums(counts_b, groups)
    rng = np.random.default_rng(seed)
    w = _draw_weights(rng, len(sa), n_boot)
    diffs = _weighted_f1(sa, w) - _weighted_f1(sb, w)
    d = _f1_from_counts(counts_a) - _f1_from_counts(counts_b)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(d), "ci_lo": float(lo), "ci_hi": float(hi), "p_two_sided": float(min(1.0, p))}
