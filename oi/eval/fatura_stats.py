"""fatura_stats.py — the ONE implementation of E19's template-level uncertainty on FATURA2.

Why one module: the E19-G1 gate compares the adapter (oi.train.score_fatura) with the
frontier arms (oi.e19.score). Both must compute the per-template table and the template t-interval the same way, so
both call this module; neither re-implements it.
What it implements (E19's "which CI decides" rule; decided by the lead):
* docs inside a template share layout, seller and labels, so the template is the unit of uncertainty;
* `per_template_f1`: pooled micro F1 of each template's docs (the per-template table, always reported);
* `template_t`: mean of per-template values +- t(0.975, df = n - 1) x SD / sqrt(n);
* `paired_template_t`: the same on per-template F1 differences of two systems on the same docs, plus the win count k
  (templates where a > b). Wherever a rule needs an interval (the epoch pick, any "lower bound > 0"), this decides;
* `template_bootstrap`: the template (cluster) bootstrap of pooled F1, reported beside it (oi.eval.bootstrap, rng 0).
t quantiles are the standard two-sided 97.5% Student values for df 1..120 (E19 has 7 dev and 7 test templates: df 6,
t = 2.447). Outside df 1..120 the functions raise instead of guessing.
* df 1..10: the original table (line unchanged since main 0bce5b5; every stored result used df 6).
* df 11..30 (added for E22-C's paired cluster t over H = 20 clusters, df 19): scipy.stats.t.ppf(0.975,
  df) rounded to 3 decimals, computed 2026-12-13 with scipy 1.17.1 / numpy 2.4.6 in a throwaway venv (scipy is not a
  project dependency). The same command gives the df 1..10 line exactly. tests/test_fatura_stats.py recomputes all 30
  independently (numeric integration of the t density, no scipy) and checks the 3-decimal rounding.
* df 31..120 (added for E22-C's report-only L3, a paired layout t over 98 dev clusters, df 97):
  same command, same scipy/numpy, 2026-12-13; the same test covers them. Nearest a rounding edge:
  df 102, 1.983495 (4.7e-6 below 1.9835).
Inputs: per-doc counts (n_docs, 3) = tp, fp, fn and one template label per doc, in the same order.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from oi.eval.bootstrap import bootstrap_micro_f1_layout

STATS_VERSION = "fatura_template_stats_v1"
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
# df 11..30: scipy.stats.t.ppf(0.975, df), 3 decimals (source in the header). The df 1..10 line above stays as it was.
# Two rows of ten read like a printed t table, so the formatter is kept off this literal.
# fmt: off
T975 |= {
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}
# fmt: on
# df 31..120 (E22-C's report-only L3 needs df 97): same source and rounding as df 11..30.
# fmt: off
T975 |= {
    31: 2.040, 32: 2.037, 33: 2.035, 34: 2.032, 35: 2.030, 36: 2.028, 37: 2.026, 38: 2.024, 39: 2.023, 40: 2.021,
    41: 2.020, 42: 2.018, 43: 2.017, 44: 2.015, 45: 2.014, 46: 2.013, 47: 2.012, 48: 2.011, 49: 2.010, 50: 2.009,
    51: 2.008, 52: 2.007, 53: 2.006, 54: 2.005, 55: 2.004, 56: 2.003, 57: 2.002, 58: 2.002, 59: 2.001, 60: 2.000,
    61: 2.000, 62: 1.999, 63: 1.998, 64: 1.998, 65: 1.997, 66: 1.997, 67: 1.996, 68: 1.995, 69: 1.995, 70: 1.994,
    71: 1.994, 72: 1.993, 73: 1.993, 74: 1.993, 75: 1.992, 76: 1.992, 77: 1.991, 78: 1.991, 79: 1.990, 80: 1.990,
    81: 1.990, 82: 1.989, 83: 1.989, 84: 1.989, 85: 1.988, 86: 1.988, 87: 1.988, 88: 1.987, 89: 1.987, 90: 1.987,
    91: 1.986, 92: 1.986, 93: 1.986, 94: 1.986, 95: 1.985, 96: 1.985, 97: 1.985, 98: 1.984, 99: 1.984, 100: 1.984,
    101: 1.984, 102: 1.983, 103: 1.983, 104: 1.983, 105: 1.983, 106: 1.983, 107: 1.982, 108: 1.982, 109: 1.982, 110: 1.982,
    111: 1.982, 112: 1.981, 113: 1.981, 114: 1.981, 115: 1.981, 116: 1.981, 117: 1.980, 118: 1.980, 119: 1.980, 120: 1.980,
}
# fmt: on


def _f1(tp: float, fp: float, fn: float) -> float:
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else float(2 * tp / d)


def _t975(df: int) -> float:
    if df not in T975:
        raise ValueError(
            f"template t-interval needs df in 1..{max(T975)} (2..{max(T975) + 1} templates), got df {df}"
        )
    return T975[df]


def per_template_f1(counts: Any, templates: Sequence[str]) -> dict[str, float]:
    """{template: pooled micro F1 of its docs}, templates sorted."""
    c = np.asarray(counts, dtype=float)
    if len(c) != len(templates):
        raise ValueError(f"counts ({len(c)}) and templates ({len(templates)}) differ in length")
    acc: dict[str, np.ndarray] = {}
    for row, t in zip(c, templates, strict=True):
        acc[t] = acc.get(t, np.zeros(3)) + row
    return {t: _f1(*acc[t]) for t in sorted(acc)}


def template_t(values: Sequence[float]) -> dict[str, Any]:
    """mean +- t(0.975, n-1) x SD / sqrt(n) over per-template values."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    t = _t975(n - 1)
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    half = t * sd / math.sqrt(n)
    return {"n_templates": n, "df": n - 1, "t975": t, "mean": mean, "ci95": [mean - half, mean + half]}


def paired_template_t(counts_a: Any, counts_b: Any, templates: Sequence[str]) -> dict[str, Any]:
    """Paired template t-interval of F1(a) - F1(b) on the same docs, with the win count and the per-template table."""
    fa, fb = per_template_f1(counts_a, templates), per_template_f1(counts_b, templates)
    diffs = [fa[t] - fb[t] for t in fa]
    r = template_t(diffs)
    r["wins"] = sum(d > 0 for d in diffs)
    r["ties"] = sum(d == 0 for d in diffs)
    r["per_template"] = {t: {"a": fa[t], "b": fb[t], "diff": fa[t] - fb[t]} for t in fa}
    return r


def template_bootstrap(
    counts: Any, templates: Sequence[str], n_boot: int = 10000, seed: int = 0
) -> list[float]:
    """95% template (cluster) bootstrap CI of pooled F1 (oi.eval.bootstrap.bootstrap_micro_f1_layout, rng `seed`)."""
    _, lo, hi = bootstrap_micro_f1_layout(np.asarray(counts), list(templates), n_boot=n_boot, seed=seed)
    return [lo, hi]
