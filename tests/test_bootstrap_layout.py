"""test_bootstrap_layout.py — layout (cluster) bootstrap added for the second CI column.

Checks: same point as the document bootstrap; deterministic per seed; one doc per layout behaves like a document
bootstrap (same resampling unit); clustering correlated docs widens the CI; paired version sees a real gain.
"""

import numpy as np
import pytest

from oi.eval.bootstrap import (
    bootstrap_micro_f1,
    bootstrap_micro_f1_layout,
    paired_bootstrap_f1,
    paired_bootstrap_f1_layout,
)


def _counts(seed=0, n=60):
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, 20, n), rng.integers(0, 5, n), rng.integers(0, 5, n)], axis=1)


def test_point_matches_document_bootstrap_and_is_deterministic():
    c = _counts()
    groups = [i // 4 for i in range(len(c))]
    pt, lo, hi = bootstrap_micro_f1_layout(c, groups, n_boot=500, seed=3)
    assert pt == bootstrap_micro_f1(c, n_boot=10)[0]
    assert lo <= pt <= hi
    assert bootstrap_micro_f1_layout(c, groups, n_boot=500, seed=3) == (pt, lo, hi)


def test_singleton_layouts_give_document_like_width():
    c = _counts(1, 200)
    _, dlo, dhi = bootstrap_micro_f1(c, n_boot=2000, seed=0)
    _, llo, lhi = bootstrap_micro_f1_layout(c, list(range(len(c))), n_boot=2000, seed=0)
    assert abs((lhi - llo) - (dhi - dlo)) < 0.25 * (dhi - dlo)


def test_correlated_layouts_widen_the_interval():
    # 20 layouts x 10 docs; docs within a layout share their quality (all good or all bad), so layouts are the unit.
    rows, groups = [], []
    for g in range(20):
        good = g % 2 == 0
        for _ in range(10):
            rows.append([9, 1, 1] if good else [5, 5, 5])
            groups.append(f"L{g}")
    c = np.array(rows)
    _, dlo, dhi = bootstrap_micro_f1(c, n_boot=2000, seed=0)
    _, llo, lhi = bootstrap_micro_f1_layout(c, groups, n_boot=2000, seed=0)
    assert (lhi - llo) > 1.5 * (dhi - dlo)


def test_paired_layout_bootstrap():
    c = _counts(2, 80)
    groups = [i // 5 for i in range(len(c))]
    same = paired_bootstrap_f1_layout(c, c, groups, n_boot=300)
    assert same["diff"] == 0.0 and same["ci_lo"] == 0.0 == same["ci_hi"]
    better = c.copy()
    better[:, 0] += 5
    r = paired_bootstrap_f1_layout(better, c, groups, n_boot=500)
    assert r["diff"] == paired_bootstrap_f1(better, c, n_boot=10)["diff"] and r["ci_lo"] > 0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        bootstrap_micro_f1_layout(_counts(), [0, 1])
