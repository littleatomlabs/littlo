"""Tests for oi.e22.slice_guard (S4g = R0 | P1 | P3x, the revised slice guard). Synthetic data only."""

from __future__ import annotations

import numpy as np
import pytest

from oi.e22 import slice_guard as S

KEYS = ["field_type:f", "field_type:gst", "group:per_document"]
ELIG = np.ones(3, dtype=bool)
N_T, PER_T = 7, 40
TEMPLATES = [f"T{i // PER_T}" for i in range(N_T * PER_T)]


def _arm(seeds: int) -> np.ndarray:
    a = np.zeros((seeds, N_T * PER_T, len(KEYS), 3))
    a[..., 0] = 1.0  # every doc: one correct field per slice
    return a


def _lose(x: np.ndarray, seeds: list[int], field: int, template: int, frac: float = 1.0, kind: str = "wrong"):
    """Turn TPs of `field` (and its group) into errors on `frac` of one template's docs, for the given seeds."""
    y = x.copy()
    docs = np.arange(template * PER_T, template * PER_T + int(round(frac * PER_T)))
    for s in seeds:
        tp = y[s, docs, field, 0].copy()
        for j in (field, 2):
            y[s, docs, j, 0] -= tp
            y[s, docs, j, 2] += tp
            if kind == "wrong":
                y[s, docs, j, 1] += tp
    return y


def test_identical_arms_never_block():
    a = _arm(5)
    r = S.guard(a[:3], a, TEMPLATES, KEYS, ELIG, np.zeros(3))
    assert not r["block"].any()


def test_whole_template_loss_r0_blind_but_s4g_blocks():
    a = _arm(5)
    x = _lose(a[:3], [0, 1, 2], field=0, template=3)
    r = S.guard(x, a, TEMPLATES, KEYS, ELIG, np.zeros(3))
    assert not r["R0"][0]  # the gap: the jackknife se swallows a one-template loss
    assert r["P1"][0] and r["P3x"][0] and r["block"][0]


def test_one_bad_x_seed_does_not_block_via_p1_or_p3x():
    a = _arm(5)
    x = _lose(a[:3], [0], field=0, template=3)
    r = S.guard(x, a, TEMPLATES, KEYS, ELIG, np.zeros(3))
    assert not r["P1"][0] and not r["P3x"][0]


def test_reference_losing_the_cell_disables_p3x():
    a = _lose(_arm(5), [4], field=0, template=3)  # one A seed loses the cell itself
    x = _lose(a[:3], [0, 1, 2], field=0, template=3)
    s2 = S.G.seed_var(a)
    r = S.guard(x, a, TEMPLATES, KEYS, ELIG, s2)
    assert not r["cells"][3, 0]
    assert S.lost_reference_cells(a, TEMPLATES, KEYS, ELIG) == ["field_type:f@T3"]


def test_gst_is_excluded_from_p3x():
    a = _arm(5)
    x = _lose(a[:3], [0, 1, 2], field=1, template=3)
    r = S.guard(x, a, TEMPLATES, KEYS, ELIG, np.zeros(3))
    assert not r["P3x"][1] and not r["cells"][:, 1].any()
    assert r["P1"][1]  # gst still has R0 | P1
    assert S.GST_LINE == (
        "gst is not guarded against whole-template losses: A itself loses every gst template on some seed"
    )


def test_p3x_needs_a_slice_drop_above_two_points():
    a = _arm(5)
    # an eighth of one template (5 of 40 docs) lost by omission: cell F1 0.933 > 0.90 -> not a lost cell anyway;
    # a quarter (10 docs) by omission: cell F1 0.857 < 0.90 but the slice drop is 10/280 docs -> about 1.8 points
    x = _lose(a[:3], [0, 1, 2], field=0, template=3, frac=0.25, kind="omit")
    r = S.guard(x, a, TEMPLATES, KEYS, ELIG, np.zeros(3))
    assert r["cells"][3, 0] and r["diff"][0] > -S.THRESHOLD and not r["P3x"][0]


def test_ineligible_slice_never_blocks():
    a = _arm(5)
    x = _lose(a[:3], [0, 1, 2], field=0, template=3)
    r = S.guard(x, a, TEMPLATES, KEYS, np.array([False, True, True]), np.zeros(3))
    assert not r["block"][0]


@pytest.mark.parametrize(
    ("kx", "ka", "want"), [(3, 5, 0.0050), (5, 5, 0.0010), (3, 3, 0.0156), (3, 2, 0.0346)]
)
def test_p3x_bound(kx, ka, want):
    assert abs(S.p3x_bound(kx, ka) - want) < 5e-5
