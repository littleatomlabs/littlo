"""Tests for oi.e21.slice_guard (E21 S4 guard). Synthetic data only."""

from __future__ import annotations

import numpy as np

from oi.e21 import slice_guard as G


def _arm(seeds: int, docs: int, slices: int, tp: float = 1.0) -> np.ndarray:
    a = np.zeros((seeds, docs, slices, 3))
    a[..., 0] = tp
    return a


def test_f1_edge_cases():
    assert G.f1(np.array([0.0, 0.0, 0.0])) == 1.0
    assert abs(G.f1(np.array([1.0, 1.0, 1.0])) - 0.5) < 1e-12


def test_slice_keys_eligibility_needs_two_templates():
    gold = [
        {"layout": "T1", "target": {"fields": {"a": ["x"] * 30, "b": ["y"] * 30}}},
        {"layout": "T2", "target": {"fields": {"a": ["x"]}}},
    ]
    keys, info = G.slice_keys(gold, frozenset({"b"}))
    assert info["field_type:a"]["eligible"]  # 31 gold, 2 templates
    assert not info["field_type:b"]["eligible"]  # 30 gold, 1 template (size rule)
    assert info["group:template_constant"]["n_templates"] == 1


def test_identical_arms_do_not_block():
    t = [f"T{i % 4}" for i in range(40)]
    a = _arm(5, 40, 2)
    r = G.guard(a[:3], a, t, np.zeros(2), 3, 5)
    assert not r["block"].any() and np.allclose(r["diff"], 0)


def test_whole_drop_with_no_noise_blocks():
    t = [f"T{i % 4}" for i in range(40)]
    a = _arm(5, 40, 1)
    x = a[:3].copy()
    x[..., 0], x[..., 2] = 0.5, 0.5  # every doc half wrong in every template -> F1 0.667
    r = G.guard(x, a, t, np.zeros(1), 3, 5)
    assert r["block"][0] and r["diff"][0] < -0.3


def test_seed_variance_can_stop_a_block():
    t = [f"T{i % 4}" for i in range(40)]
    a = _arm(5, 40, 1)
    x = a[:3].copy()
    x[..., 0], x[..., 2] = 0.95, 0.05  # a 2.6-point drop everywhere
    assert G.guard(x, a, t, np.zeros(1), 3, 5)["block"][0]
    assert not G.guard(x, a, t, np.array([0.01]), 3, 5)["block"][0]  # A seed SD 0.1 hides it


def test_jackknife_sees_one_template_loss():
    t = [f"T{i % 2}" for i in range(20)]  # two templates
    a = _arm(1, 20, 1)
    x = a.copy()
    x[0, ::2, 0, 0], x[0, ::2, 0, 1], x[0, ::2, 0, 2] = 0, 1, 1  # T0 all wrong
    _, tx = G.template_sums(x[0], t)
    _, ta = G.template_sums(a[0], t)
    assert G.jackknife_var(tx, ta)[0] > 0.1


def test_calibrate_counts_both_directions():
    rng = np.random.default_rng(0)
    t = [f"T{i % 7}" for i in range(70)]
    a = _arm(5, 70, 2)
    a[..., 2] = rng.integers(0, 2, size=(5, 70, 2))  # some FN noise per seed
    r = G.calibrate(a, t, np.array([True, True]), 0.02)
    assert len(r["splits"]) == 10
    assert all({"blocks_3_as_X", "blocks_2_as_X"} <= set(s) for s in r["splits"])


def test_pinned_a_files_are_five_with_s42_ep3():
    assert sorted(G.A_SEEDS) == ["s42", "s43", "s44", "s45", "s46"]
    assert G.A_SEEDS["s42"]["dir"].endswith("e19-a-g1-s42-ep3-dev")
    assert all(len(v["sha256"]) == 64 for v in G.A_SEEDS.values())
