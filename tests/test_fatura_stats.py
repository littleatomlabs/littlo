"""oi.eval.fatura_stats (E19's one template-uncertainty implementation): checked by hand on small
synthetic counts, so both E19 scorers (oi.train.score_fatura and oi.e19.score) rest on verified arithmetic."""

import math

import numpy as np
import pytest

from oi.eval import fatura_stats as fs


def test_per_template_f1_pools_counts_within_a_template():
    counts = [[2, 0, 0], [0, 2, 0], [1, 0, 1]]  # T1: tp2 fp2 -> 2*2/(4+2) ; T2: tp1 fn1 -> 2/3
    r = fs.per_template_f1(counts, ["T1", "T1", "T2"])
    assert r == pytest.approx({"T1": 4 / 6, "T2": 2 / 3})
    with pytest.raises(ValueError):
        fs.per_template_f1(counts, ["T1"])


def test_template_t_by_hand_df6():
    v = [0.1, 0.2, 0.0, 0.3, 0.15, 0.25, 0.05]
    r = fs.template_t(v)
    half = 2.447 * np.std(v, ddof=1) / math.sqrt(7)
    assert r["df"] == 6 and r["t975"] == 2.447 and r["mean"] == pytest.approx(np.mean(v))
    assert r["ci95"] == pytest.approx([np.mean(v) - half, np.mean(v) + half])


def test_paired_template_t_wins_ties_and_table():
    templates = ["A", "A", "B", "B", "C", "C"]
    a = np.array([[2, 0, 0]] * 6)  # F1 1.0 everywhere
    b = np.array([[1, 2, 0], [0, 0, 0], [2, 0, 0], [0, 0, 0], [3, 2, 0], [0, 0, 0]])  # A 0.5, B 1.0, C 0.75
    r = fs.paired_template_t(a, b, templates)
    assert r["wins"] == 2 and r["ties"] == 1 and r["df"] == 2 and r["t975"] == 4.303
    assert r["per_template"]["A"] == pytest.approx({"a": 1.0, "b": 0.5, "diff": 0.5})
    assert r["mean"] == pytest.approx((0.5 + 0.0 + 0.25) / 3)


def test_outside_df_1_to_120_raises():
    """Still holds past the table: no guessed quantile. The upper edge was df 11 before
    and df 31 before the E22-C extension."""
    with pytest.raises(ValueError, match="df in 1..120"):
        fs.template_t([0.5])  # df 0
    with pytest.raises(ValueError, match="df in 1..120"):
        fs.template_t([0.1] * 122)  # df 121


# The df 1..10 line exactly as main 0bce5b5 shipped it (every stored result used it).
T975_DF1_10_AT_0BCE5B5 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
}


# df 11..30 exactly as main e9e24c8 shipped them, in the module's two rows.
# fmt: off
T975_DF11_30_AT_E9E24C8 = {
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}
# fmt: on


def test_t975_df_11_to_30_unchanged():
    """Adding df 31..120 leaves every df 11..30 value identical (same float, same repr)."""
    for df, t in T975_DF11_30_AT_E9E24C8.items():
        assert fs.T975[df] == t and repr(fs.T975[df]) == repr(t)


def test_t975_df_1_to_10_unchanged():
    """Adding df 11..120 leaves every df <= 10 value identical (same float, same repr), and the
    table is exactly df 1..120 with no gaps."""
    assert sorted(fs.T975) == list(range(1, 121))
    for df, t in T975_DF1_10_AT_0BCE5B5.items():
        assert fs.T975[df] == t and repr(fs.T975[df]) == repr(t)
    for n in range(2, 12):  # 2..11 templates: the df range every past result could use
        v = np.linspace(0.0, 1.0, n) ** 2
        r = fs.template_t(v)
        half = T975_DF1_10_AT_0BCE5B5[n - 1] * float(np.std(v, ddof=1)) / math.sqrt(n)
        assert r["t975"] == T975_DF1_10_AT_0BCE5B5[n - 1]
        assert r["ci95"] == [float(np.mean(v)) - half, float(np.mean(v)) + half]


def _t975_by_integration(df: int) -> float:
    """t(0.975, df) without scipy: Simpson's rule on the Student t density from 0 to x (the CDF is 0.5 + that), then
    bisection for CDF = 0.975. 20,000 Simpson intervals put the integral error far below the 1e-4 the 3-decimal check
    needs (closest to a rounding edge: df 102, 1.983495, 4.7e-6 below 1.9835; the recompute agrees with scipy to ~1e-14)."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def upper_tail_mass(x: float) -> float:  # integral of the density from 0 to x
        g = np.linspace(0.0, x, 20001)
        f = c * (1.0 + g * g / df) ** (-(df + 1) / 2)
        h = x / 20000
        return float(h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum()))

    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if upper_tail_mass(mid) < 0.475:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def test_t975_recomputed_independently_to_3_decimals():
    """Every table value (df 1..120) equals an independent recompute rounded to 3 decimals, and lies
    within 5e-4 of it. The header's source, scipy 1.17.1 t.ppf(0.975, df) on 2026-12-13 in a throwaway venv, gave
    for df 11..30: 2.20099 2.17881 2.16037 2.14479 2.13145 2.11991 2.10982 2.10092 2.09302 2.08596 2.07961 2.07387
    2.06866 2.06390 2.05954 2.05553 2.05183 2.04841 2.04523 2.04227. The same run checked df 31..120 the same way."""
    for df, t in fs.T975.items():
        q = _t975_by_integration(df)
        assert round(q, 3) == t, (df, q, t)
        assert abs(q - t) <= 5e-4 + 1e-9, (df, q, t)


def test_t975_df19_for_e22c():
    """E22-C's prereg: paired cluster t over H = 20 clusters, df 19 (a ValueError before df 11..30 were added)."""
    r = fs.template_t(np.linspace(0.0, 0.1, 20))
    assert r["df"] == 19 and r["t975"] == 2.093


def test_t975_df97_for_e22c_l3():
    """E22-C's report-only L3: paired layout t over 98 dev clusters, df 97 (a ValueError before df 31..120 were added)."""
    r = fs.template_t(np.linspace(0.0, 0.1, 98))
    assert r["df"] == 97 and r["t975"] == 1.985


@pytest.mark.skip(reason="needs every private manifest; the export ships a subset")
def test_every_stored_template_t_unchanged():
    """Every template t-interval stored in runs/manifests/ is reproduced exactly (==, not approx) by the current table
    from the per-template F1 the same manifest stores: adding df 11..120 changes no past result."""
    import json
    from pathlib import Path

    found = 0
    for f in sorted((Path(__file__).resolve().parents[1] / "runs" / "manifests").rglob("*.json")):
        m = json.loads(f.read_text())
        metrics = m.get("metrics") if isinstance(m, dict) else None
        if not isinstance(metrics, dict):
            continue
        block = metrics.get("official", metrics)
        stored = block.get("f1", {}).get("template_t") if isinstance(block.get("f1"), dict) else None
        if not isinstance(stored, dict):
            continue
        pt = block.get("per_template", block.get("per_template_f1"))
        vals = [pt[t]["f1"] if isinstance(pt[t], dict) else pt[t] for t in sorted(pt)]
        assert fs.template_t(vals) == stored, f.name
        found += 1
    assert found >= 50  # 50 manifests at main d0c7503 (E19, E21, E22-B), all df 6


def test_template_bootstrap_matches_shared_layout_bootstrap():
    from oi.eval.bootstrap import bootstrap_micro_f1_layout

    rng = np.random.default_rng(1)
    counts = rng.integers(0, 5, (70, 3))
    templates = [f"T{i % 7}" for i in range(70)]
    _, lo, hi = bootstrap_micro_f1_layout(counts, templates, n_boot=500, seed=0)
    assert fs.template_bootstrap(counts, templates, n_boot=500) == [lo, hi]
