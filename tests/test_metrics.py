"""Known-answer tests for normalisation and metrics (hand-built examples incl. edge cases)."""

import numpy as np
import pytest

from oi.data.normalize import norm_value, parse_number
from oi.eval.bootstrap import bootstrap_micro_f1, paired_bootstrap_f1
from oi.eval.metrics import (
    arith_consistent_v1,
    f1_v1,
    json_valid_v1,
    micro_f1_v1,
    parse_output,
    ted_acc_v1,
)

GOLD = {
    "menu": [
        {"nm": "Nasi Goreng", "cnt": "2", "price": "20,000"},
        {"nm": "Es Teh", "cnt": "1", "price": "5,000"},
    ],
    "sub_total": {"subtotal_price": "25,000", "tax_price": "2,500"},
    "total": {"total_price": "27,500"},
}


@pytest.mark.parametrize(
    "s,v",
    [
        ("1,000", 1000),
        ("10.000", 10000),
        ("Rp 12.50", 12.5),
        ("1.234,56", 1234.56),
        ("1,234.56", 1234.56),
        ("1,5", 1.5),
        ("1.234.567", 1234567),
        ("-5,000", -5000),
    ],
)
def test_parse_number(s, v):
    assert parse_number(s) == pytest.approx(v)


def test_parse_number_none():
    assert parse_number("abc") is None


def test_norm_value():
    assert norm_value("Rp 10.000") == norm_value("10,000") == "10000"
    assert norm_value("  Nasi   Goreng ") == "Nasi Goreng"
    assert norm_value("Nasi Goreng 2") == "Nasi Goreng 2"  # not numeric -> stays text


def test_f1_identical_is_one():
    assert f1_v1(GOLD, GOLD)["f1"] == 1.0
    assert micro_f1_v1([GOLD], [GOLD]) == 1.0
    assert f1_v1({}, {})["f1"] == 1.0


def test_f1_formatting_insensitive_and_order_insensitive():
    pred = {**GOLD, "menu": list(reversed(GOLD["menu"])), "total": {"total_price": "Rp 27.500"}}
    assert f1_v1(pred, GOLD)["f1"] == 1.0


def test_f1_partial_known_answer():
    # gold has 9 leaves; drop tax (1 fn) and change one price (1 fp + 1 fn) -> tp=7, fp=1, fn=2 -> 14/17
    pred = {
        "menu": [
            {"nm": "Nasi Goreng", "cnt": "2", "price": "21,000"},
            {"nm": "Es Teh", "cnt": "1", "price": "5,000"},
        ],
        "sub_total": {"subtotal_price": "25,000"},
        "total": {"total_price": "27,500"},
    }
    r = f1_v1(pred, GOLD)
    assert (r["tp"], r["fp"], r["fn"]) == (7, 1, 2)
    assert r["f1"] == pytest.approx(14 / 17)


def test_f1_empty_pred_zero():
    assert f1_v1({}, GOLD)["f1"] == 0.0


def test_ted_identical_and_degrading():
    assert ted_acc_v1(GOLD, GOLD) == 1.0
    wrong = {"menu": [], "total": {"total_price": "1"}}
    assert 0.0 <= ted_acc_v1(wrong, GOLD) < 0.6
    one_edit = {**GOLD, "total": {"total_price": "27,000"}}
    assert 0.8 < ted_acc_v1(one_edit, GOLD) < 1.0
    assert ted_acc_v1(None, GOLD) < 0.3


def test_json_validity():
    assert json_valid_v1('{"a": 1}')
    assert json_valid_v1('```json\n{"a": 1}\n```')
    assert not json_valid_v1("[1,2]")
    assert not json_valid_v1('{"a": ')
    assert parse_output("nope") is None


def test_arith():
    assert arith_consistent_v1(GOLD) is True
    bad = {**GOLD, "total": {"total_price": "99,999"}}
    assert arith_consistent_v1(bad) is False
    assert arith_consistent_v1({"menu": [{"nm": "x"}]}) is None
    assert arith_consistent_v1("junk") is None


def test_bootstrap_ci_contains_point_and_paired():
    counts = np.array([[9, 1, 1]] * 50 + [[5, 3, 4]] * 50)
    pt, lo, hi = bootstrap_micro_f1(counts, n_boot=500, seed=1)
    assert lo <= pt <= hi
    assert bootstrap_micro_f1(counts, n_boot=500, seed=1) == (pt, lo, hi)  # deterministic
    r = paired_bootstrap_f1(counts, counts, n_boot=200)
    assert r["diff"] == 0.0 and r["p_two_sided"] == 1.0
    better = np.array([[10, 0, 0]] * 100)
    r2 = paired_bootstrap_f1(better, counts, n_boot=500)
    assert r2["diff"] > 0 and r2["ci_lo"] > 0 and r2["p_two_sided"] < 0.05
