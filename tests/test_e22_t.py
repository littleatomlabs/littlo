"""E22-T gate (oi.e22.gate e22t_texts / e22t_report) and the scorer's test-pass plumbing (config_for, train_source).

The test analysis is written and reviewed before any test number exists, so every refusal and both
lines are pinned here on synthetic inputs; the claim, power and fused-qkv words are read from the frozen prereg."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from oi.e21 import gate as E21
from oi.e22 import gate as G
from oi.e22 import score as SC

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def texts():
    return G.e22t_texts(yaml.safe_load((ROOT / G.PREREG).read_text()))


def test_texts_are_the_prereg_words(texts):
    assert texts["claim"].startswith("the owned recipe survives a swap to x on FATURA2")
    assert texts["claim"].endswith("at <= 1/10 of the frontier's cost")
    assert texts["fused_qkv"].startswith("fused qkv / gate_up projections") and "111 M" in texts["fused_qkv"]
    assert (
        "gst 0/3 at every size and kind" in texts["power"]
        and "wrong value: whole template 58/58" in texts["power"]
    )
    assert (
        texts["trainable_parameters"].startswith("At r32")
        and "phi-4 111,411,200" in texts["trainable_parameters"]
    )
    assert texts["trainable_parameters"].endswith(
        "Stated beside every swap claim: the adapters differ in size by base."
    )
    assert (
        texts["p1_disclosure"]
        == 'P1 ignores X\'s own seed variance (its "every X seed" clause partly covers it).'
    )
    assert texts["gst_ranges"] == {
        "Template2": (0.792, 1.0),
        "Template7": (0.438, 0.997),
        "Template48": (0.02, 1.0),
    }


def test_texts_refuse_an_edited_rule(texts):
    pre = yaml.safe_load((ROOT / G.PREREG).read_text())
    for g in pre["gates"]:
        if str(g["id"]).startswith("E22-T"):
            g["rule"] = g["rule"].replace('for phi-4 "', "for phi-4 ")
    with pytest.raises(SystemExit, match="not as frozen"):
        G.e22t_texts(pre)


TAG = "e22-phi4-stack-d-test"


def _inputs():
    gate = {
        "schema": "gate_verdict_v1",
        "experiment": "E22",
        "gate": "E22-D",
        "model": "e22-phi4-stack-d",
        "verdict": "pass",
        "stack_d_seed": 43,
    }
    cells = {
        "Template2": {"x_seed_f1": [0.997, 1.0, 1.0], "a_range": [0.7915407854984894, 1.0]},
        "Template7": {"x_seed_f1": [0.997, 0.997, 0.997], "a_range": [0.4375, 0.9974937343358395]},
        "Template48": {"x_seed_f1": [1.0, 1.0, 1.0], "a_range": [0.019801980198019802, 1.0]},
    }
    rep = {
        "schema": "e22_swap_v1",
        "gate": "E22-D",
        "base_key": "phi4",
        "verdict": "pass",
        "stack_d_seed": 43,
        "disclosures": [G.GST_LINE],
        "S4g": {"gst": {"cells": cells}},
    }
    xrec = {
        "schema": "e22_infer_v1",
        "run_tag": TAG,
        "set": "test",
        "base_key": "phi4",
        "dataset": "fatura",
        "limit": 0,
        "test_guard": {"run_tag": TAG},
        "stack_d_seed": 43,
        "adapter": "/home/ubuntu/oi/ckpt/e22-phi4-stack-s43/adapter",
        "s3_adapter": "s3://b/loop/e22-phi4-stack-s43/adapter/",
    }
    xman = {"run_id": f"E22-loop-{TAG}-20261214-0100", "metrics": {"official": {"f1": {"value": 0.97}}}}
    return gate, rep, xrec, xman


def _run(texts, gate, rep, xrec, xman, x_f1=0.97, usd=0.03):
    return G.e22t_report("phi4", gate, rep, xrec, xman, x_f1, 0.9811, usd, {"mean": 0.0}, texts, "abc")


def test_report_pass_carries_claim_gst_line_and_beside(texts):
    r = _run(texts, *_inputs())
    assert r["verdict"] == "pass" and r["claim"]["holds"] and r["claim"]["text"] == texts["claim"]
    assert r["claim"]["gst_line"] == G.GST_LINE
    b = r["beside_descriptive_only"]
    assert b["guard_power"] == texts["power"] and b["fused_qkv"] == texts["fused_qkv"]
    assert b["tuned_on_a"].startswith("the recipe was tuned on A") and "Template7" in b["gst_cells_dev"]
    assert (
        b["trainable_parameters"] == texts["trainable_parameters"]
        and b["p1_disclosure"] == texts["p1_disclosure"]
    )
    assert G.FALSE_PASS_BAND in b["e22d_s2_false_pass_band"]
    assert r["inputs"]["x_test"]["sha256"] == "abc"
    assert r["S2_test"]["line"] == E21.S2_TEST_LINE == 0.951 and r["S3"]["line"] == E21.S3_LINE == 0.593


@pytest.mark.parametrize(
    ("x_f1", "usd", "verdict"),
    [(0.951, 0.593, "pass"), (0.9509, 0.03, "fail"), (0.97, 0.5931, "fail")],
)
def test_report_lines_are_inclusive_points(texts, x_f1, usd, verdict):
    gate, rep, xrec, xman = _inputs()
    xman["metrics"]["official"]["f1"]["value"] = x_f1
    r = _run(texts, gate, rep, xrec, xman, x_f1=x_f1, usd=usd)
    assert r["verdict"] == verdict and r["claim"]["holds"] == (verdict == "pass")
    assert (r["claim"]["text"] is None) == (verdict == "fail")


def _set(d, path, v):
    *head, last = path
    for k in head:
        d = d[k]
    if v is KeyError:
        del d[last]
    else:
        d[last] = v


BAD = [
    (0, ("verdict",), "fail", "not an E22-D pass"),
    (0, ("experiment",), "E21", "not an E22-D pass"),
    (0, ("model",), "e22-granite-stack-d", "not an E22-D pass"),
    (0, ("stack_d_seed",), 45, "disagree"),
    (1, ("stack_d_seed",), 44, "disagree"),
    (1, ("verdict",), "fail", "disagree"),
    (1, ("base_key",), "granite", "not the E22-D report"),
    (1, ("disclosures",), [], "gst line"),
    (2, ("test_guard",), None, "test-guard receipt"),
    (2, ("test_guard", "run_tag"), "e22-phi4-stack-d-other", "test-guard receipt"),
    (2, ("run_tag",), "e22-phi4-stack-s43-test", "test-guard receipt"),
    (2, ("set",), "dev", "full FATURA2 test pass"),
    (2, ("limit",), 5, "full FATURA2 test pass"),
    (2, ("base_key",), "granite", "full FATURA2 test pass"),
    (2, ("stack_d_seed",), 44, "stack_d_seed 44"),
    (2, ("adapter",), "/home/ubuntu/oi/ckpt/e22-phi4-stack-s44/adapter", "is not e22-phi4-stack-s43's"),
    (2, ("s3_adapter",), "s3://b/loop/e22-phi4-stack-s44/adapter/", "is not e22-phi4-stack-s43's"),
    (2, ("s3_adapter",), "", "is not e22-phi4-stack-s43's"),
    (3, ("run_id",), "E22-loop-e22-phi4-stack-s43-dev-20261213-1209", "TEST manifest"),
    (3, ("metrics", "official", "f1", "value"), 0.96, "TEST manifest"),
    (1, ("S4g", "gst", "cells", "Template7", "a_range"), [0.5, 0.997], "prereg's 0.438-0.997"),
    (1, ("S4g", "gst", "cells", "Template48"), KeyError, "three templates"),
    (1, ("S4g", "gst", "cells", "Template2", "x_seed_f1"), [1.0, 1.0], "prereg's 0.792-1.0"),
]


@pytest.mark.parametrize(("i", "path", "v", "match"), BAD)
def test_report_refusals(texts, i, path, v, match):
    ins = list(copy.deepcopy(_inputs()))
    _set(ins[i], path, v)
    with pytest.raises(SystemExit, match=match):
        _run(texts, *ins)


# ---- the scorer's test-pass plumbing


def test_config_for_stack_d_is_test_only():
    assert SC.config_for("e22-phi4-stack-d-test") == {
        "tag": "e22-phi4-stack-d", "set": "test", "dataset": "fatura", "arm": "all", "base": "phi4"
    }  # fmt: skip
    with pytest.raises(SystemExit, match="only on test"):
        SC.config_for("e22-phi4-stack-d-dev")


def test_train_source(tmp_path):
    out = tmp_path / "out"
    assert SC.train_source({"set": "dev"}, out, None) == out
    with pytest.raises(SystemExit, match="test pass only"):
        SC.train_source({"set": "dev"}, out, str(tmp_path))
    rec = {"set": "test", "base_key": "phi4", "stack_d_seed": 43}
    with pytest.raises(SystemExit, match="needs --stack-d-dev"):
        SC.train_source(rec, out, None)
    d = tmp_path / "e22-phi4-stack-s43-dev"
    d.mkdir()
    (d / "infer.json").write_text(json.dumps({"run_tag": "e22-phi4-stack-s44-dev"}))
    with pytest.raises(SystemExit, match="not e22-phi4-stack-s43-dev"):
        SC.train_source(rec, out, str(d))
    (d / "infer.json").write_text(json.dumps({"run_tag": "e22-phi4-stack-s43-dev"}))
    assert SC.train_source(rec, out, str(d)) == d


def test_report_refuses_a_seed_outside_42_44_even_when_both_files_agree(texts):
    gate, rep, xrec, xman = _inputs()
    gate["stack_d_seed"] = rep["stack_d_seed"] = xrec["stack_d_seed"] = 45
    with pytest.raises(SystemExit, match="disagree"):
        _run(texts, gate, rep, xrec, xman)


@pytest.mark.parametrize("tag", [None, "e22-phi4-stack-s43-test"])
def test_report_refuses_a_receipt_that_is_absent_or_not_stack_d(texts, tag):
    gate, rep, xrec, xman = _inputs()
    xrec["run_tag"] = tag
    xrec["test_guard"] = {"run_tag": tag}  # receipt and run agree, but it is not x-stack-d's pass
    with pytest.raises(SystemExit, match="test-guard receipt"):
        _run(texts, gate, rep, xrec, xman)


def test_texts_refuse_a_missing_gst_range():
    pre = yaml.safe_load((ROOT / G.PREREG).read_text())
    for g in pre["gates"]:
        if str(g["id"]).startswith("E22-T"):
            g["rule"] = g["rule"].replace("Template48 0.020-1.000", "Template48 0.020 to 1.000")
    with pytest.raises(SystemExit, match="not as frozen"):
        G.e22t_texts(pre)


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        (("comparators", "trainable_parameters"), "Stated beside every swap claim", "Noted"),
        (("guard", "disclosure"), "Also stated: P1 ignores", "P1 ignores"),
    ],
)
def test_texts_refuse_edited_beside_lines(path, old, new):
    pre = yaml.safe_load((ROOT / G.PREREG).read_text())
    pre[path[0]][path[1]] = pre[path[0]][path[1]].replace(old, new)
    with pytest.raises(SystemExit, match="not as frozen"):
        G.e22t_texts(pre)
