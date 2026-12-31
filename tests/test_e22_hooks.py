"""Stub tests for oi.e22.train's hooks (they must fail CLOSED if sft stops calling them)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from oi.e22 import train as T


class _P:
    def __init__(self, n):
        self.requires_grad, self._n = True, n

    def numel(self):
        return self._n


class _Model:
    config = SimpleNamespace(num_hidden_layers=40)

    def named_parameters(self):
        return [("m.layers.0.self_attn.q_proj.lora_A.default.weight", _P(8))]


def _stubs():
    docs = [SimpleNamespace(doc_id=f"d{i}") for i in range(10)]
    sft = SimpleNamespace(load_train_docs=lambda c: (docs, {}))
    peft = SimpleNamespace(get_peft_model=lambda m, lc: _Model(), PeftModel=None)

    class Trainer:
        def train(self):
            return "trained"

    return sft, peft, Trainer


def _cfg(arm="u-rand-20", check=False):
    e = {"dataset": "fatura", "arm": arm, "base": "granite", "docs_sha256": "x", "check_trainable": check}
    return {"e22": e}


def _install(tmp_path, arm="a0", check=False):
    sft, peft, Trainer = _stubs()
    rec = T.install_hooks(
        _cfg(arm, check), tmp_path, ids=["d1", "d2", "d3"], sft_mod=sft, peft_mod=peft, trainer_cls=Trainer
    )
    return rec, sft, peft, Trainer


def test_normal_order_runs_and_records(tmp_path):
    rec, sft, peft, Trainer = _install(tmp_path)
    docs, info = sft.load_train_docs({})
    assert [d.doc_id for d in docs] == ["d1", "d2", "d3"] and info["e22_docs"][0] == 3
    with pytest.raises(
        SystemExit, match="trainable-parameter check failed"
    ):  # check_trainable off is never PASS
        peft.get_peft_model(_Model(), SimpleNamespace(target_modules="x"))
    out = json.loads((tmp_path / "e22_run.json").read_text())
    assert out["docs"] == [3, "x"] and out["trainable_check"] == ["check_trainable off"]


def test_get_peft_refuses_when_filter_did_not_fire(tmp_path):
    _, _, peft, _ = _install(tmp_path)
    with pytest.raises(SystemExit, match="doc filter did not run"):
        peft.get_peft_model(_Model(), SimpleNamespace(target_modules="x"))
    assert not (tmp_path / "e22_run.json").exists()


def test_trainer_refuses_before_step_one_without_hooks(tmp_path):
    rec, sft, _, Trainer = _install(tmp_path)
    sft.load_train_docs({})  # filter fired, but get_peft was bypassed (e.g. a module-level import in sft)
    with pytest.raises(SystemExit, match="get_peft hook"):
        Trainer().train()


def test_trainer_runs_when_all_hooks_fired(tmp_path, monkeypatch):
    rec, sft, peft, Trainer = _install(tmp_path, check=True)
    monkeypatch.setattr(T.B, "check_report", lambda *a, **k: [])
    sft.load_train_docs({})
    peft.get_peft_model(_Model(), SimpleNamespace(target_modules="x"))
    assert Trainer().train() == "trained"
    T.check_fired(rec)


def test_check_fired_after_run_refuses_without_record(tmp_path):
    rec, *_ = _install(tmp_path, arm="all")
    with pytest.raises(SystemExit, match="e22_run.json"):
        T.check_fired(rec)


def test_init_adapter_target_modules_must_match(tmp_path):
    sft, peft, Trainer = _stubs()
    old = SimpleNamespace(r=32, lora_alpha=64, lora_dropout=0.05, target_modules="other")
    peft.PeftModel = SimpleNamespace(
        from_pretrained=lambda m, d, is_trainable: SimpleNamespace(
            peft_config={"default": old}, named_parameters=list
        )
    )
    cfg = _cfg("u-new-20")
    cfg["e22"]["init_adapter"] = "/a0/adapter"
    T.install_hooks(cfg, tmp_path, ids=["d1"], sft_mod=sft, peft_mod=peft, trainer_cls=Trainer)
    sft.load_train_docs({})
    new = SimpleNamespace(r=32, lora_alpha=64, lora_dropout=0.05, target_modules="x")
    with pytest.raises(SystemExit, match="target_modules"):
        peft.get_peft_model(_Model(), new)


def test_filter_refuses_an_arm_doc_missing_from_the_export(tmp_path):  # mutant h4
    sft, peft, Trainer = _stubs()
    T.install_hooks(_cfg("a0"), tmp_path, ids=["d1", "nope"], sft_mod=sft, peft_mod=peft, trainer_cls=Trainer)
    with pytest.raises(SystemExit, match="not in the train export"):
        sft.load_train_docs({})
