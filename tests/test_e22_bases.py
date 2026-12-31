"""Tests for oi.e22.bases (E22 base registry and the smoke trainable-parameter checks). Fake parameters only."""

from __future__ import annotations

from types import SimpleNamespace

from oi.e22 import bases as B


def _p(n: int, grad: bool = True):
    return SimpleNamespace(requires_grad=grad, numel=lambda: n)


def _phi4_params(layers: int = 40, drop: str | None = None):
    sizes = {"qkv_proj": 409_600, "o_proj": 327_680, "gate_up_proj": 1_310_720, "down_proj": 737_280}
    out = []
    for i in range(layers):
        for mod, n in sizes.items():
            if mod == drop:
                continue
            part = "self_attn" if mod in ("qkv_proj", "o_proj") else "mlp"
            pre = f"base_model.model.model.layers.{i}.{part}.{mod}"
            out += [
                (f"{pre}.lora_A.default.weight", _p(n // 2)),
                (f"{pre}.lora_B.default.weight", _p(n - n // 2)),
            ]
            out.append((f"{pre}.base_layer.weight", _p(10**6, grad=False)))
    return out


def test_phi4_expected_count_passes():
    rep = B.trainable_report(_phi4_params())
    assert rep["total"] == 111_411_200
    assert B.check_report(B.BASES["phi4"], rep, n_layers=40) == []


def test_phi4_missing_module_fails():
    bad = B.check_report(B.BASES["phi4"], B.trainable_report(_phi4_params(drop="o_proj")), n_layers=40)
    assert any("o_proj not adapted" in b for b in bad) and any("expected" in b for b in bad)


def test_o_proj_does_not_match_qkv_proj():
    assert not B._matches("m.layers.*.self_attn.qkv_proj", "o_proj")
    assert B._matches("m.layers.*.self_attn.o_proj", "o_proj")
    assert not B._matches("m.layers.*.mlp.gate_up_proj", "mlp.gate")


def test_moe_router_must_be_frozen_and_experts_adapted():
    # the MoE support stays (ZAYA is not run: 2026-12-13); a synthetic base with ZAYA's layout
    z = B.Base("moe", "m", "r", "x", ("mlp.experts.gate_up_proj",), None, ("experts",), ("mlp.gate",))
    ok = [
        ("m.layers.0.mlp.experts.lora_A.default.weight", _p(8)),
        ("m.layers.0.self_attn.q_proj.lora_A.x", _p(4)),
    ]
    assert B.check_report(z, B.trainable_report(ok)) == []
    router = ok + [("m.layers.0.mlp.gate.lora_A.default.weight", _p(2))]
    assert any("must be frozen" in b for b in B.check_report(z, B.trainable_report(router)))
    no_experts = ok[1:]
    assert any("experts not adapted" in b for b in B.check_report(z, B.trainable_report(no_experts)))


def test_pinned_counts_from_the_meta_device_check():
    # the 2026-12-13 meta-device check (granite = the real E21 adapter)
    want = {"a": 58_195_968, "granite": 98_959_360, "phi4": 111_411_200}
    assert {k: B.BASES[k].expect_trainable for k in want} == want


def test_zaya_is_not_an_e22_base():
    assert "zaya" not in B.BASES
