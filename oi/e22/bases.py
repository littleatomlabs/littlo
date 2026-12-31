"""bases.py — E22 base registry: model ID, pinned revision and LoRA targets per base key.

Why here and not in oi.datalayer.infer_d.BASES: E22 adds phi-4 (prereg/E22-fatura2-swap-replication.yaml bases)
whose LoRA targets differ from the E19/E21 seven projections. Revisions are the ones our pre-download check passed
(phi-4 checked for E21; a and granite as pinned in oi.datalayer.infer_d).
ZAYA1.5-8B is not an E22 base (2026-12-13): peft 0.22.0 adapts its fused experts only with lora_dropout = 0, a
recipe change; the target_parameters / require_frozen support stays for any MoE base.
expect_trainable: the PEFT trainable-parameter count the smoke must see at r32. All four come from the CPU meta-device
check of 2026-12-13 (config.json only, no weights), which
reproduced granite's real E21 s44 adapter count exactly. phi-4: 40 layers x (qkv 409,600 + o 327,680 + gate_up
1,310,720 + down 737,280), as its config.json at 2db69c1c predicts (hidden 5,120, 40 / 10 KV heads x 128, ffn 17,920).
"""

from __future__ import annotations

from dataclasses import dataclass, field

E19_TARGETS = r".*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


@dataclass(frozen=True)
class Base:
    key: str
    model: str
    revision: str
    target_modules: str  # regex on module names, as sft's cfg target_modules
    target_parameters: tuple = ()  # PEFT target_parameters (fused 3-D expert weights); () = none
    expect_trainable: int | None = None
    require_adapted: tuple = ()  # module-name fragments that must have > 0 trainable parameters
    require_frozen: tuple = ()  # fragments that must have 0 trainable parameters
    notes: dict = field(default_factory=dict)


BASES = {
    "a": Base(
        "a",
        "Qwen/Qwen3.5-9B",
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        E19_TARGETS,
        # meta-device count (2026-12-13): MLP in all 32 layers, attention
        # in the 8 full-attention layers only (the 24 linear-attention layers' in_proj_*/out_proj are not matched)
        expect_trainable=58_195_968,
    ),
    "granite": Base(
        "granite",
        "ibm-granite/granite-4.2-8b",
        "a7042144125ce5ae64f89610e8289647fc000b9a",
        E19_TARGETS,
        expect_trainable=98_959_360,  # the E21 s44 adapter (7 modules x 40 layers, F32)
    ),
    "phi4": Base(
        "phi4",
        "microsoft/phi-4",
        "2db69c1c3e91a05d2c64a3185acfbaf36f744e25",
        r".*\.(qkv_proj|o_proj|gate_up_proj|down_proj)$",
        expect_trainable=111_411_200,
        require_adapted=("qkv_proj", "o_proj", "gate_up_proj", "down_proj"),
        notes={"pad": "<|dummy_85|>", "eos": "<|im_end|>", "context": 16384, "thinking": "none"},
    ),
}


def _matches(pattern: str, frag: str) -> bool:
    """frag names a whole dotted part of pattern ('o_proj' matches '...attn.o_proj', not '...qkv_proj')."""
    return f".{frag}." in f".{pattern}."


def trainable_report(named_parameters) -> dict:
    """Trainable parameters per adapted module path with the layer index replaced by '*' (the part before .lora_A /
    .lora_B, or the parameter name), and per path the number of distinct layers. Input: (name, parameter) pairs with
    .requires_grad and .numel(), e.g. model.named_parameters(). PEFT target_parameters wrappers appear under their
    module's path (e.g. '...mlp.experts'), which is why an MoE check names 'experts', not the parameter names."""
    import re

    by: dict[str, int] = {}
    layers: dict[str, set] = {}
    total = 0
    for name, p in named_parameters:
        if not p.requires_grad:
            continue
        n = p.numel()
        total += n
        stem = re.split(r"\.lora_(?:A|B|embedding_A|embedding_B|magnitude_vector)\b", name)[0]
        m = re.search(r"\.layers\.(\d+)\.", stem)
        pat = re.sub(r"\.layers\.\d+\.", ".layers.*.", stem)
        by[pat] = by.get(pat, 0) + n
        layers.setdefault(pat, set()).add(m.group(1) if m else "-")
    return {"total": total, "by_path": by, "layers_by_path": {k: len(v) for k, v in layers.items()}}


def check_report(base: Base, rep: dict, n_layers: int | None = None) -> list[str]:
    """Problems with a trainable report for this base (empty = PASS): the prereg's smoke_phi4 check."""
    bad = []
    if base.expect_trainable is not None and rep["total"] != base.expect_trainable:
        bad.append(f"trainable {rep['total']:,} != expected {base.expect_trainable:,}")
    for frag in base.require_adapted:
        hit = [k for k, v in rep["by_path"].items() if v and _matches(k, frag)]
        if not hit:
            bad.append(f"{frag} not adapted")
        elif n_layers and any(rep["layers_by_path"][k] != n_layers for k in hit):
            bad.append(f"{frag} adapted in {[rep['layers_by_path'][k] for k in hit]} layers, not {n_layers}")
    for frag in base.require_frozen:
        if any(_matches(k, frag) for k in rep["by_path"]):
            bad.append(f"{frag} has trainable parameters (must be frozen)")
    return bad
