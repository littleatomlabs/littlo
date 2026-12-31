"""dryrun_tiny.py — tiny random stand-ins of the three E25 bases and adapters, for the laptop dry-run.

Why: the project lead asked for a dry-run on the laptop before the AWS run, and the rule is that a dry-run uses
synthetic inputs of REAL shapes with every step exercised. The real bases are 16–29 GB, so each stand-in keeps everything
that decides whether a build step works and shrinks only the sizes that do not:
  - the base's own config.json (architecture class, model_type, layer types, vocab size, special token IDs, rope
    settings) with hidden sizes, layer and head counts shrunk;
  - the base's own tokenizer files, chat template and generation_config.json, byte for byte (fetched at the pinned
    revision), so prompts, token IDs and stop IDs are the real ones;
  - the base checkpoint's tensor NAME layout: Qwen3.5-9B is saved as the composite Qwen3_5ForConditionalGeneration
    (model.language_model.*, model.visual.*) plus the MTP head (mtp.*, which transformers does not model; its names are
    those of the real shard header, with shrunk shapes);
  - an adapter made by PEFT on AutoModelForCausalLM (training's class) with the base's real target_modules regex, saved
    by save_pretrained like oi.train.sft, with lora_B set non-zero so a merge visibly changes weights.
Optionally (`--eos-bias`) the end-of-turn row of lm_head is aligned with the model's final hidden state, so generations stop
early and the dry-run exercises the stop path as well as the length-limit path.
Nothing here is a release artefact or a result. Output goes under the folder given (a scratch folder).
Usage: python -m oi.e25.dryrun_tiny <real base files dir> <base key a|granite|phi4> <out dir> [--eos-bias]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

SHRINK = {
    "a": {
        "text_config": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 16,
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 64,
        },
    },
    "granite": {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
    },
    "phi4": {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
    },
}
COPY = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
)


def shrunk_config(real: dict, key: str) -> dict:
    c = json.loads(json.dumps(real))
    if key == "a":
        t = c["text_config"]
        t.update(SHRINK["a"]["text_config"])
        t["layer_types"] = t["layer_types"][: t["num_hidden_layers"]]
        rot = int(
            t["head_dim"] * t["rope_parameters"]["partial_rotary_factor"]
        )  # 8 -> mrope sections sum to 4
        t["rope_parameters"]["mrope_section"] = (
            [2, 1, 1] if rot == 8 else t["rope_parameters"]["mrope_section"]
        )
        c["vision_config"].update(SHRINK["a"]["vision_config"])
    else:
        c.update(SHRINK[key])
    return c


def mtp_tensors(text_cfg: dict) -> dict:
    """The MTP head's tensor names of the real Qwen3.5-9B shard header, at the shrunk sizes."""
    import torch

    h, i = text_cfg["hidden_size"], text_cfg["intermediate_size"]
    nh, kv, hd = text_cfg["num_attention_heads"], text_cfg["num_key_value_heads"], text_cfg["head_dim"]
    g = torch.Generator().manual_seed(25)

    def r(*s):
        return (torch.randn(*s, generator=g) * 0.02).to(torch.bfloat16)

    p = "mtp.layers.0."
    return {
        "mtp.fc.weight": r(h, 2 * h),
        "mtp.norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "mtp.pre_fc_norm_embedding.weight": torch.ones(h, dtype=torch.bfloat16),
        "mtp.pre_fc_norm_hidden.weight": torch.ones(h, dtype=torch.bfloat16),
        p + "input_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        p + "post_attention_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        p + "mlp.gate_proj.weight": r(i, h),
        p + "mlp.up_proj.weight": r(i, h),
        p + "mlp.down_proj.weight": r(h, i),
        p + "self_attn.q_proj.weight": r(2 * nh * hd, h),  # attn_output_gate doubles q (real: [8192, 4096])
        p + "self_attn.k_proj.weight": r(kv * hd, h),
        p + "self_attn.v_proj.weight": r(kv * hd, h),
        p + "self_attn.o_proj.weight": r(h, nh * hd),
        p + "self_attn.q_norm.weight": torch.ones(hd, dtype=torch.bfloat16),
        p + "self_attn.k_norm.weight": torch.ones(hd, dtype=torch.bfloat16),
    }


def end_token_id(tok) -> int:
    """The token the chat template puts right after an assistant turn's content (the end-of-turn token)."""
    marker = "XYZZYMARK"
    s = tok.apply_chat_template(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": marker}],
        tokenize=False,
        enable_thinking=False,
    )
    rest = s[s.index(marker) + len(marker) :]
    return tok(rest, add_special_tokens=False)["input_ids"][0]


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - laptop dry-run tool
    ap = argparse.ArgumentParser()
    ap.add_argument("real", type=Path)
    ap.add_argument("key", choices=sorted(SHRINK))
    ap.add_argument("out", type=Path)
    ap.add_argument("--eos-bias", action="store_true")
    a = ap.parse_args(argv)
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from oi.e22.bases import BASES

    torch.manual_seed(25)
    base_dir, ad_dir = a.out / "base", a.out / "adapter"
    for d in (base_dir, ad_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    cfg_dict = shrunk_config(json.loads((a.real / "config.json").read_text()), a.key)
    (base_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    for n in COPY:
        if (a.real / n).is_file():
            shutil.copy2(a.real / n, base_dir / n)
    cfg = AutoConfig.from_pretrained(str(base_dir))
    if a.key == "a":
        from transformers import Qwen3_5ForConditionalGeneration

        full = Qwen3_5ForConditionalGeneration(cfg).to(torch.bfloat16)
    else:
        full = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(base_dir))
    end_id = end_token_id(tok)
    if a.eos_bias:
        with torch.no_grad():
            lm = full.get_output_embeddings().weight
            lm[end_id] = lm.abs().max() * 50 * torch.sign(lm[end_id] + 1e-3)
    full.save_pretrained(str(base_dir), safe_serialization=True)
    if a.key == "a":  # the real checkpoint also holds the MTP head
        f = base_dir / "model.safetensors"
        t = load_file(str(f))
        t.update(mtp_tensors(cfg_dict["text_config"]))
        save_file(t, str(f), metadata={"format": "pt"})
    for n in (
        COPY
    ):  # save_pretrained may write its own generation_config; keep the real bytes (or none, like the base)
        if (a.real / n).is_file():
            shutil.copy2(a.real / n, base_dir / n)
        elif n == "generation_config.json":
            (base_dir / n).unlink(missing_ok=True)
    (base_dir / "config.json").write_text(
        json.dumps(cfg_dict, indent=2)
    )  # the shrunk real config, not a re-serialised one

    # the adapter: training's class and target regex, r 8 / alpha 16 (real: r 32 / alpha 64; only sizes differ)
    m = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16)
    pm = get_peft_model(
        m, LoraConfig(r=8, lora_alpha=16, target_modules=BASES[a.key].target_modules, lora_dropout=0.0)
    )
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if ".lora_B." in n:
                p.normal_(0, 0.02)
    n_lora = sum(p.numel() for n, p in pm.named_parameters() if ".lora_" in n)
    pm.save_pretrained(str(ad_dir), safe_serialization=True)
    from oi.e25.spec import sha256_file

    hashes = {n: sha256_file(ad_dir / n) for n in ("adapter_config.json", "adapter_model.safetensors")}
    (a.out / "adapter-hashes.json").write_text(json.dumps(hashes, indent=1))
    info = {
        "key": a.key,
        "end_token_id": end_id,
        "lora_params": n_lora,
        "eos_bias": a.eos_bias,
        "architectures": cfg_dict.get("architectures"),
    }
    (a.out / "tiny.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":  # pragma: no cover
    main()
