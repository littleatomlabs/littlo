"""merge.py — E25 S3: merge one FATURA2 adapter into its base in bf16 (prereg build.merge).

What it does, in order (each step stops the run on failure; nothing is retried with other settings):
  1. re-hash the adapter's merge inputs against the pinned list (spec.verify_adapter) and copy ONLY those verified files
     into a clean folder, so the merge cannot read an unverified byte;
  2. load the base snapshot at the pinned revision in bf16 with AutoModelForCausalLM, the class training used (oi.train.sft),
     so the adapter's module names match; trust_remote_code=False (never remote code);
  3. PeftModel.from_pretrained, then check that EVERY tensor in adapter_model.safetensors landed in the model unchanged
     (a key-name mismatch would leave lora_B at its zero init and the "merge" would silently be the base) and that the
     LoRA parameter count equals oi.e22.bases' expect_trainable for this base;
  4. merge_and_unload(); check that a targeted weight changed and an untargeted one (the embedding) did not;
  5. save_pretrained(safe_serialization=True); then copy the base's tokenizer files and chat template UNCHANGED over
     whatever is there, and make generation_config.json byte-identical to the base's (or absent, if the base has none:
     Qwen3.5-9B @c2022362 ships none, and an auto-written one would add stop IDs the reference runs did not have);
  6. write merge.json (schema e25_merge_v1): inputs and their hashes, library versions, every output file's sha256 and
     size, and which base tensors the merged checkpoint does not carry (for Qwen3.5-9B: the vision tower and the MTP head,
     which AutoModelForCausalLM does not load; the card must say so).
The merge runs on CPU: peft computes W + scale * B @ A in float32 on CPU, casts that delta to bf16, then adds it to
the bf16 weight: two roundings.
Usage (host): python -m oi.e25.merge <adapter key> --base-dir <snapshot> --adapter-dir <folder> --out <dir>
              [--dry-run --hashes-json <file> --expect-lora <n>]   (dry-run: tiny models on the laptop only)
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

from oi.e25 import spec

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "chat_template.jinja",
)
GENERATION_CONFIG = "generation_config.json"


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter", choices=sorted(spec.ADAPTERS))
    ap.add_argument("--base-dir", required=True, type=Path)
    ap.add_argument("--adapter-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--dry-run", action="store_true", help="tiny models on the laptop; never a release artefact"
    )
    ap.add_argument("--hashes-json", type=Path, help="dry-run only: pinned hashes of the tiny adapter")
    ap.add_argument("--expect-lora", type=int, help="dry-run only: the tiny adapter's LoRA parameter count")
    a = ap.parse_args(argv)
    if (a.hashes_json or a.expect_lora is not None) and not a.dry_run:
        raise SystemExit(
            "--hashes-json / --expect-lora are dry-run only: real merges use the pinned hashes and counts"
        )
    return a


def base_files(base_dir: Path) -> list[dict]:
    return [
        {"name": p.name, "bytes": p.stat().st_size, "sha256": spec.sha256_file(p)}
        for p in sorted(base_dir.iterdir())
        if p.is_file()
    ]


def safetensor_names(folder: Path) -> list[str]:
    idx = folder / "model.safetensors.index.json"
    if idx.is_file():
        return sorted(json.loads(idx.read_text())["weight_map"])
    from safetensors import safe_open

    names: list[str] = []
    for f in sorted(folder.glob("*.safetensors")):
        with safe_open(str(f), "pt") as fh:
            names += list(fh.keys())
    return sorted(names)


def not_carried(base_names: list[str], merged_names: list[str]) -> dict[str, int]:
    """Base tensors with no counterpart in the merged checkpoint, counted by name group. transformers maps the composite
    Qwen3.5 layout (model.language_model.*) to model.* for the causal-LM class, so that rename is not a loss."""
    merged = set(merged_names)
    out: dict[str, int] = {}
    for n in base_names:
        if n in merged or n.replace("model.language_model.", "model.", 1) in merged:
            continue
        group = ".".join(n.split(".")[:2])
        out[group] = out.get(group, 0) + 1
    return out


def lora_param_count(model) -> int:
    return sum(p.numel() for n, p in model.named_parameters() if ".lora_" in n)


def check_adapter_loaded(model, adapter_file: Path) -> list[str]:
    """Every tensor of the adapter file must equal (after a dtype cast) the parameter PEFT made from it."""
    from safetensors.torch import load_file

    params = dict(model.named_parameters())
    bad, hit = [], 0
    for k, t in load_file(str(adapter_file)).items():
        name = k.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight"
        )
        p = params.get(name)
        if p is None:
            bad.append(f"adapter tensor {k} has no parameter {name} in the model")
            continue
        if not bool((p.detach().cpu() == t.to(p.dtype)).all()):
            bad.append(f"adapter tensor {k} differs from the loaded parameter")
        hit += 1
    if hit == 0:
        bad.append("no adapter tensor matched a model parameter")
    return bad


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs torch + a base snapshot
    a = parse(argv)
    import peft
    import safetensors
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from oi.e22.bases import BASES
    from oi.eval.manifest import git_sha

    started = datetime.now()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} exists and is not empty; a merge never writes over another")
    ad = spec.ADAPTERS[a.adapter]
    base = BASES[ad.base_key]
    hashes = json.loads(a.hashes_json.read_text()) if a.hashes_json else spec.expected_hashes(a.adapter)
    bad = spec.verify_adapter(a.adapter, a.adapter_dir, hashes)
    if bad:
        raise SystemExit("adapter re-hash failed, nothing merged:\n  " + "\n  ".join(bad))
    clean = a.out.parent / f".{a.out.name}.adapter-verified"
    if clean.exists():
        shutil.rmtree(clean)
    clean.mkdir(parents=True)
    for name in spec.MERGE_INPUTS:
        shutil.copy2(a.adapter_dir / name, clean / name)
    if spec.verify_adapter(a.adapter, clean, {k: hashes[k] for k in spec.MERGE_INPUTS}):
        raise SystemExit("the verified copy does not re-hash (disk error?)")

    model = AutoModelForCausalLM.from_pretrained(
        str(a.base_dir), dtype=torch.bfloat16, trust_remote_code=False, low_cpu_mem_usage=True
    )
    emb_before = model.get_input_embeddings().weight.detach().clone()
    pm = PeftModel.from_pretrained(model, str(clean), is_trainable=False)
    problems = check_adapter_loaded(pm, clean / "adapter_model.safetensors")
    n_lora = lora_param_count(pm)
    want = a.expect_lora if a.expect_lora is not None else base.expect_trainable
    if want is not None and n_lora != want:
        problems.append(f"LoRA parameters {n_lora:,} != expected {want:,}")
    # one targeted weight, before the merge (first LoRA-wrapped module's base weight)
    tname, tmod = next(
        (n, m) for n, m in pm.named_modules() if hasattr(m, "lora_A") and hasattr(m, "base_layer")
    )
    w_before = tmod.base_layer.weight.detach().clone()
    if problems:
        raise SystemExit("adapter did not load as trained, nothing merged:\n  " + "\n  ".join(problems))
    merged = pm.merge_and_unload()
    tgt = merged.get_submodule(tname.removeprefix("base_model.model."))
    changed = not bool((tgt.weight.detach() == w_before).all())
    emb_same = bool((merged.get_input_embeddings().weight.detach() == emb_before).all())
    if not changed or not emb_same:
        raise SystemExit(
            f"merge check failed: targeted weight changed={changed}, embedding unchanged={emb_same}"
        )

    a.out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(a.out), safe_serialization=True, max_shard_size="5GB")
    copied = []
    for name in TOKENIZER_FILES:
        if (a.base_dir / name).is_file():
            shutil.copy2(a.base_dir / name, a.out / name)
            copied.append(name)
    gc_action = "copied from base"
    if (a.base_dir / GENERATION_CONFIG).is_file():
        shutil.copy2(a.base_dir / GENERATION_CONFIG, a.out / GENERATION_CONFIG)
    else:
        (a.out / GENERATION_CONFIG).unlink(missing_ok=True)
        gc_action = "removed: the base has none"
    shutil.rmtree(clean)
    base_cfg = json.loads((a.base_dir / "config.json").read_text())
    out_cfg = json.loads((a.out / "config.json").read_text())
    rec = {
        "schema": "e25_merge_v1",
        "adapter": a.adapter,
        "dry_run": a.dry_run,
        "started": started.strftime("%Y-%m-%dT%H:%M:%S"),
        "ended": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        "base": {"model": base.model, "revision": base.revision, "dir_files": base_files(a.base_dir)},
        "adapter_inputs": {k: hashes[k] for k in spec.MERGE_INPUTS},
        "adapter_storage_rel": ad.storage_rel,
        "lora_params": n_lora,
        "check": {
            "adapter_tensors_loaded": True,
            "targeted_weight_changed": changed,
            "embedding_unchanged": emb_same,
        },
        "method": "AutoModelForCausalLM bf16 (CPU) + PeftModel.from_pretrained + merge_and_unload + save_pretrained(safe)",
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "safetensors": safetensors.__version__,
        },
        "tokenizer_files_copied_unchanged": copied,
        "generation_config": gc_action,
        "config": {
            "base_architectures": base_cfg.get("architectures"),
            "merged_architectures": out_cfg.get("architectures"),
            "merged_model_type": out_cfg.get("model_type"),
        },
        "tensors": {"base": len(safetensor_names(a.base_dir)), "merged": len(safetensor_names(a.out))},
        "not_carried": not_carried(safetensor_names(a.base_dir), safetensor_names(a.out)),
        "files": [
            {"name": p.name, "bytes": p.stat().st_size, "sha256": spec.sha256_file(p)}
            for p in sorted(a.out.iterdir())
            if p.is_file()
        ],
    }
    (a.out.parent / f"{a.out.name}.merge.json").write_text(json.dumps(rec, indent=2))
    print(
        json.dumps(
            {k: rec[k] for k in ("adapter", "lora_params", "check", "config", "tensors", "not_carried")},
            indent=1,
        )
    )
    print("MERGE_DONE", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
