"""infer_x.py — E21 stack inference on a GPU host: base X + its E21 LoRA adapter on the FATURA2 dev export (or the one
guarded test pass of X-stack-d). prereg/E21-fatura2-base-swap.yaml arms.stack, test_condition.

Why not oi.train.infer_fatura (unchanged): it pins BASE_A (Qwen) and writes no instance type. This runner is
the same protocol with a base key: vLLM greedy, max_model_len 4,096, max_new_tokens 1,024 (= E19's), the prompt built
by oi.e21.prompts.stack_prompt (the same chat-template call as oi.train.sft, so a template's default system text, e.g.
OLMo's, is in both; freeze-check N2). Generation stops on the model's eos / generation_config stop ids, as for A; the
ids actually used are recorded (prompt-render showed the trained eos is among them for every base).
Test: --split test needs --test-guard-tag == run_tag, no --limit, --stack-d-seed d from gate-e21d-<x>.json with the
adapter path and OI_ADAPTER_S3 naming e21-<x>-stack-s<d> (the once-only pass cannot run another
seed's adapter), and the run-once sentinel (require_test_once), all BEFORE any test file is opened; the test rows come from the separate guarded folder (oi.train.fatura_io.guarded_test_dir).
Also recorded per pass (prereg cost_reporting): instance type (IMDS), prompt-token max, outputs that hit
max_new_tokens, prompts over max_model_len (none expected: longest train sequence 681 tokens).
Usage (host, ~/oi/code): python -m oi.e21.infer_x <run_tag> <adapter_dir> <b|granite|olmo> <usd_per_h>
                          [--split dev|test] [--test-guard-tag T --stack-d-seed D] [--limit N] [--max-lora-rank R]
Writes runs/outputs/<run_tag>/predictions.jsonl ({doc_id, raw}) + infer.json; never overwrites.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

MAX_MODEL_LEN = 4096  # = oi.train.infer_fatura (E19 recipe.inference)
MAX_NEW_TOKENS = 1024
E21_BASES = ("b", "granite", "olmo")  # prereg bases (keys of oi.datalayer.infer_d.BASES)


def check_args(a: argparse.Namespace) -> None:
    """Refusals that must happen before any model or file is touched (unit-tested)."""
    if a.adapter in ("", "none"):
        raise SystemExit("infer_x is the stack arm: an adapter dir is required (raw X runs oi.e21.raw_3shot)")
    if a.split == "test":
        if not a.test_guard_tag or a.limit or a.run_tag != a.test_guard_tag:
            raise SystemExit("test split needs --test-guard-tag == run_tag and no --limit (one full pass)")
        if a.stack_d_seed is None:
            raise SystemExit("test split needs --stack-d-seed (gate-e21d-<x>.json stack_d_seed)")
        from oi.e21.gate import check_test_adapter

        check_test_adapter(a.base, a.stack_d_seed, a.adapter, os.environ.get("OI_ADAPTER_S3", ""))
    elif a.stack_d_seed is not None:
        raise SystemExit("--stack-d-seed belongs to the test pass only")


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_tag")
    ap.add_argument("adapter")
    ap.add_argument("base", choices=E21_BASES)
    ap.add_argument("usd_per_h", type=float)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--test-guard-tag", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-lora-rank", type=int, default=32)
    ap.add_argument("--stack-d-seed", type=int, choices=(42, 43, 44), default=None, help="test pass only")
    a = ap.parse_args(argv)
    check_args(a)
    return a


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a GPU + vLLM
    a = parse(argv)
    if a.split == "test":
        from oi.eval.manifest import require_test_once

        require_test_once(a.test_guard_tag)  # refused before any test file is opened

    import torch
    import vllm

    from oi.datalayer.infer_d import BASES, SERVING, instance_type
    from oi.e21.prompts import stack_prompt
    from oi.eval.manifest import git_sha, receipt_field
    from oi.infer.local import LocalConfig, generate, load
    from oi.train.fatura_io import export_dir, guarded_test_dir, read_export
    from oi.train.prompt_fatura import PROMPT_VERSION

    out = Path("runs/outputs") / a.run_tag
    if (out / "infer.json").exists():
        raise SystemExit(f"{out}/infer.json exists; outputs are never overwritten (pick a new run_tag)")
    started = datetime.now()
    src = guarded_test_dir() if a.split == "test" else export_dir()
    rows, info = read_export(src, a.split, test_guard_tag=a.test_guard_tag)
    if a.limit:
        rows = rows[: a.limit]
    model, rev = BASES[a.base]
    cfg = LocalConfig(
        model=model,
        revision=rev,
        adapter_path=a.adapter,
        max_model_len=MAX_MODEL_LEN,
        max_new_tokens=MAX_NEW_TOKENS,
        max_lora_rank=a.max_lora_rank,
    )
    llm = load(cfg)
    tok = llm.get_tokenizer()
    prompts = [stack_prompt(tok, r["text"]) for r in rows]
    plen = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    if max(plen) + MAX_NEW_TOKENS > MAX_MODEL_LEN:
        raise SystemExit(
            f"a prompt has {max(plen)} tokens: over max_model_len - max_new_tokens; not generated"
        )
    g = generate(llm, cfg, prompts)
    n_hit = sum(len(tok(t, add_special_tokens=False)["input_ids"]) >= MAX_NEW_TOKENS for t in g["texts"])
    try:  # record only: vLLM's view of generation_config (stop ids); never allowed to lose the outputs
        gen_cfg = dict(llm.llm_engine.model_config.get_diff_sampling_param())
    except Exception as e:  # noqa: BLE001
        gen_cfg = {"unavailable": repr(e)}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for row, text in zip(rows, g["texts"], strict=True):
            fh.write(json.dumps({"doc_id": row["doc_id"], "raw": text}, ensure_ascii=False) + "\n")
    rec = {
        "schema": "e21_infer_v1",
        "arm": "stack",
        "base_key": a.base,
        "run_tag": a.run_tag,
        "started": started.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        "split": a.split,
        "test_guard": receipt_field(a.test_guard_tag) if a.split == "test" else None,
        "n_docs": len(rows),
        "limit": a.limit,
        "adapter": a.adapter,
        "s3_adapter": os.environ.get("OI_ADAPTER_S3", ""),
        "stack_d_seed": a.stack_d_seed,
        "models": {"base": model, "revision": rev},
        "prompt": PROMPT_VERSION,
        "prompt_builder": "oi.e21.prompts.stack_prompt (= oi.train.sft's chat-template call)",
        "decoding": {
            "temperature": 0.0,
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_model_len": MAX_MODEL_LEN,
            "eos_token": tok.eos_token,
            "generation_config_sampling": {k: str(v) for k, v in gen_cfg.items()},
        },
        "serving": SERVING,
        "vllm": vllm.__version__,
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "usd_per_h": a.usd_per_h,
            "instance_type": instance_type(),
        },
        "timings": {
            **{k: g[k] for k in ("wall_s", "docs_per_s", "out_tokens", "in_tokens", "out_tok_per_s")},
            "n_hit_max_new_tokens": n_hit,
            "max_prompt_tokens": max(plen),
        },
        "export": {"sha256": info["files"][a.split], "fatura": info["fatura_content_sha256"]},
    }
    (out / "infer.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "export"}, indent=1), flush=True)
    print("INFER_DONE", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
