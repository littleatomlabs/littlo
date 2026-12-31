"""infer.py — E22 inference on a GPU host: base (+ LoRA adapter) on FATURA2 or DocILE, set dev | arriving | test.
Same protocol as oi.e21.infer_x (FATURA2) and oi.train.infer_docile (DocILE); differences only where E22
needs them:
  - base keys from oi.e22.bases (a, granite, phi4); the prompt is sft's chat-template call (oi.e21.prompts
    .stack_prompt for FATURA2; prompt_docile + enable_thinking=False for DocILE), so train and eval prompts match;
  - set "arriving" = the E22-B/C arriving-eval docs, a subset of the TRAIN export rebuilt by oi.e22.split and checked
    against its pinned sha256 (the update arms' evaluation; never test);
  - set "test" = E22-T only: FATURA2, base phi4, --test-guard-tag == run_tag, no --limit, --stack-d-seed d with
    the adapter path and OI_ADAPTER_S3 naming e22-<x>-stack-s<d>, and the run-once sentinel, all before any test file.
vLLM greedy; FATURA2 max_model_len 4,096 / max_new_tokens 1,024 (E19); DocILE 16,384 / 6,144 (E12).
Usage (host, ~/oi/code): python -m oi.e22.infer <run_tag> <adapter_dir|none> <base> <fatura|docile> <usd_per_h>
                          [--set dev|arriving|test] [--test-guard-tag T --stack-d-seed D] [--limit N] [--max-lora-rank R]
Writes runs/outputs/<run_tag>/predictions.jsonl ({doc_id, raw}) + infer.json (schema e22_infer_v1); never overwrites.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from oi.e22 import bases as B

LIMITS = {"fatura": (4096, 1024), "docile": (16384, 6144)}  # (max_model_len, max_new_tokens)
TEST_BASES = ("phi4",)


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_tag")
    ap.add_argument("adapter")
    ap.add_argument("base", choices=sorted(B.BASES))
    ap.add_argument("dataset", choices=sorted(LIMITS))
    ap.add_argument("usd_per_h", type=float)
    ap.add_argument("--set", dest="set_", default="dev", choices=["dev", "arriving", "test"])
    ap.add_argument("--test-guard-tag", default=None)
    ap.add_argument("--stack-d-seed", type=int, choices=(42, 43, 44), default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-lora-rank", type=int, default=32)
    a = ap.parse_args(argv)
    check_args(a)
    return a


def check_args(a: argparse.Namespace) -> None:
    """Refusals before any model or file is touched (unit-tested)."""
    if a.set_ == "test":
        if a.dataset != "fatura" or a.base not in TEST_BASES:
            raise SystemExit("E22 test passes are FATURA2 phi4 stack-d only (prereg test_condition)")
        if not a.test_guard_tag or a.limit or a.run_tag != a.test_guard_tag:
            raise SystemExit("test needs --test-guard-tag == run_tag and no --limit (one full pass)")
        if a.stack_d_seed is None:
            raise SystemExit("test needs --stack-d-seed (gate-e22d-<x>.json stack_d_seed)")
        tag = f"e22-{a.base}-stack-s{a.stack_d_seed}"
        if tag not in Path(a.adapter).parts:
            raise SystemExit(f"adapter {a.adapter} is not {tag}'s")
        s3 = os.environ.get("OI_ADAPTER_S3", "")
        if s3 and f"/{tag}/" not in s3:
            raise SystemExit(f"OI_ADAPTER_S3 {s3} does not name {tag}")
    elif a.test_guard_tag or a.stack_d_seed is not None:
        raise SystemExit("--test-guard-tag / --stack-d-seed belong to the test pass only")


def load_rows(dataset: str, set_: str, test_guard_tag: str | None) -> tuple[list[dict], dict, str]:
    """(rows, export info, export split name). 'arriving' = the arriving-eval subset of the train export."""
    from oi.e22 import split as S

    if dataset == "fatura":
        from oi.train.fatura_io import export_dir, guarded_test_dir, read_export

        if set_ == "test":
            rows, info = read_export(guarded_test_dir(), "test", test_guard_tag=test_guard_tag)
            return rows, info, "test"
        rows, info = read_export(export_dir(), "train" if set_ == "arriving" else "dev")
        if set_ == "arriving":
            keep = set(S.build_fatura(rows).arriving_eval)
            rows = [r for r in rows if r["doc_id"] in keep]
        return rows, info, "train" if set_ == "arriving" else "dev"
    from oi.train.docile_io import read_export
    from oi.train.sft import docile_export_dir

    rows, info = read_export(docile_export_dir("rows"), "train" if set_ == "arriving" else "dev")
    if set_ == "arriving":
        keep = set(S.build_docile(rows, S.DOCILE_ARRIVING_SHA256_PINNED).arriving_eval)
        rows = [r for r in rows if r["doc_id"] in keep]
    return rows, info, "train" if set_ == "arriving" else "dev"


def build_prompt(tok, dataset: str, text: str) -> str:
    """sft's training prompt for the dataset (the same chat-template call)."""
    if dataset == "fatura":
        from oi.e21.prompts import stack_prompt

        return stack_prompt(tok, text)
    from oi.train.prompt_docile import build_user_message

    return tok.apply_chat_template(
        [{"role": "user", "content": build_user_message(text)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a GPU + vLLM
    a = parse(argv)
    if a.set_ == "test":
        from oi.eval.manifest import require_test_once

        require_test_once(a.test_guard_tag)  # refused before any test file is opened

    import torch
    import vllm

    from oi.datalayer.infer_d import SERVING, instance_type
    from oi.e22 import split as S
    from oi.eval.manifest import git_sha, receipt_field
    from oi.infer.local import LocalConfig, generate, load

    out = Path("runs/outputs") / a.run_tag
    if (out / "infer.json").exists():
        raise SystemExit(f"{out}/infer.json exists; outputs are never overwritten (pick a new run_tag)")
    started = datetime.now()
    rows, info, export_split = load_rows(a.dataset, a.set_, a.test_guard_tag)
    if a.limit:
        rows = rows[: a.limit]
    base = B.BASES[a.base]
    max_len, max_new = LIMITS[a.dataset]
    cfg = LocalConfig(
        model=base.model,
        revision=base.revision,
        adapter_path=None if a.adapter == "none" else a.adapter,
        max_model_len=max_len,
        max_new_tokens=max_new,
        max_lora_rank=a.max_lora_rank,
    )
    llm = load(cfg)
    tok = llm.get_tokenizer()
    prompts = [build_prompt(tok, a.dataset, r["text"]) for r in rows]
    plen = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    if max(plen) + max_new > max_len and a.dataset == "fatura":
        raise SystemExit(
            f"a prompt has {max(plen)} tokens: over max_model_len - max_new_tokens; not generated"
        )
    g = generate(llm, cfg, prompts)
    n_hit = sum(len(tok(t, add_special_tokens=False)["input_ids"]) >= max_new for t in g["texts"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for row, text in zip(rows, g["texts"], strict=True):
            fh.write(json.dumps({"doc_id": row["doc_id"], "raw": text}, ensure_ascii=False) + "\n")
    rec = {
        "schema": "e22_infer_v1",
        "run_tag": a.run_tag,
        "base_key": a.base,
        "dataset": a.dataset,
        "set": a.set_,
        "started": started.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        "test_guard": receipt_field(a.test_guard_tag) if a.set_ == "test" else None,
        "n_docs": len(rows),
        "doc_ids_sha256": S.ids_sha256(sorted(r["doc_id"] for r in rows)),
        "limit": a.limit,
        "adapter": a.adapter,
        "s3_adapter": os.environ.get("OI_ADAPTER_S3", ""),
        "stack_d_seed": a.stack_d_seed,
        "models": {"base": base.model, "revision": base.revision},
        "decoding": {
            "temperature": 0.0,
            "max_new_tokens": max_new,
            "max_model_len": max_len,
            "eos": tok.eos_token,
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
        "export": {"split": export_split, "sha256": info["files"][export_split]},
    }
    (out / "infer.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "export"}, indent=1), flush=True)
    print("INFER_DONE", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
