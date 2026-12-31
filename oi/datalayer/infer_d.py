"""infer_d.py — E13/E14 inference on a GPU instance: base A or base B (+ LoRA adapter) on DocILE DEV or TRAIN-HOLD.

Same generation path and settings as oi.train.infer_docile (vLLM greedy, max_model_len 16,384,
max_new_tokens 6,144, docile_prompt_v1, thinking off via the chat template), so E12, E13 and E14 numbers come from one
decoding setup; it is a separate file only because infer_docile hard-codes base A and the dev/train export splits, and
E13/E14 need base B (E14) and the train-hold subset (E13 failure analysis) without editing that file.
Splits: `dev` (gate runs) or `hold` = the train-hold docs (oi.datalayer.docile_hold), read from the TRAIN export and
filtered to the committed ID list; `infer.json` records `hold_version` so the data-layer builder refuses anything else.
Test (E16 only, 2026-12-04): `--split test --test-guard-tag <run_tag>` reads the guarded test export, only with the
ops/test_guard.py receipt and the ops/run_once.sh sentinel (one attempt); every other caller cannot reach test.
Usage (instance, ~/oi/code): python -m oi.datalayer.infer_d <run_tag> <adapter_dir|none> <a|b> <usd_per_h>
                             [--split dev|hold|test] [--test-guard-tag T] [--limit N] [--max-lora-rank R]
Writes runs/outputs/<run_tag>/predictions.jsonl + infer.json (never overwrites).
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

# the project's bases, pre-download safety check CLEAN (safetensors only, no remote code) 2026-11-30 (base A rev as in oi.train.infer_docile; base B as in E04/E11)
BASES = {
    "a": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
    "b": ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"),
    # E16 (pre-download safety check CLEAN (safetensors only, no remote code) 2026-12-04 at these revisions)
    "granite": ("ibm-granite/granite-4.2-8b", "a7042144125ce5ae64f89610e8289647fc000b9a"),
    "olmo": ("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"),
}
MAX_MODEL_LEN = 16384
MAX_NEW_TOKENS = 6144
SERVING = {"engine": "vllm", "batching": "offline_batch", "enforce_eager": False}


def instance_type() -> str:
    """EC2 instance type from the metadata service (IMDSv2), recorded in every infer.json (E16 prereg v2: g6e.2xlarge is
    pinned for gating passes; a forced deviation must be visible per run). 'unknown' off EC2."""
    import urllib.request

    try:
        tok = (
            urllib.request.urlopen(
                urllib.request.Request(
                    "http://169.254.169.254/latest/api/token",
                    method="PUT",
                    headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
                ),
                timeout=2,
            )
            .read()
            .decode()
        )
        req = urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/instance-type", headers={"X-aws-ec2-metadata-token": tok}
        )
        return urllib.request.urlopen(req, timeout=2).read().decode()
    except Exception:  # noqa: BLE001 - laptop / non-EC2
        return "unknown"


def select_rows(
    split: str, order: str = "rows", test_guard_tag: str | None = None
) -> tuple[list[dict], dict, str]:
    """(rows, export info, export split) for dev, train-hold, or (E16, guarded) test."""
    from oi.datalayer.docile_hold import HOLD_VERSION, hold_ids
    from oi.train.docile_io import read_export
    from oi.train.sft import docile_export_dir

    if split == "dev":
        rows, info = read_export(docile_export_dir(order), "dev")
        return rows, info, "dev"
    if split == "hold":
        rows, info = read_export(docile_export_dir(order), "train")
        ids = set(hold_ids())
        info = {**info, "hold_version": HOLD_VERSION}
        return [r for r in rows if r["doc_id"] in ids], info, "train"
    if split == "test":  # E16 only; read_export opens the guarded test export only with a valid receipt
        rows, info = read_export(docile_export_dir(order), "test", test_guard_tag=test_guard_tag)
        return rows, info, "test"
    raise ValueError(f"split must be dev, hold or test, not {split!r}")


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a GPU + vLLM
    ap = argparse.ArgumentParser()
    ap.add_argument("run_tag")
    ap.add_argument("adapter")
    ap.add_argument("base", choices=sorted(BASES))
    ap.add_argument("usd_per_h", type=float)
    ap.add_argument("--split", default="dev", choices=["dev", "hold", "test"])
    ap.add_argument("--test-guard-tag", default=None, help="ops/test_guard.py run_tag (E16 test split only)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    a = ap.parse_args(argv)
    # E16 test passes: same checks as oi.train.infer_docile (receipt, one full pass, run_tag = guard tag) and
    # the run-once sentinel (ops/run_once.sh), all BEFORE any test file is opened (test-split rule).
    if a.split == "test":
        if not a.test_guard_tag or a.limit or a.run_tag != a.test_guard_tag:
            raise SystemExit("test split needs --test-guard-tag == run_tag and no --limit (one full pass)")
        from oi.eval.manifest import require_test_once

        require_test_once(a.test_guard_tag)

    import torch

    from oi.eval.manifest import git_sha, receipt_field
    from oi.infer.local import LocalConfig, generate, load
    from oi.train.prompt_docile import PROMPT_VERSION, build_user_message

    out = Path("runs/outputs") / a.run_tag
    if (out / "infer.json").exists():
        raise SystemExit(f"{out}/infer.json exists; outputs are never overwritten (pick a new run_tag)")
    started = datetime.now()
    rows, info, export_split = select_rows(a.split, test_guard_tag=a.test_guard_tag)
    if a.limit:
        rows = rows[: a.limit]
    model, rev = BASES[a.base]
    cfg = LocalConfig(
        model=model,
        revision=rev,
        adapter_path=None if a.adapter == "none" else a.adapter,
        max_model_len=MAX_MODEL_LEN,
        max_new_tokens=MAX_NEW_TOKENS,
        max_lora_rank=a.max_lora_rank,
    )
    import time

    t_load = time.time()
    llm = load(cfg)
    # vLLM load time counts in E14's GPU-hour accounting (prereg: train + vLLM load + dev generation)
    load_s = time.time() - t_load
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": build_user_message(r["text"])}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in rows
    ]
    r = generate(llm, cfg, prompts)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for row, text in zip(rows, r["texts"], strict=True):
            fh.write(json.dumps({"doc_id": row["doc_id"], "raw": text}, ensure_ascii=False) + "\n")
    rec = {
        "schema": "e13_infer_v1",
        "run_tag": a.run_tag,
        "started": started.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        "split": a.split,
        "hold_version": info.get("hold_version"),
        "test_guard": receipt_field(a.test_guard_tag) if a.split == "test" else None,
        "n_docs": len(rows),
        "limit": a.limit,
        "input_order": info["order"],
        "adapter": a.adapter,
        "s3_adapter": os.environ.get("OI_ADAPTER_S3", ""),
        "models": {"base": model, "revision": rev},
        "prompt": PROMPT_VERSION,
        "decoding": {"temperature": 0.0, "max_new_tokens": MAX_NEW_TOKENS, "max_model_len": MAX_MODEL_LEN},
        "serving": SERVING,
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "usd_per_h": a.usd_per_h,
            "instance_type": instance_type(),
        },
        "timings": {
            **{k: r[k] for k in ("wall_s", "docs_per_s", "out_tokens", "in_tokens", "out_tok_per_s")},
            "load_s": load_s,
        },
        "export": {
            "order": info["order"],
            "split": export_split,
            "sha256": info["files"][export_split],
            "docile": info["docile_content_sha256"],
        },
    }
    (out / "infer.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "export"}, indent=1), flush=True)
    print("INFER_DONE", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
