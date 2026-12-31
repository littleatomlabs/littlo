"""infer_docile.py — E12 inference on a GPU instance: base A (+ LoRA adapter) on the DocILE DEV export.

Why inference and scoring are split: this script only generates and records raw outputs + throughput (`infer.json`),
the laptop scores them (oi.train.score_docile) with f1_docile_v1, the document CI and the layout CI. The layout
bootstrap is shared code in oi/eval; scoring on the laptop means every E12 number is computed by one code path from
saved files, and a scoring bug can be fixed without paying for GPU time again.
Why dev only (plus `train` for smoke): the export holds no test docs (oi.train.docile_io), so an intermediate model
cannot reach test by accident (test-split rule). A-v1-d's single test pass: --split test --test-guard-tag <tag>, which
reads the guarded test export (oi.train.docile_io.export_test) only if the ops/test_guard.py receipt is present and
unchanged, and records the receipt in infer.json. Since the test split also needs
OI_TEST_ONCE=<tag> and the ops/run_once.sh sentinel (oi.eval.manifest.require_test_once): one attempt, never retried.
Why these vLLM settings: max_model_len 16,384 covers the longest dev input + the longest dev target
+ the prompt with room; max_new_tokens 6,144 is above the longest target. Greedy decoding
(reproducible). Offline batch with CUDA graphs = the reference serving setup (ops/serving_reference.yaml) when run on a
g6e.xlarge at 1.861 USD/h, so $/1k docs from this run can count (label recorded by the scorer).
Usage (instance, ~/oi/code): python -m oi.train.infer_docile <run_tag> <adapter_dir|none> <input_order> <usd_per_h>
                             [--split dev|train|test] [--test-guard-tag TAG] [--limit N] [--max-lora-rank R]
Writes runs/outputs/<run_tag>/predictions.jsonl and infer.json (never overwrites).
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

BASE_A = "Qwen/Qwen3.5-9B"
BASE_A_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"  # pre-download safety check CLEAN (safetensors only, no remote code) 2026-11-30
MAX_MODEL_LEN = 16384
MAX_NEW_TOKENS = 6144
SERVING = {"engine": "vllm", "batching": "offline_batch", "enforce_eager": False}


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a GPU + vLLM
    ap = argparse.ArgumentParser()
    ap.add_argument("run_tag")
    ap.add_argument("adapter")
    ap.add_argument("input_order", choices=["rows", "native"])
    ap.add_argument("usd_per_h", type=float)
    ap.add_argument("--split", default="dev", choices=["dev", "train", "test"])
    ap.add_argument("--test-guard-tag", default=None, help="ops/test_guard.py run_tag (test split only)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    a = ap.parse_args(argv)
    if a.split == "test" and (not a.test_guard_tag or a.limit):
        raise SystemExit(
            "test split needs --test-guard-tag (receipt after written approval) and no --limit (one full pass)"
        )
    if a.split == "test" and a.run_tag != a.test_guard_tag:
        raise SystemExit(
            "test run_tag must equal the test-guard run_tag (the manifest writer checks the run ID)"
        )
    if a.split == "test":
        # one attempt only, started via ops/run_once.sh; refused before any test file is opened.
        from oi.eval.manifest import require_test_once

        require_test_once(a.test_guard_tag)

    import torch

    from oi.eval.manifest import git_sha, receipt_field
    from oi.infer.local import LocalConfig, generate, load
    from oi.train.docile_io import read_export
    from oi.train.prompt_docile import PROMPT_VERSION, build_user_message
    from oi.train.sft import docile_export_dir

    out = Path("runs/outputs") / a.run_tag
    if (out / "infer.json").exists():
        raise SystemExit(f"{out}/infer.json exists; outputs are never overwritten (pick a new run_tag)")
    started = datetime.now()
    rows, info = read_export(docile_export_dir(a.input_order), a.split, test_guard_tag=a.test_guard_tag)
    if a.limit:
        rows = rows[: a.limit]
    cfg = LocalConfig(
        model=BASE_A,
        revision=BASE_A_REVISION,
        adapter_path=None if a.adapter == "none" else a.adapter,
        max_model_len=MAX_MODEL_LEN,
        max_new_tokens=MAX_NEW_TOKENS,
        max_lora_rank=a.max_lora_rank,
    )
    llm = load(cfg)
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
        "schema": "e12_infer_v1",
        "run_tag": a.run_tag,
        "started": started.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        "split": a.split,
        "test_guard": receipt_field(a.test_guard_tag) if a.split == "test" else None,
        "n_docs": len(rows),
        "limit": a.limit,
        "input_order": a.input_order,
        "adapter": a.adapter,
        "s3_adapter": os.environ.get("OI_ADAPTER_S3", ""),
        "models": {"base": BASE_A, "revision": BASE_A_REVISION},
        "prompt": PROMPT_VERSION,
        "decoding": {"temperature": 0.0, "max_new_tokens": MAX_NEW_TOKENS, "max_model_len": MAX_MODEL_LEN},
        "serving": SERVING,
        "hardware": {"gpu": torch.cuda.get_device_name(0), "usd_per_h": a.usd_per_h},
        "timings": {k: r[k] for k in ("wall_s", "docs_per_s", "out_tokens", "in_tokens", "out_tok_per_s")},
        "export": {
            "order": info["order"],
            "sha256": info["files"][a.split],
            "docile": info["docile_content_sha256"],
        },
    }
    (out / "infer.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "export"}, indent=1), flush=True)
    print("INFER_DONE", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
