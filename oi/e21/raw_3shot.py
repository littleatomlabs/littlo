"""raw_3shot.py — E21 arm `raw-3shot`: untuned base X on the FATURA2 dev export with the E19 frontier 3-shot protocol, on a
GPU host. prereg/E21-fatura2-base-swap.yaml arms.raw-3shot.

Why a new runner (the oi.e16.raw_3shot precedent): that one is DocILE + E11 protocol; the E19 frontier arms ran through an
API. The protocol pieces are imported unchanged: e19_frontier_prompt_v1 (system turn) and e19_shots_v1 (three train docs
as user/assistant turns) via oi.e21.prompts (shots picked from the train export and refused unless they are the pinned
three), thinking off through X's own chat template, vLLM greedy, max_model_len 8,192, max_new_tokens 1,024, a 4-doc
warm-up before the timed batch (as E16 raw), so docs/s is warm throughput. Like for like with Sonnet 3-shot on prompt
content, not on the API's chat format.
A prompt with more than 8,192 - 1,024 tokens is not generated; its output is "" (all gold fields FN), counted and
listed (prereg; none expected: dev max 1,256-1,598 tokens, prompt-render). Parsing is the laptop's (parse_e11_v1).
DEV ONLY: the raw arm never touches test (prereg test_condition), so there is no --split.
Usage (host, ~/oi/code): python -m oi.e21.raw_3shot <run_tag> <b|granite|olmo> <usd_per_h> [--limit N]
Writes runs/outputs/<run_tag>/predictions.jsonl ({doc_id, raw}) + infer.json; never overwrites.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

MAX_MODEL_LEN = 8192
MAX_NEW_TOKENS = 1024
WARMUP = 4
E21_BASES = ("b", "granite", "olmo")


def keep_indices(plen: list[int]) -> tuple[list[int], list[int]]:
    """(generated, not generated): a prompt is generated only if prompt + max_new_tokens fits max_model_len."""
    over = [i for i, n in enumerate(plen) if n > MAX_MODEL_LEN - MAX_NEW_TOKENS]
    bad = set(over)
    return [i for i in range(len(plen)) if i not in bad], over


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a GPU + vLLM
    ap = argparse.ArgumentParser()
    ap.add_argument("run_tag")
    ap.add_argument("base", choices=E21_BASES)
    ap.add_argument("usd_per_h", type=float)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    import torch
    import vllm

    from oi.datalayer.infer_d import BASES, SERVING, instance_type
    from oi.e21.prompts import raw_prompt, shots_from_export
    from oi.eval.manifest import git_sha
    from oi.infer.local import LocalConfig, generate, load
    from oi.prompts.e19_prompt import PROMPT_VERSION, SHOT_SEED, SHOTS_VERSION
    from oi.train.fatura_io import export_dir, read_export

    out = Path("runs/outputs") / a.run_tag
    if (out / "infer.json").exists():
        raise SystemExit(f"{out}/infer.json exists; outputs are never overwritten (pick a new run_tag)")
    started = datetime.now()
    rows, info = read_export(export_dir(), "dev")
    train_rows, _ = read_export(export_dir(), "train")
    shots = shots_from_export(train_rows)
    if a.limit:
        rows = rows[: a.limit]
    model, rev = BASES[a.base]
    cfg = LocalConfig(model=model, revision=rev, max_model_len=MAX_MODEL_LEN, max_new_tokens=MAX_NEW_TOKENS)
    t0 = time.time()
    llm = load(cfg)
    load_s = time.time() - t0
    tok = llm.get_tokenizer()
    prompts = [raw_prompt(tok, r["text"], shots) for r in rows]
    plen = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    keep, over = keep_indices(plen)
    generate(llm, cfg, [prompts[i] for i in keep[:WARMUP]])  # warm-up (throughput not polluted)
    g = generate(llm, cfg, [prompts[i] for i in keep])
    texts = [""] * len(prompts)
    for i, t in zip(keep, g["texts"], strict=True):
        texts[i] = t
    n_hit = sum(len(tok(t, add_special_tokens=False)["input_ids"]) >= MAX_NEW_TOKENS for t in texts)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for row, text in zip(rows, texts, strict=True):
            fh.write(json.dumps({"doc_id": row["doc_id"], "raw": text}, ensure_ascii=False) + "\n")
    rec = {
        "schema": "e21_infer_v1",
        "arm": "raw-3shot",
        "base_key": a.base,
        "run_tag": a.run_tag,
        "started": started.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        "split": "dev",
        "test_guard": None,
        "n_docs": len(rows),
        "limit": a.limit,
        "adapter": "none",
        "s3_adapter": "",
        "models": {"base": model, "revision": rev},
        "prompt": PROMPT_VERSION,
        "shots": {"n": 3, "version": SHOTS_VERSION, "seed": SHOT_SEED, "ids": [s.doc_id for s in shots]},
        "thinking": "disabled via chat template enable_thinking=False",
        "decoding": {
            "temperature": 0.0,
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_model_len": MAX_MODEL_LEN,
            "eos_token": tok.eos_token,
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
            "load_s": load_s,
            "warmup_docs": WARMUP,
            "n_hit_max_new_tokens": n_hit,
            "n_prompt_over_max_model_len": len(over),
            "prompt_over_max_model_len_ids": [rows[i]["doc_id"] for i in over],
            "max_prompt_tokens": max(plen) if plen else 0,
        },
        "export": {"sha256": info["files"]["dev"], "fatura": info["fatura_content_sha256"]},
    }
    (out / "infer.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "export"}, indent=1), flush=True)
    print("INFER_DONE", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
