"""raw.py — E44 runner: untuned Qwen3.5-9B (base 'a', NO adapter) on FATURA2 with the E19 frontier prompt, 0-shot or
3-shot, on the dev export or in the ONE guarded test pass. prereg/E44-fatura2-qwen9b-untuned.yaml arms + test_condition.

Why a new module and not an edit of oi.e21.raw_3shot: that runner (reviewed; E21, E22, E40 and E41 run it) takes only
b / granite / olmo, only dev and only 3 shots. Widening it in place would change reviewed code other experiments still
use; this module leaves it byte-for-byte unchanged and imports every piece that defines the protocol from it or from its
own imports:
  * MAX_MODEL_LEN 8,192, MAX_NEW_TOKENS 1,024, WARMUP 4 and keep_indices (a prompt over 8,192 - 1,024 tokens is not
    generated; its output is "" = all gold fields FN, counted and listed) — oi.e21.raw_3shot;
  * raw_prompt (e19_frontier_prompt_v1 as the system turn, X's own chat template, enable_thinking=False) and
    shots_from_export (e19_shots_v1 from the train export, refused unless the pinned three) — oi.e21.prompts;
  * the base table oi.datalayer.infer_d.BASES['a'] = Qwen/Qwen3.5-9B @c2022362 (Littlo-9B's base), refused if it differs;
  * vLLM greedy load/generate — oi.infer.local.
What is new, and nothing else: k = 0 (the same system turn, no example turns: build_messages(text, [])), base 'a', and the
test branch, copied from oi.train.infer_fatura's guarded path: the receipt tag must equal the run tag, no --limit, and
require_test_once (OI_TEST_ONCE set by ops/run_once.sh) is checked BEFORE any test file is opened; test rows come from the
separate guarded folder (read_export re-checks the receipt and the 1,400 IDs).
infer.json keeps E21's schema `e21_infer_v1`, so the reviewed E21 scorer reads it unchanged (oi.e44.score sets the
experiment number and the agent); it adds "experiment": "E44".
Usage (host, code dir):
  python -m oi.e44.raw <run_tag> <0|3> <usd_per_h> [--split dev|test] [--test-guard-tag TAG] [--limit N]
Writes runs/outputs/<run_tag>/predictions.jsonl ({doc_id, raw}) + infer.json; never overwrites.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

MODEL = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")  # prereg model.base / model.revision
BASE_KEY = "a"
SHOTS = (0, 3)
SPLITS = ("dev", "test")


def run_tag(split: str, k: int) -> str:
    """The one run tag per (split, k) (prereg arms.*.dev_run_tag; test: e44-qwen9b-raw-<k>shot-test)."""
    return f"e44-qwen9b-raw-{k}shot-{split}"


def arm(k: int) -> str:
    return f"raw-{k}shot"


def parse(argv: list[str] | None) -> argparse.Namespace:
    """Arguments plus every refusal that needs no GPU and no data (unit-tested)."""
    ap = argparse.ArgumentParser(prog="python -m oi.e44.raw")
    ap.add_argument("run_tag")
    ap.add_argument("k", type=int, choices=SHOTS)
    ap.add_argument("usd_per_h", type=float)
    ap.add_argument("--split", default="dev", choices=SPLITS)
    ap.add_argument("--test-guard-tag", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.run_tag != run_tag(a.split, a.k):
        raise SystemExit(
            f"run tag {a.run_tag!r} is not {run_tag(a.split, a.k)!r} (prereg E44: one tag per split and k)"
        )
    if a.split == "dev" and a.test_guard_tag:
        raise SystemExit("--test-guard-tag is for the test pass only")
    if a.split == "test":
        if not a.test_guard_tag or a.limit:
            raise SystemExit(
                "test needs --test-guard-tag (the test-guard receipt) and no --limit (one full pass)"
            )
        if a.test_guard_tag != a.run_tag:
            raise SystemExit(
                "test run_tag must equal the test-guard run_tag (the manifest writer checks the run ID)"
            )
    if a.usd_per_h <= 0:
        raise SystemExit("usd_per_h must be the instance's on-demand price (> 0)")
    return a


def check_base(bases: dict) -> tuple[str, str]:
    """infer_d.BASES['a'] must be exactly the pinned model and revision (no silent base change)."""
    got = tuple(bases.get(BASE_KEY, ()))
    if got != MODEL:
        raise SystemExit(f"infer_d.BASES[{BASE_KEY!r}] is {got}, not the prereg's {MODEL}")
    return MODEL


def guard_test(a: argparse.Namespace) -> None:
    """Refuse a test pass not started by ops/run_once.sh for this tag, BEFORE any test file is opened."""
    if a.split == "test":
        from oi.eval.manifest import require_test_once

        require_test_once(a.test_guard_tag)


def load_inputs(a: argparse.Namespace) -> tuple[list[dict], dict, list]:
    """(rows, export info, shots). Test rows only from the guarded folder; the train export only when k = 3."""
    from oi.train.fatura_io import export_dir, guarded_test_dir, read_export

    if a.split == "test":
        rows, info = read_export(guarded_test_dir(), "test", test_guard_tag=a.test_guard_tag)
    else:
        rows, info = read_export(export_dir(), "dev")
    shots: list = []
    if a.k == 3:
        from oi.e21.prompts import shots_from_export

        train_rows, _ = read_export(export_dir(), "train")
        shots = shots_from_export(train_rows)
    if a.limit:
        rows = rows[: a.limit]
    return rows, info, shots


def shots_field(k: int, shots: list) -> dict:
    from oi.prompts.e19_prompt import SHOT_SEED, SHOTS_VERSION

    if k == 0:
        return {"n": 0, "version": None, "seed": None, "ids": []}
    return {"n": 3, "version": SHOTS_VERSION, "seed": SHOT_SEED, "ids": [s.doc_id for s in shots]}


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a GPU + vLLM
    a = parse(argv)
    guard_test(a)  # before any import that could read data
    out = Path("runs/outputs") / a.run_tag
    if (out / "infer.json").exists():
        raise SystemExit(f"{out}/infer.json exists; outputs are never overwritten")

    import torch
    import vllm

    from oi.datalayer.infer_d import BASES, SERVING, instance_type
    from oi.e21.prompts import raw_prompt
    from oi.e21.raw_3shot import MAX_MODEL_LEN, MAX_NEW_TOKENS, WARMUP, keep_indices
    from oi.eval.manifest import git_sha, receipt_field
    from oi.infer.local import LocalConfig, generate, load
    from oi.prompts.e19_prompt import PROMPT_VERSION

    model, rev = check_base(BASES)
    started = datetime.now()
    rows, info, shots = load_inputs(a)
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
        "experiment": "E44",
        "arm": arm(a.k),
        "base_key": BASE_KEY,
        "run_tag": a.run_tag,
        "started": started.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        "split": a.split,
        "test_guard": receipt_field(a.test_guard_tag) if a.split == "test" else None,
        "n_docs": len(rows),
        "limit": a.limit,
        "adapter": "none",
        "s3_adapter": "",
        "models": {"base": model, "revision": rev},
        "prompt": PROMPT_VERSION,
        "shots": shots_field(a.k, shots),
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
        "export": {"sha256": info["files"][a.split], "fatura": info["fatura_content_sha256"]},
    }
    (out / "infer.json").write_text(json.dumps(rec, indent=2))
    # counts only on stdout (no document text, no output text)
    print(
        json.dumps({k: rec[k] for k in ("experiment", "arm", "run_tag", "split", "n_docs", "timings")}),
        flush=True,
    )
    print("INFER_DONE", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
