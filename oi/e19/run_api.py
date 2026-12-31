"""run_api.py — E19 frontier arms on FATURA2 (prereg/E19-fatura2-frontier.yaml).

    uv run --extra api python -m oi.e19.run_api --arm claude_sonnet55_bedrock --shots 3 --split dev [--limit N]

Same mechanics as oi.e11.run_api (which this does not change): providers from oi.e01.providers, oi.infer.api.run_one
(retries, rate limit, HARD per-arm spend meter checked before every call), resumable cache (same --run-id re-pays
nothing), cost = measured tokens x list price read at run time (the models config, with date + source URL). $/1k is reported
in two columns from the same tokens: standard list price (the gate column) and batch price (beside it).
Meters: spend-<arm>.json in spend_meter_dir() ($OI_SPEND_DIR; outside git, cumulative per arm).
max_output_tokens 16,384 (prereg S4, as E11): billing counts generated tokens only, so the cap costs nothing unless used;
Gemini thinking counts against it (it can run to thousands of tokens per document) and a truncated reply would score as
an empty prediction. Sonnet meter: one combined meter over both routes (config `meter`, prereg S2).
Test split: oi.e11.common.check_test_receipt refuses before any test document is loaded.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from oi.data.fatura import load_split
from oi.e01.providers import anthropic_provider, bedrock_provider, vertex_provider
from oi.e11.common import check_test_receipt
from oi.e19.common import CODE, EXP, finish, load_models
from oi.e19.score import latency_stats
from oi.eval.manifest import make_run_id
from oi.infer.api import Prices, RateLimiter, SpendMeter, run_one
from oi.prompts.e19_prompt import (
    PROMPT_VERSION,
    SHOT_SEED,
    SHOTS_VERSION,
    build_messages,
    est_prefix_tokens,
    select_shots,
)

MAX_OUT = 16384


def project_root():
    for p in CODE.parents:
        if (p / "CLAUDE.md").exists():
            return p
    raise FileNotFoundError("project root not found; set OI_SPEND_DIR to a folder for the spend meter")


def spend_meter_dir() -> Path:
    """$OI_SPEND_DIR when set (a public clone), else the authors' project folder for E19."""
    if os.environ.get("OI_SPEND_DIR"):
        return Path(os.environ["OI_SPEND_DIR"])
    return project_root() / "experiments" / "E19-fatura2-frontier"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--shots", type=int, default=0, choices=[0, 3])
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=None, help="smoke only (manifest not a ledger run)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rps", type=float, default=3.0)
    ap.add_argument("--run-id", default=None, help="reuse to resume")
    ap.add_argument("--test-guard-tag", default=None, help="ops/test_guard.py run_tag (test split only)")
    a = ap.parse_args()
    if a.split == "test" and not a.test_guard_tag:
        raise SystemExit(
            "test split needs --test-guard-tag (ops/test_guard.py --task fatura receipt, after written approval)"
        )

    cfgs = load_models()
    arm = cfgs[a.arm]
    slug = f"{a.arm.replace('_', '')}-{a.shots}shot-{a.split}" + ("-smoke" if a.limit else "")
    run_id = a.run_id or make_run_id(EXP, "baselines", slug)
    out_dir = CODE / "runs" / "outputs" / run_id
    if a.split == "test":  # receipt (task fatura, this arm's model key) checked before any test doc is loaded
        check_test_receipt(a.test_guard_tag, "fatura", f"{arm['key']}-{a.shots}shot", slug, a.limit)
    exs = load_split(a.split)
    if a.limit:
        exs = exs[: a.limit]
    shots = select_shots(load_split("train"), a.shots) if a.shots else []
    system, shot_msgs = build_messages("", shots)
    shot_msgs = shot_msgs[:-1]  # drop the empty final user turn; providers append the real doc

    if arm["provider"] == "bedrock":
        prov = bedrock_provider(
            arm["model_id"],
            system,
            shot_msgs,
            MAX_OUT,
            os.environ.get("OI_AWS_PROFILE", "default"),
            os.environ.get("OI_AWS_REGION", "us-east-1"),
            temperature=arm.get("temperature", 0.0),
        )
    elif arm["provider"] == "anthropic":
        prov = anthropic_provider(arm["model_id"], system, shot_msgs, MAX_OUT)
    else:
        prov = vertex_provider(arm["model_id"], system, shot_msgs, MAX_OUT, False, None, arm.get("location"))
    prices = Prices(arm["input_per_m"], arm["output_per_m"], arm["price_url"], arm["price_retrieved"])
    meter_dir = spend_meter_dir()
    meter_dir.mkdir(parents=True, exist_ok=True)
    meter_name = arm.get("meter", a.arm)  # one combined meter for both Sonnet routes (prereg S2)
    meter = SpendMeter(meter_dir / f"spend-{meter_name}.json", arm["spend_cap_usd"], meter_name)
    limiter, prefix = RateLimiter(a.rps), est_prefix_tokens(shots)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_f = out_dir / "cache.jsonl"
    cache = {}
    if cache_f.exists():
        cache = {r["doc_id"]: r for r in map(json.loads, cache_f.read_text().splitlines())}

    def work(e):
        if e.doc_id in cache:
            return cache[e.doc_id]
        r = run_one(prov, e.text, prices, meter, limiter, MAX_OUT, est_input_tokens=prefix + len(e.text) // 3)
        r["doc_id"] = e.doc_id
        with cache_f.open("a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return r

    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(work, exs))
    wall = time.perf_counter() - t0
    n = len(exs)
    tin, tout = sum(r["input_tokens"] for r in res), sum(r["output_tokens"] for r in res)
    cost = sum(r["cost_usd"] for r in res)
    batch_cost = (tin * arm["batch_input_per_m"] + tout * arm["batch_output_per_m"]) / 1e6
    costs = {
        "usd_total": cost,
        "usd_per_1k_docs": cost / n * 1000,
        "usd_per_1k_docs_batch_price": batch_cost / n * 1000,
        "price_in_per_m": prices.input_per_m,
        "price_out_per_m": prices.output_per_m,
        "batch_price_in_per_m": arm["batch_input_per_m"],
        "batch_price_out_per_m": arm["batch_output_per_m"],
        "price_url": prices.source_url,
        "price_retrieved": prices.retrieved,
        "in_tokens": tin,
        "out_tokens": tout,
        "bucket": arm["bucket"],
        "serving_setup": "api",
    }
    timings = {
        "wall_s": wall,
        "workers": a.workers,
        "latency_per_call": latency_stats([r["latency_s"] for r in res]),
        "note": "per-call latency under concurrency, API provider (not batch-size-1 hardware latency)",
    }
    config = {
        "arm": a.arm,
        "shots": a.shots,
        "shots_version": SHOTS_VERSION if a.shots else None,
        "shot_seed": SHOT_SEED if a.shots else None,
        "shot_ids": [x.doc_id for x in shots],
        "split": a.split,
        "prompt_version": PROMPT_VERSION,
        "temperature": arm.get("temperature", 0.0) if arm["provider"] != "anthropic" else None,
        "json_mode": False,
        "thinking_level": None,
        "max_output_tokens": MAX_OUT,
        "n_docs": n,
        "limit": a.limit,
    }
    models = {"model_id": arm["model_id"], "label": arm["label"], "provider": arm["provider"]}
    hw = {"type": "API", "location": arm.get("location", "")}
    extra = [
        {"in_tok": r["input_tokens"], "out_tok": r["output_tokens"], "latency_s": r["latency_s"]} for r in res
    ]
    m = finish(
        run_id,
        config,
        models,
        hw,
        timings,
        costs,
        [r["text"] for r in res],
        exs,
        extra,
        out_dir,
        a.test_guard_tag,
        a.limit is None,
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "f1": m["f1"],
                "json_valid": m["json_valid"]["value"],
                "usd": cost,
                "usd_per_1k": costs["usd_per_1k_docs"],
                "lat": timings["latency_per_call"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
