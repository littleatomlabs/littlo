"""local.py — vLLM batched inference for a base model or base+LoRA adapter. Greedy decoding only (reproducible).

Why vLLM: continuous batching gives the throughput numbers behind $/1k docs (GPU $/h divided by measured docs/h).
Why greedy (temperature 0): metrics must be reproducible and CIs must reflect doc sampling, not decoding noise.
vLLM is imported lazily so the package imports (and tests run) on a laptop without a GPU; install with `--extra gpu`.

Latency note: with batched serving per-request latency depends on batch size. We log (a) total wall-clock and docs/s
throughput over the batch and (b) a separate batch-size-1 latency pass (`latency_pass`) for p50/p95.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass


@dataclass
class LocalConfig:
    model: str  # HF model ID (preflighted) or local path
    revision: str | None = None
    adapter_path: str | None = None  # LoRA adapter dir, or None for the base model
    max_model_len: int = 4096
    max_new_tokens: int = 1024
    gpu_memory_utilization: float = 0.90
    dtype: str = "auto"
    max_lora_rank: int = (
        16  # vLLM's own default; raise to the adapter's rank (e.g. 32) or it refuses to load (E02 finding)
    )
    quantization: str | None = (
        None  # vLLM quantization name (e.g. 'bitsandbytes'); None = bf16 (default behaviour)
    )
    tensor_parallel_size: int = 1  # GPUs for tensor parallelism; 1 = single GPU (default behaviour)
    # trust_remote_code is deliberately NOT configurable: the project never runs remote code.


def load(cfg: LocalConfig):
    from vllm import LLM  # lazy

    return LLM(
        model=cfg.model,
        revision=cfg.revision,
        dtype=cfg.dtype,
        max_model_len=cfg.max_model_len,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        trust_remote_code=False,
        enable_lora=cfg.adapter_path is not None,
        tensor_parallel_size=cfg.tensor_parallel_size,
        **({"quantization": cfg.quantization} if cfg.quantization else {}),
        **({"max_lora_rank": cfg.max_lora_rank} if cfg.adapter_path is not None else {}),
    )


def generate(llm, cfg: LocalConfig, prompts: list[str]) -> dict:
    """Batched greedy generation. Returns texts + throughput stats (tokens/s, docs/s, wall seconds)."""
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    sp = SamplingParams(temperature=0.0, max_tokens=cfg.max_new_tokens)
    lora = LoRARequest("adapter", 1, cfg.adapter_path) if cfg.adapter_path else None
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, lora_request=lora)
    wall = time.perf_counter() - t0
    texts = [o.outputs[0].text for o in outs]
    out_tok = sum(len(o.outputs[0].token_ids) for o in outs)
    in_tok = sum(len(o.prompt_token_ids) for o in outs)
    return {
        "texts": texts,
        "wall_s": wall,
        "docs_per_s": len(prompts) / wall,
        "out_tokens": out_tok,
        "in_tokens": in_tok,
        "out_tok_per_s": out_tok / wall,
    }


def latency_pass(llm, cfg: LocalConfig, prompts: list[str]) -> dict:
    """Batch-size-1 latency per doc (sequential) -> p50/p95 seconds."""
    lats = []
    for p in prompts:
        t0 = time.perf_counter()
        generate(llm, cfg, [p])
        lats.append(time.perf_counter() - t0)
    lats.sort()
    return {
        "p50_s": statistics.median(lats),
        "p95_s": lats[min(len(lats) - 1, int(0.95 * len(lats)))],
        "n": len(lats),
    }


def cost_per_1k_docs(gpu_usd_per_hour: float, docs_per_s: float) -> float:
    """GPU $/1k docs = hourly price / measured throughput. Price must come from the dated, sourced price record."""
    return gpu_usd_per_hour / (docs_per_s * 3600) * 1000
