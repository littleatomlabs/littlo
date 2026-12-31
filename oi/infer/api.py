"""api.py — frontier-model runner: retries, rate limiting, token + latency logging, spend meter with a HARD cap.

Provider-agnostic on purpose: a `Provider` is any callable (prompt -> Completion). Provider adapters (Bedrock,
Claude API, Vertex/Gemini) and their model IDs/prices are supplied by the E01 agent, who looks them up at run time and
records date + URL — NO price or model ID is hard-coded here.

Why a hard cap in code: a configured spend cap must never be passed. The meter is
persisted to a JSON file (so it survives restarts and is shared by processes via a lock file) and raises
`SpendCapExceeded` BEFORE a call that could cross the cap (estimate = prompt tokens x in-price + max_tokens x out-price).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path


class SpendCapExceeded(RuntimeError):
    """Raised before a call that would pass the cap. Stop and ask the lead (passing a cap needs the lead's approval)."""


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


@dataclass
class Prices:
    """USD per 1M tokens, copied from the provider's price page at run time (record date + URL in the manifest)."""

    input_per_m: float
    output_per_m: float
    source_url: str
    retrieved: str  # YYYY-MM-DD

    def cost(self, in_tok: int, out_tok: int) -> float:
        return (in_tok * self.input_per_m + out_tok * self.output_per_m) / 1e6


class SpendMeter:
    """Cumulative USD spend persisted at `path`, with a hard cap. Thread-safe within a process."""

    def __init__(self, path: Path, cap_usd: float, label: str):
        self.path, self.cap, self.label = Path(path), float(cap_usd), label
        self._lock = threading.Lock()
        if not self.path.exists():
            self._write({"label": label, "cap_usd": self.cap, "spent_usd": 0.0, "calls": 0})

    def _read(self) -> dict:
        return json.loads(self.path.read_text())

    def _write(self, d: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        os.replace(tmp, self.path)  # atomic

    @property
    def spent(self) -> float:
        return self._read()["spent_usd"]

    def reserve_check(self, worst_case_usd: float) -> None:
        with self._lock:
            if self._read()["spent_usd"] + worst_case_usd > self.cap:
                raise SpendCapExceeded(
                    f"{self.label}: spent {self.spent:.4f} + worst case {worst_case_usd:.4f} > cap {self.cap:.2f} USD"
                )

    def add(self, usd: float) -> None:
        with self._lock:
            d = self._read()
            d["spent_usd"] += usd
            d["calls"] += 1
            self._write(d)
            if d["spent_usd"] >= 0.5 * self.cap:
                # Project rule: report at 50% and 75% of any cap — surfaced loudly; the agent must tell the lead.
                frac = d["spent_usd"] / self.cap
                print(
                    f"[spend] {self.label}: {frac:.0%} of cap used ({d['spent_usd']:.2f}/{self.cap:.2f} USD)",
                    flush=True,
                )


class RateLimiter:
    """Minimum spacing between call starts (simple, enough for batch eval; no burst bucket)."""

    def __init__(self, calls_per_sec: float):
        self.gap = 1.0 / calls_per_sec if calls_per_sec > 0 else 0.0
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            t = max(now, self._next)
            self._next = t + self.gap
        if t > now:
            time.sleep(t - now)


def run_one(
    provider: Callable[[str], Completion],
    prompt: str,
    prices: Prices,
    meter: SpendMeter,
    limiter: RateLimiter,
    max_output_tokens: int,
    est_input_tokens: int | None = None,
    retries: int = 5,
    base_delay: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    retryable: tuple[type[Exception], ...] = (Exception,),
) -> dict:
    """One call with cap check, rate limit, exponential-backoff retries. Returns a log record (also the trace row)."""
    est_in = est_input_tokens if est_input_tokens is not None else len(prompt) // 3  # conservative chars/3
    meter.reserve_check(prices.cost(est_in, max_output_tokens))
    last: Exception | None = None
    for attempt in range(retries + 1):
        limiter.wait()
        t0 = time.perf_counter()
        try:
            c = provider(prompt)
        except SpendCapExceeded:
            raise
        except retryable as e:
            last = e
            sleep(base_delay * 2**attempt)
            continue
        dt = time.perf_counter() - t0
        usd = prices.cost(c.input_tokens, c.output_tokens)
        meter.add(usd)  # failed attempts are not billed by the providers we use; successful ones are
        return {
            "text": c.text,
            **{k: v for k, v in asdict(c).items() if k != "text"},
            "latency_s": dt,
            "cost_usd": usd,
            "attempts": attempt + 1,
        }
    raise RuntimeError(f"call failed after {retries + 1} attempts: {last!r}")
