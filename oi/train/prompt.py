"""prompt.py — the ONE training/inference prompt for the specialised models (E02 onward).

Why a fixed, short instruction: SFT teaches the output schema, so the prompt need not carry few-shot examples (cheaper
at inference, which is part of the "own a specialised model" claim). Why compact JSON as the target: fewer output tokens
= lower $/1k docs and latency; metrics parse JSON so whitespace is irrelevant. The target is the CORD `gt_parse` dict
exactly as loaded (no normalisation): the model must learn the dataset's own conventions, graders normalise (norm_v1).
Pure functions only, so they are unit-tested on a laptop without torch.
"""

from __future__ import annotations

import json

INSTRUCTION = (
    "Parse this receipt (OCR text, one line per row) into JSON with keys such as menu, sub_total, total. "
    "Output only the JSON."
)


def build_user_message(text: str) -> str:
    return f"{INSTRUCTION}\n\n{text}"


def target_text(target: dict) -> str:
    """Compact, deterministic serialisation of the gold parse (key order as in the dataset)."""
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"))
