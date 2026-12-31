"""prompt_fatura.py — the ONE training/inference prompt for FATURA2 specialised models (E19).

Same pattern as oi.train.prompt_docile (docile_prompt_v1), for E19: a short fixed instruction with
no field list and no examples, because SFT teaches the output schema and a field list would add tokens (= $/1k docs) to
every document at serving time. The frontier arms get the field list with definitions instead; that
difference is stated in every E19 report. The target is the loader's dict exactly: the shared E19 schema
{"fields": {name: [values]}} in oi.data.fatura.FIELDS order, serialised compactly like E12's targets.
Versioned by PROMPT_VERSION: every manifest records it; a wording change is a new version, never an edit.
"""

from __future__ import annotations

from oi.train.prompt import (
    target_text,
)  # same compact serialisation as CORD/DocILE (separators without spaces)

PROMPT_VERSION = "fatura_prompt_v1"

INSTRUCTION = (
    "Extract the header fields of this invoice (text of the page). "
    'Output only JSON: {"fields": {field: [values]}}.'
)


def build_user_message(text: str) -> str:
    return f"{INSTRUCTION}\n\n{text}"


__all__ = ["INSTRUCTION", "PROMPT_VERSION", "build_user_message", "target_text"]
