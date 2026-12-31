"""prompt_docile.py — the ONE training/inference prompt for DocILE specialised models (E12 onward).

Why a short fixed instruction (same reasoning as oi.train.prompt for CORD): SFT teaches the output schema, so the prompt
carries no field list and no examples. A field list (55 fieldtypes) would add ~300 tokens to every document at serving
time, which costs $/1k docs (P2-G1) and buys nothing once the adapter has learned the schema.
Why order-neutral wording: E11 decides between visual rows and DocTR native order; the instruction must not
describe a layout the input may not have.
Why compact JSON targets: fewer output tokens (DocILE targets reach ~4k tokens), and graders parse JSON anyway.
The target is the loader's dict exactly (oi.data.docile.to_target: KILE distinct values + line items); graders
normalise (norm_docile_v1), targets never do.
Versioned by PROMPT_VERSION: every manifest records it; a wording change is a new version, never an edit.
"""

from __future__ import annotations

from oi.train.prompt import target_text  # same compact serialisation as CORD (separators without spaces)

PROMPT_VERSION = "docile_prompt_v1"

INSTRUCTION = (
    "Extract the key fields and the line items of this business document (OCR text). "
    'Output only JSON: {"kile": {field: [values]}, "line_items": [{field: value}]}.'
)


def build_user_message(text: str) -> str:
    return f"{INSTRUCTION}\n\n{text}"


__all__ = ["INSTRUCTION", "PROMPT_VERSION", "build_user_message", "target_text"]
