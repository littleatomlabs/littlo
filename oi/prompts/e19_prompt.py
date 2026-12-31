"""e19_prompt.py — the ONE instruction for every E19 frontier arm on FATURA2.

Why one prompt: E19 compares models, not prompt engineering. Every frontier arm (Claude Sonnet 5.5, Gemini 4 Hydrogen,
Gemini 4 Argon) sees the byte-identical instruction; only the transport differs. It follows E11's structure
(oi.prompts.e11_prompt, v2: explicit top-level shape, field list, copy-as-printed rule) adapted to FATURA2:
- output = the shared E19 schema {"fields": {field: [values]}} with the 20 fields of oi.data.fatura.FIELDS in that order
  (fixed 2026-12-11; scorer oi.eval.fatura_metrics.f1_fatura_v1 reads exactly this);
- short neutral definitions per field (the fine-tuned models' fatura_prompt_v1 has no field list because the adapter learned the
  schema; a prompted model needs the names. This difference is stated in every report);
- "without its printed label": FATURA2 gold values have printed labels stripped (oi.data.fatura.strip_label); a 0-shot
  model cannot know that otherwise. An earlier lesson: train shots carry the remaining conventions.
Shots (3-shot arms): 3 TRAIN docs from 3 different train templates, seeded (E01/E11 seed), gold labels as the assistant
turns. Rule 6: never dev/test; rule 7: gold labels are public data, not model output. FATURA2 docs are short (train input
p95 273 Qwen tokens), so no length cap is needed.
"""

from __future__ import annotations

import json
import random

from oi.data.fatura import FIELDS

PROMPT_VERSION = "e19_frontier_prompt_v1"
SHOTS_VERSION = "e19_shots_v1"
SHOT_SEED = 20261130

_GLOSS = {
    "document_id": "invoice number",
    "date_issue": "invoice date",
    "date_due": "due date",
    "po_number": "purchase order number",
    "amount_subtotal": "subtotal before tax",
    "amount_discount": "discount amount",
    "amount_tax": "tax amount",
    "gst": "GST amount(s)",
    "amount_total": "total amount",
    "amount_due": "amount due / balance due",
    "buyer": "buyer block (name, address, contact as printed)",
    "bill_to": "bill-to block",
    "ship_to": "ship-to block",
    "seller_name": "seller (vendor) name",
    "seller_address": "seller address",
    "seller_email": "seller email",
    "seller_site": "seller website",
    "gstin": "GSTIN number (unspecified party)",
    "gstin_seller": "seller GSTIN",
    "gstin_buyer": "buyer GSTIN",
}
assert tuple(_GLOSS) == FIELDS, "gloss order must equal oi.data.fatura.FIELDS"

INSTRUCTION = (
    "You extract structured data from the text of an invoice.\n"
    "The input is the invoice's text. Text segments on the same visual row are separated by TAB characters.\n"
    "Reply with ONE JSON object and nothing else (no prose, no code fence), in this shape:\n"
    '{"fields": {"<field>": ["<value>", ...], ...}}\n\n'
    "Rules:\n"
    "- Use only the field names listed below, in this order. Include a field only if it is printed on the invoice.\n"
    "- Each field holds a list of the distinct values printed for it (usually one).\n"
    "- Copy each value exactly as printed, but without its printed label (for example the value of "
    '"Due Date: 01-Mar-2020" is "01-Mar-2020"). Do not compute, convert or correct values.\n'
    "- All values are strings.\n\n"
    "Fields:\n" + "\n".join(f"- {f} ({g})" for f, g in _GLOSS.items())
)


def dumps(target: dict) -> str:
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"))


def select_shots(train: list, k: int, seed: int = SHOT_SEED) -> list:
    """k TRAIN examples (oi.data.fatura.FaturaExample) from k different train templates, seeded. k=0 -> [].
    Rule: rng = Random(seed); templates = rng.sample(sorted train templates, k); per template rng.choice(sorted doc_ids)."""
    if k == 0:
        return []
    if any(getattr(e, "split", "train") != "train" for e in train):
        raise ValueError("shots must come from the train split")
    by_t: dict[str, list] = {}
    for e in train:
        by_t.setdefault(e.layout, []).append(e)
    rng = random.Random(seed)
    templates = rng.sample(sorted(by_t), k)
    out = []
    for t in templates:
        docs = sorted(by_t[t], key=lambda e: e.doc_id)
        out.append(rng.choice(docs))
    return out


def build_messages(text: str, shots: list = ()) -> tuple[str, list[dict]]:
    """(system instruction, chat messages): shots as user/assistant turns (compact gold JSON); last user turn = doc."""
    msgs: list[dict] = []
    for s in shots:
        msgs += [{"role": "user", "content": s.text}, {"role": "assistant", "content": dumps(s.target)}]
    msgs.append({"role": "user", "content": text})
    return INSTRUCTION, msgs


def est_prefix_tokens(shots: list = ()) -> int:
    """Conservative (chars/3) token estimate of instruction + shots, for the spend meter's worst case only."""
    return (len(INSTRUCTION) + sum(len(s.text) + len(dumps(s.target)) for s in shots)) // 3
