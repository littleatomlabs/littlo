"""normalize_fatura.py — value normaliser for FATURA2 graders (norm_fatura_v1).

Graders and statistics only; targets are never normalised (oi.data.fatura). Versioned like every metric: a behaviour change is norm_fatura_v2 beside this one.

norm_fatura_v1 = norm_docile_v1 (oi.data.normalize_docile, reused unchanged) with three FATURA-specific rules:
1. ':' becomes a space BEFORE the docile rules. Why: FATURA2's own word stream (the model input) has no colons
   ("Tel +(352)259-8443", "Site http //smith.org/") while the official field text has them ("Tel:+(352)259-8443").
   A colon carries no value in these fields, so the grader must not reward or punish it.
2. Numeric fields are this dataset's amounts (NUMERIC_FIELDS): "725.30 EUR" = "725.3" = "$725.30". IDs (document_id,
   po_number, gstin*) stay text, so leading zeros count ("01" != "1").
3. amount_discount compares the absolute amount: the page prints it as "(-) 13.42"; the target holds "13.42" and a
   model may write "-13.42" or "(-) 13.42". The sign is fixed by the field's meaning, not by the value.
Case is kept and dates are compared as printed, as in norm_docile_v1.
Consequence of rule 2: the currency mark is NOT scored on FATURA2 ("441.14 EUR" = "441.14 USD" = "441.14"); DocILE
scores currency as its own field (currency_code_amount_due).
"""

from __future__ import annotations

from oi.data.normalize_docile import canon_number, norm_text, parse_amount

NORMALIZE_VERSION = "norm_fatura_v1"

NUMERIC_FIELDS = frozenset(
    {"amount_subtotal", "amount_discount", "amount_tax", "gst", "amount_total", "amount_due"}
)
ABS_FIELDS = frozenset({"amount_discount"})


def norm_value(field: str, s: object) -> str:
    """Canonical comparison string for a value of `field` (norm_fatura_v1). Empty string means 'no value'."""
    t = str(s).replace(":", " ")
    if field in NUMERIC_FIELDS:
        v = parse_amount(t.replace("(-)", "-"))
        if v is not None:
            return canon_number(abs(v) if field in ABS_FIELDS else v)
    return norm_text(t)
