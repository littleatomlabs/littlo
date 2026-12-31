"""normalize_docile.py — value normaliser for DocILE graders (norm_docile_v1).

Used ONLY by graders and by data statistics (de-dup, copy ceiling); targets are never normalised (oi.data.docile).
Versioned like every metric: a behaviour change is a new version (norm_docile_v2) next to v1,
never an edit of v1, and every ledger row names the version it used.

Why each rule (all checked against DocILE annotated-trainval in E10):
1. Unicode NFKC: OCR and annotators mix compatibility forms (full-width digits, ligatures, non-breaking spaces).
2. Whitespace collapse: annotator text keeps the document's line breaks (some values contain "\n").
3. No spaces next to punctuation (made-up examples): annotators wrote "01 . 000" and "SPRINGFIELD , IL"; OCR and models write
   "01.000" and "SPRINGFIELD, IL". Spacing around punctuation carries no meaning in these fields.
4. Leading/trailing ".,:;" dropped: "98-7654321." vs "98-7654321" is the same tax ID.
5. Numeric fields (NUMERIC_FIELDS) are compared as numbers when the value is purely numeric after removing currency
   marks: "$ 12,340", "12,340.00" and "12340" all become "12340"; "01 . 000" becomes "1"; "(12.50)" and "12.50-"
   become "-12.5"; "10 %" becomes "10" for rate fields. Separator rule (DocILE is mostly US documents):
   with both "," and ".", the LAST one is the decimal point; a single "," followed by exactly 3 digits is a thousands
   separator, otherwise a decimal comma; "." alone is a decimal point unless it repeats ("1.234.567").
   Known ambiguity, accepted: a European "1.000" (one thousand) reads as 1. Both sides go through the same rule, so
   this only matters when gold and prediction write the same number in different conventions.
6. Case is KEPT (as in Phase 1 norm_v1: a case error is an error). Dates are NOT canonicalised: values are what the
   document prints, and the model is asked to copy them. Both are open questions.
"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation

NORMALIZE_VERSION = "norm_docile_v1"

NUMERIC_FIELDS = frozenset(
    {
        "amount_total_net",
        "amount_total_tax",
        "amount_total_gross",
        "amount_due",
        "amount_paid",
        "tax_detail_rate",
        "tax_detail_net",
        "tax_detail_tax",
        "tax_detail_gross",
        "line_item_quantity",
        "line_item_unit_price_net",
        "line_item_unit_price_gross",
        "line_item_discount_rate",
        "line_item_discount_amount",
        "line_item_tax_rate",
        "line_item_tax",
        "line_item_amount_net",
        "line_item_amount_gross",
    }
)

_WS = re.compile(r"\s+")
_PUNCT = r"[.,:;/\-()#%$€£]"
_SPACE_BEFORE = re.compile(r"\s+(?=" + _PUNCT + ")")
_SPACE_AFTER = re.compile(r"(?<=" + _PUNCT + r")\s+")
# currency marks and codes that may surround an amount; matched case-insensitively as whole tokens
_CURRENCY = re.compile(
    r"(?i)(?:\b(?:usd|eur|gbp|chf|cad|aud|czk|jpy|inr|sek|nok|dkk|pln|us\$|dollars?)\b|[$€£¥]|\bus\b)"
)
_NUMERIC = re.compile(r"[-+]?\(?[-+]?[\d.,]*\d[\d.,]*\)?-?")


def norm_text(s: object) -> str:
    """Rules 1–4: NFKC, whitespace collapse, no spaces next to punctuation, strip edge '.,:;' and spaces."""
    t = unicodedata.normalize("NFKC", str(s))
    t = _WS.sub(" ", t).strip()
    t = _SPACE_BEFORE.sub("", t)
    t = _SPACE_AFTER.sub("", t)
    return t.strip(" .,:;")


def parse_amount(s: object) -> Decimal | None:
    """Rule 5: the number in a purely numeric money/quantity/rate string, or None if it is not purely numeric."""
    t = unicodedata.normalize("NFKC", str(s))
    t = _CURRENCY.sub("", t)
    t = t.replace("%", "")
    t = _WS.sub("", t)
    if t.upper().endswith("CR"):  # credit marker, as on some statements
        t = "-" + t[:-2]
    if not t or not _NUMERIC.fullmatch(t):
        return None
    neg = t.startswith("-") or t.endswith("-") or (t.startswith("(") and t.endswith(")"))
    t = t.strip("+-()")
    t = t.rstrip(".,")  # "12,340." -> "12,340"
    if "," in t and "." in t:
        dec = "," if t.rfind(",") > t.rfind(".") else "."
        t = t.replace("." if dec == "," else ",", "").replace(dec, ".")
    elif "," in t:
        parts = t.split(",")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
            t = "".join(parts)
        else:
            t = ".".join(parts)
    elif t.count(".") > 1:
        t = t.replace(".", "")
    try:
        v = Decimal(t)
    except InvalidOperation:
        return None
    return -v if neg else v


def canon_number(v: Decimal) -> str:
    """Shortest plain decimal text: 1000, 12.5, -3 (no exponent, no trailing zeros)."""
    if v == 0:
        return "0"
    return format(v.normalize(), "f")


def norm_value(fieldtype: str, s: object) -> str:
    """Canonical comparison string for a value of `fieldtype` (norm_docile_v1). Empty string means 'no value'."""
    if fieldtype in NUMERIC_FIELDS:
        v = parse_amount(s)
        if v is not None:
            return canon_number(v)
    return norm_text(s)
