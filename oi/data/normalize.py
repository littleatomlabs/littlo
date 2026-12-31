"""normalize.py — value normalisation used ONLY by graders (never changes training targets).

Why: CORD values are raw OCR strings ("Rp 10.000", "1,000", "2 x"). A grader that compares raw strings punishes
harmless differences (spacing, currency symbol, thousands separator) and hides real errors. Rules are deliberately few
and documented so every ledger row can name the version used.  NORMALIZE_VERSION is recorded in run manifests.
"""

from __future__ import annotations

import re

NORMALIZE_VERSION = "norm_v1"

_WS = re.compile(r"\s+")
_NUM_CHARS = re.compile(r"[^\d.,\-]")


def norm_text(s: object) -> str:
    """Collapse whitespace, strip ends, NFKC-free (kept simple on purpose). Case is preserved: case errors are errors."""
    return _WS.sub(" ", str(s)).strip()


def parse_number(s: object) -> float | None:
    """Parse a money/quantity string to float, or None if it holds no number.

    Separator rule (documented heuristic): with both ',' and '.', the LAST one is the decimal point.
    With a single kind of separator: if it appears once and is followed by exactly 3 digits it is a thousands
    separator ("1,000" -> 1000, "10.000" -> 10000); otherwise it is a decimal point ("1,5" -> 1.5, "12.50" -> 12.5);
    repeated single separator = thousands ("1.234.567"). Currency symbols/letters are dropped.
    """
    t = _NUM_CHARS.sub("", str(s)).strip(".,-")
    if not re.search(r"\d", t):
        return None
    neg = str(s).strip().startswith("-") or str(s).strip().startswith("(")
    t = t.replace("-", "")
    if "," in t and "." in t:
        dec = "," if t.rfind(",") > t.rfind(".") else "."
        thou = "." if dec == "," else ","
        t = t.replace(thou, "").replace(dec, ".")
    else:
        for sep in (",", "."):
            if sep in t:
                parts = t.split(sep)
                if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
                    t = "".join(parts)
                else:
                    t = ".".join(parts)
                break
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def norm_value(s: object) -> str:
    """Canonical string for comparison: numbers -> canonical number text, else normalised text.

    A value is treated as numeric only if, after removing currency/space characters, it is purely numeric — so
    "Nasi Goreng 2" stays text while "Rp 10.000" and "10,000" both become "10000".
    """
    raw = norm_text(s)
    stripped = re.sub(r"(?i)\b(rp|idr|usd|sgd|myr|\$|€|£)\b\.?|[$€£]", "", raw).strip()
    if stripped and re.fullmatch(r"[-(]?\s*[\d.,]+\s*\)?", stripped):
        v = parse_number(stripped)
        if v is not None:
            return f"{v:.2f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))
    return raw
