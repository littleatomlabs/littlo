"""docile.py — DocILE loader for Phase 2 (OCR text in -> JSON of KILE fields + line items out).

Source: DocILE `annotated-trainval` (rossumai/docile; paper arXiv:2302.05658), 5,680 docs, downloaded with the lead's
access token into `data/docile/` (never committed; the data terms say research use and no redistribution). Only
annotations/ and ocr/ are read (DocTR OCR is shipped with the dataset), never the PDFs: this task is text-only.
`verify_files()` pins the exact files by a content hash (DOCILE_CONTENT_SHA256) so a re-download can be checked.

Split (why): DocILE's own test labels are withheld and its val split shares layouts with train (only 60 of its 204
val clusters are unseen), so neither gives a clean held-out-layout dev/test. We re-split trainval BY CLUSTER
(`metadata.cluster_id`, DocILE's layout clusters): whole clusters go to exactly one of train/dev/test (seed 0, about
80/10/10 by documents), so tuning never sees a test layout. The result (train 4,504 / dev 586 / test 590 docs) is
frozen as doc IDs in `splits/docile_cluster_v1.json` (IDs only, no data); `load_split` reads that file, so the split
can never drift if this code changes. Test is touched once per final model (the project's test-split rule).

Input text (why rows): DocTR's native block order often puts each table column in its own block (header words far
from their rows), which breaks line items. `render_text(order="rows")` (the default) regroups DocTR *lines* into
visual rows by vertical centre and sorts each row left to right; row segments are joined with a TAB so column gaps
stay visible. `order="native"` keeps DocTR's order for comparison. Pages after the first start with "--- page N ---".

Target (why this shape):
  {"kile": {fieldtype: [value, ...]}, "line_items": [{fieldtype: value, ...}, ...]}
* KILE: one fieldtype can be annotated several times in a document (vendor_name in ~1.7k docs: header + footer, or two
  spellings). A text-only model cannot tell instances apart by position, so each fieldtype holds the DISTINCT values
  (after whitespace collapse) in reading order (page, top, left). Fieldtypes appear in KILE_FIELDS order.
* Line items: in DocILE's line_item_id order; one fieldtype annotated several times inside one item (a description
  split over lines, two date columns) is joined in reading order with a single space. Fields in LIR_FIELDS order.
* Values are the annotators' text with whitespace collapsed to one space (newlines in addresses become spaces).
  No other change: graders normalise (oi.data.normalize_docile), targets do not.
Annotators sometimes corrected OCR errors, so about 1 in 5 gold values is not a verbatim copy of the OCR words in its
box, which caps an exact-copy score (E10 measured the ceiling per split).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SPLIT_VERSION = "docile_cluster_v1"
SPLIT_FILE = Path(__file__).parent / "splits" / f"{SPLIT_VERSION}.json"
INPUT_VERSION = "docile_input_v1"  # rows, chosen in E11: render_text order="rows" is loader input v1
EXPECTED_SIZES = {"train": 4504, "dev": 586, "test": 590}
# De-dup sensitivity set (E10): dev/test docs whose invoice is also in train (DocILE files some invoices under several
# clusters). Reported as a second column only; the official split is unchanged. Rule in the file.
DEDUP_FILE = Path(__file__).parent / "splits" / f"{SPLIT_VERSION}_dedup.json"
EXPECTED_DEDUP = {"dev": 6, "test": 7}
# sha256 over sorted "relative/path sha256(file)" lines of trainval.json + annotations/*.json + ocr/*.json, computed
# 2026-12-02 on the lead's download (annotated-trainval.zip, 1,140,247,430 bytes). See verify_files().
DOCILE_CONTENT_SHA256 = "df33c750f2e6503bf7465180d7561913be9650d07a9b30652648e1542bc9affc"

# The 36 KILE fieldtypes seen in annotated-trainval (E06), grouped: document, amounts, tax, parties, payment.
KILE_FIELDS: tuple[str, ...] = (
    "document_id",
    "order_id",
    "customer_order_id",
    "vendor_order_id",
    "date_issue",
    "date_due",
    "payment_terms",
    "currency_code_amount_due",
    "amount_total_net",
    "amount_total_tax",
    "amount_total_gross",
    "amount_due",
    "amount_paid",
    "tax_detail_rate",
    "tax_detail_net",
    "tax_detail_tax",
    "tax_detail_gross",
    "vendor_name",
    "vendor_address",
    "vendor_email",
    "vendor_tax_id",
    "vendor_registration_id",
    "customer_id",
    "customer_billing_name",
    "customer_billing_address",
    "customer_delivery_name",
    "customer_delivery_address",
    "customer_other_name",
    "customer_other_address",
    "customer_tax_id",
    "customer_registration_id",
    "payment_reference",
    "account_num",
    "bank_num",
    "iban",
    "bic",
)
# The 19 line-item (LIR) fieldtypes seen in annotated-trainval.
LIR_FIELDS: tuple[str, ...] = (
    "line_item_position",
    "line_item_code",
    "line_item_hts_number",
    "line_item_description",
    "line_item_date",
    "line_item_person_name",
    "line_item_order_id",
    "line_item_quantity",
    "line_item_units_of_measure",
    "line_item_weight",
    "line_item_unit_price_net",
    "line_item_unit_price_gross",
    "line_item_discount_rate",
    "line_item_discount_amount",
    "line_item_tax_rate",
    "line_item_tax",
    "line_item_amount_net",
    "line_item_amount_gross",
    "line_item_currency",
)
_KILE_ORDER = {f: i for i, f in enumerate(KILE_FIELDS)}
_LIR_ORDER = {f: i for i, f in enumerate(LIR_FIELDS)}
_WS = re.compile(r"\s+")


def data_dir() -> Path:
    """<project>/data/docile: walk up to the folder holding
    CLAUDE.md (a marker file of the authors' private project folder; absent in a public clone) (works from code/ and worktrees/code-<id>/);
    override with OI_DATA_DIR (the parent of docile/), which is what cloud instances use (same rule as oi.data.cord)."""
    base = os.environ.get("OI_DATA_DIR")
    if base:
        return Path(base) / "docile"
    for p in Path(__file__).resolve().parents:
        if (p / "CLAUDE.md").exists():
            return p / "data" / "docile"
    raise FileNotFoundError("no data folder found: set OI_DATA_DIR (REPRODUCE-FATURA2 §1)")


def ws(s: object) -> str:
    """Collapse all whitespace (incl. newlines) to one space and strip. The only change made to target values."""
    return _WS.sub(" ", str(s)).strip()


# ---------------------------------------------------------------------------------------------------------- split


def cluster_split(doc_clusters: dict[str, int], seed: int = 0, frac=(0.8, 0.1, 0.1)) -> dict[int, str]:
    """cluster_id -> 'train'|'dev'|'test'. Greedy fill in a seeded random cluster order, targeting doc-count fractions.

    Unchanged from the E06 prototype so it reproduces the frozen split.
    """
    size: dict[int, int] = defaultdict(int)
    for c in doc_clusters.values():
        size[c] += 1
    total = sum(size.values())
    quota = {"train": frac[0] * total, "dev": frac[1] * total, "test": frac[2] * total}
    got = {k: 0 for k in quota}
    order = sorted(size)
    random.Random(seed).shuffle(order)
    out = {}
    for c in order:
        # the split with the largest remaining quota fraction; keeps big clusters from overfilling one split
        k = max(quota, key=lambda s: (quota[s] - got[s]) / quota[s])
        out[c] = k
        got[k] += size[c]
    return out


def build_split(ddir: Path | None = None) -> dict[str, Any]:
    """Recompute the cluster split from the raw files (used once to freeze SPLIT_FILE, and by tests to re-check it)."""
    ddir = ddir or data_dir()
    ids = json.loads((ddir / "trainval.json").read_text())
    clusters = {i: _read(ddir / "annotations" / f"{i}.json")["metadata"]["cluster_id"] for i in ids}
    assign = cluster_split(clusters)
    out: dict[str, Any] = {
        "version": SPLIT_VERSION,
        "method": "oi.data.docile.cluster_split(seed=0, frac=(0.8, 0.1, 0.1)) over metadata.cluster_id of trainval.json",
        "source": "DocILE annotated-trainval (train.json 5,180 + val.json 500 = 5,680 docs)",
    }
    for s in ("train", "dev", "test"):
        out[s] = sorted(i for i in ids if assign[clusters[i]] == s)
    out["counts"] = {s: len(out[s]) for s in ("train", "dev", "test")}
    out["layouts"] = {s: len({clusters[i] for i in out[s]}) for s in ("train", "dev", "test")}
    return out


def split_ids(split: str) -> list[str]:
    """Frozen doc IDs of one split, read from the committed split file (never recomputed)."""
    spec = json.loads(SPLIT_FILE.read_text())
    if split not in EXPECTED_SIZES:
        raise ValueError(f"split must be one of {sorted(EXPECTED_SIZES)}")
    ids = spec[split]
    if len(ids) != EXPECTED_SIZES[split]:
        raise ValueError(f"{SPLIT_FILE.name}: {split} has {len(ids)} ids, expected {EXPECTED_SIZES[split]}")
    return ids


def dedup_ids(split: str) -> list[str]:
    """Doc IDs of `split` ('dev' | 'test') in the de-dup sensitivity set (drop them for the de-dup column)."""
    spec = json.loads(DEDUP_FILE.read_text())
    ids = spec[split]
    if len(ids) != EXPECTED_DEDUP[split]:
        raise ValueError(f"{DEDUP_FILE.name}: {split} has {len(ids)} ids, expected {EXPECTED_DEDUP[split]}")
    return ids


def split_layouts(split: str, ddir: Path | None = None) -> dict[str, int]:
    """doc_id -> layout ID (DocILE metadata.cluster_id) for one split. Reads annotation metadata only (no OCR), so it is
    fast. For the second CI column (bootstrap over layouts): group per-doc tp/fp/fn by this ID and resample
    layouts. Why not in the git split file: cluster IDs are DocILE annotation metadata, and git holds only split IDs and
    counts; every machine that scores has the data anyway. `Example.layout` carries the same ID."""
    ddir = ddir or data_dir()
    return {i: _read(ddir / "annotations" / f"{i}.json")["metadata"]["cluster_id"] for i in split_ids(split)}


# ---------------------------------------------------------------------------------------------------------- input


def _box(w: dict) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) of a DocTR word; snapped_geometry is the box DocILE aligns annotations to, when present."""
    (x0, y0), (x1, y1) = w.get("snapped_geometry") or w["geometry"]
    return x0, y0, x1, y1


def page_lines(page: dict) -> list[dict]:
    """DocTR lines of one page as {text, x0, y0, x1, y1}; empty lines dropped. A DocTR line is the unit we keep whole."""
    out = []
    for b in page["blocks"]:
        for ln in b["lines"]:
            words = [w for w in ln["words"] if str(w.get("value", "")).strip()]
            if not words:
                continue
            boxes = [_box(w) for w in words]
            out.append(
                {
                    "text": " ".join(str(w["value"]).strip() for w in words),
                    "x0": min(b[0] for b in boxes),
                    "y0": min(b[1] for b in boxes),
                    "x1": max(b[2] for b in boxes),
                    "y1": max(b[3] for b in boxes),
                }
            )
    return out


def group_rows(lines: list[dict]) -> list[list[dict]]:
    """Group lines into visual rows, top to bottom, each row left to right.

    A line joins the current row if its vertical centre is within 0.5 x the page's median line height of the row's
    running mean centre (the same rule as oi.data.cord.words_to_lines, at line level). Why 0.5: half a line height
    separates neighbouring text rows while tolerating the slight skew of scanned pages.
    """
    if not lines:
        return []
    med_h = statistics.median(max(ln["y1"] - ln["y0"], 1e-6) for ln in lines)
    rows: list[list[dict]] = []
    centres: list[float] = []
    for ln in sorted(lines, key=lambda d: ((d["y0"] + d["y1"]) / 2, d["x0"])):
        c = (ln["y0"] + ln["y1"]) / 2
        if rows and abs(c - centres[-1]) <= 0.5 * med_h:
            rows[-1].append(ln)
            n = len(rows[-1])
            centres[-1] += (c - centres[-1]) / n
        else:
            rows.append([ln])
            centres.append(c)
    return [sorted(r, key=lambda d: d["x0"]) for r in rows]


def render_text(ocr: dict, order: str = "rows") -> str:
    """Model input text from DocTR OCR. order='rows' (default, see module doc) or 'native' (DocTR line order)."""
    parts = []
    for n, page in enumerate(sorted(ocr["pages"], key=lambda p: p["page_idx"])):
        if n > 0:
            parts.append(f"--- page {n + 1} ---")
        lines = page_lines(page)
        if order == "rows":
            parts.extend("\t".join(ln["text"] for ln in row) for row in group_rows(lines))
        elif order == "native":
            parts.extend(ln["text"] for ln in lines)
        else:
            raise ValueError("order must be 'rows' or 'native'")
    return "\n".join(parts)


# --------------------------------------------------------------------------------------------------------- target


def _pos(f: dict) -> tuple[int, float, float]:
    b = f.get("bbox") or [0.0, 0.0, 0.0, 0.0]
    return (f.get("page", 0), b[1], b[0])


def to_target(ann: dict) -> dict[str, Any]:
    """Annotation JSON -> {"kile": {...}, "line_items": [...]} as described in the module doc."""
    kile: dict[str, list[str]] = {}
    for f in sorted(ann.get("field_extractions", []), key=_pos):
        t = ws(f.get("text") or "")
        if not t:
            continue
        vals = kile.setdefault(f["fieldtype"], [])
        if t not in vals:
            vals.append(t)
    kile = {k: kile[k] for k in sorted(kile, key=lambda k: (_KILE_ORDER.get(k, len(_KILE_ORDER)), k))}

    parts: dict[int, dict[str, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    for f in ann.get("line_item_extractions", []):
        t = ws(f.get("text") or "")
        if t:
            parts[f["line_item_id"]][f["fieldtype"]].append((_pos(f), t))
    items = []
    for lid in sorted(parts):
        d = parts[lid]
        keys = sorted(d, key=lambda k: (_LIR_ORDER.get(k, len(_LIR_ORDER)), k))
        items.append({k: " ".join(t for _, t in sorted(d[k], key=lambda x: x[0])) for k in keys})
    return {"kile": kile, "line_items": items}


# --------------------------------------------------------------------------------------------------------- loading


@dataclass
class Example:
    doc_id: str
    split: str
    layout: int  # DocILE metadata.cluster_id
    text: str  # rendered OCR (render_text)
    target: dict[str, Any]  # to_target
    meta: dict[str, Any] = field(
        default_factory=dict
    )  # document_type, page_count, source, currency, n_line_items


def _read(p: Path) -> dict:
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def load_doc(doc_id: str, split: str = "", ddir: Path | None = None, order: str = "rows") -> Example:
    ddir = ddir or data_dir()
    ann = _read(ddir / "annotations" / f"{doc_id}.json")
    ocr = _read(ddir / "ocr" / f"{doc_id}.json")
    md = ann["metadata"]
    target = to_target(ann)
    meta = {
        "document_type": md.get("document_type"),
        "page_count": md.get("page_count"),
        "source": md.get("source"),
        "currency": md.get("currency"),
        "n_line_items": len(target["line_items"]),
    }
    return Example(doc_id, split, md["cluster_id"], render_text(ocr, order), target, meta)


def iter_split(split: str, ddir: Path | None = None, order: str = "rows") -> Iterator[Example]:
    for i in split_ids(split):
        yield load_doc(i, split, ddir, order)


def load_split(split: str, ddir: Path | None = None, order: str = "rows") -> list[Example]:
    """All examples of 'train' | 'dev' | 'test' from the frozen split file. Test: once per final model."""
    return list(iter_split(split, ddir, order))


# ---------------------------------------------------------------------------------------------------------- pinning


def content_sha256(ddir: Path | None = None) -> str:
    """Hash of the files this loader reads (see DOCILE_CONTENT_SHA256)."""
    ddir = ddir or data_dir()
    files = (
        [ddir / "trainval.json"]
        + sorted((ddir / "annotations").glob("*.json"))
        + sorted((ddir / "ocr").glob("*.json"))
    )
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.relative_to(ddir).as_posix()} {hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def verify_files(ddir: Path | None = None) -> None:
    got = content_sha256(ddir)
    if got != DOCILE_CONTENT_SHA256:
        raise ValueError(f"DocILE files differ from the pinned download: {got} != {DOCILE_CONTENT_SHA256}")


def main(argv: list[str]) -> None:
    """python -m oi.data.docile verify | hash | freeze-split | check-split"""
    cmd = argv[0] if argv else ""
    if cmd == "verify":
        verify_files()
        print("ok: DocILE files match", DOCILE_CONTENT_SHA256)
    elif cmd == "hash":
        print(content_sha256())
    elif cmd == "freeze-split":
        if SPLIT_FILE.exists():
            raise SystemExit(
                f"{SPLIT_FILE} exists; the split is frozen (delete it only with the lead's approval)"
            )
        spec = build_split()
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_FILE.write_text(json.dumps(spec, indent=0) + "\n")
        print("wrote", SPLIT_FILE, spec["counts"], spec["layouts"])
    elif cmd == "check-split":
        spec, frozen = build_split(), json.loads(SPLIT_FILE.read_text())
        same = all(spec[s] == frozen[s] for s in ("train", "dev", "test"))
        print("recomputed split == frozen file:", same, spec["counts"], spec["layouts"])
        if not same:
            raise SystemExit(1)
    else:
        raise SystemExit(main.__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
