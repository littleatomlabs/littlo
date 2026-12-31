"""fatura.py — FATURA2 loader. E19 uses the OFFICIAL loader below; the HF functions further
down are the E06 prototype, kept unchanged for reference (legacy, not used by E19).

## Official loader (E19; 2026-12-11) — `load_split("train"|"dev"|"test")`
Source: the official FATURA2 release, Zenodo record 10371464 (`FATURA2.zip`, 690,717,658 bytes, CC-BY-4.0), extracted in
`data/fatura/zenodo/extracted/invoices_dataset_final/` (never in git). Two annotation folders are read:
- `Annotations/layoutlm_HF_format/<Template>_<Instance>_hugg_<split>.json`: the page's words, block boxes and coarse tags.
  The `_hugg_<split>` suffix is the AUTHORS' split: 36 / 7 / 7 templates (7,200 / 1,400 / 1,400 docs), template-disjoint.
- `Annotations/Original_Format/<Template>_<Instance>.json`: one named key per field (35 keys) with its printed text.

Split (why): we use the authors' own template-disjoint split (`splits/fatura_official_v1.json`, doc IDs only). It holds
out whole templates (layouts) in dev and test, which is the Phase 2/3 question, and it is the split anyone else using the
official files gets, so numbers are comparable. Its test templates equal the HF test set and E06's proposal; only the 7
dev templates differ from E06's seeded proposal (data/fatura/split_proposal.json, superseded). Test: once per final model.

Input (why): the layoutlm word stream is the only text with positions that covers every labelled field (the Original
`OTHER` text omits the seller name and site). Words that share a block box and tag form a block; blocks are rendered as
visual rows (top-to-bottom, left-to-right, TAB between blocks in a row), like oi.data.docile. The `table` and `logo`
placeholder tokens are dropped (the table's cell text is not in this stream). Known property of the source: colons are
not in the word stream ("Date 03-Jan-1994"); the grader's normaliser treats ':' as a space for that reason.

Target (why): `{"fields": {field: [value]}}`, the one E19 schema shared by the fine-tuned model's target, the frontier output and the
scorer (the E19 prereg). No line items: FATURA2 has no line-item labels. FIELDS lists the 20 per-document VALUE fields (see FIELD_KEYS for the official keys behind each).
Each value is the official text with whitespace collapsed and its printed label stripped by a fixed per-field rule
(LABELS, derived from TRAIN templates only): "Invoice Date: 03-Jan-1994" -> "03-Jan-1994"; for tax, discount and GST the
value is the amount after the last colon ("TAX: VAT (3.85%): 10.26 $" -> "10.26 $"). Not included (boilerplate or
blobs, an option for the lead): TITLE, NOTE, CONDITIONS, TOTAL_WORDS, PAYMENT_DETAILS; never: TABLE, LOGO, OTHER.
Template-constant fields: the seller fields (seller_*, gstin*) are identical in all 200 docs of a template (letterhead),
so each held-out template contributes ONE distinct seller value; report them as their own slice and bootstrap by layout.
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
from pathlib import Path

import pyarrow.parquet as pq

# [UNVERIFIED] inferred from token samples; paper has 24 classes, HF merges to 13 ids (0..13, 7 never seen).
TAG_NAMES = {
    0: "seller_website",
    1: "total",
    2: "total_in_words",
    3: "date",
    4: "due_date",
    5: "buyer",
    6: "seller_name",
    8: "bill_to",
    9: "ship_to",
    10: "table",
    11: "logo",
    12: "invoice_number",
    13: "other",
}

N_DEV_LAYOUTS = 7  # same count as the HF test layouts, so dev and test have comparable size (~1400 docs)


def layout_split(layout_map: list[dict], seed: int = 0) -> dict[str, str]:
    """layout id -> 'train' | 'dev' | 'test'. Deterministic given the map and seed."""
    by_split = defaultdict(set)
    for r in layout_map:
        by_split[r["split"]].add(r["layout"])
    out = {lay: "test" for lay in sorted(by_split["test"])}
    train_layouts = sorted(by_split["train"])
    random.Random(seed).shuffle(train_layouts)
    for i, lay in enumerate(train_layouts):
        out[lay] = "dev" if i < N_DEV_LAYOUTS else "train"
    return out


def iter_docs(
    data_dir: str | Path, hf_split: str, layout_map_path: str | Path | None = None
) -> Iterator[dict]:
    """Yield dicts: key, layout, split, tokens, bboxes, tags, blocks, target (no image bytes: text-only path)."""
    data_dir = Path(data_dir)
    lm = json.load(open(layout_map_path or data_dir / "layout_map.json"))
    lay = {(r["split"], str(r["id"])): r["layout"] for r in lm}
    assign = layout_split(lm)
    pf = pq.ParquetFile(data_dir / "raw" / f"{hf_split}.parquet")
    for batch in pf.iter_batches(batch_size=256, columns=["id", "tokens", "bboxes", "ner_tags"]):
        for r in batch.to_pylist():
            layout = lay[(hf_split, str(r["id"]))]
            blocks = to_blocks(r["tokens"], r["bboxes"], r["ner_tags"])
            yield {
                "key": f"{hf_split}:{r['id']}",
                "layout": layout,
                "split": assign[layout],
                "tokens": r["tokens"],
                "bboxes": r["bboxes"],
                "tags": r["ner_tags"],
                "blocks": blocks,
                "target": to_target(blocks),
            }


def to_blocks(tokens, bboxes, tags) -> list[dict]:
    """Group consecutive tokens that share bbox+tag into a block (the annotation unit in this dataset)."""
    blocks: list[dict] = []
    for w, b, t in zip(
        tokens, bboxes, tags, strict=True
    ):  # equal lengths per HF row; a mismatch is a data error
        if blocks and blocks[-1]["bbox"] == list(b) and blocks[-1]["tag"] == t:
            blocks[-1]["words"].append(w)
        else:
            blocks.append({"bbox": list(b), "tag": t, "words": [w]})
    return blocks


def to_target(blocks) -> dict[str, list[str]]:
    """Block text per named field (tag 13 'other', 10 table, 11 logo excluded: no extractable value).
    Key words ('Date', 'Total') are still inside the text; a value-only target needs a later deterministic strip."""
    out: dict[str, list[str]] = defaultdict(list)
    for b in blocks:
        name = TAG_NAMES.get(b["tag"], f"tag_{b['tag']}")
        if name in ("other", "table", "logo"):
            continue
        out[name].append(" ".join(b["words"]))
    return dict(out)


# ======================================================================================================================
# Official loader (E19). Everything below reads the Zenodo files; nothing above is used by it.
# ======================================================================================================================

SPLIT_VERSION = "fatura_official_v1"
SPLIT_FILE = Path(__file__).parent / "splits" / f"{SPLIT_VERSION}.json"
EXPECTED_SIZES = {"train": 7200, "dev": 1400, "test": 1400}
EXPECTED_TEMPLATES = {"train": 36, "dev": 7, "test": 7}
# sha256 over sorted "relative/path sha256(file)" lines of Annotations/Original_Format/*.json and
# Annotations/layoutlm_HF_format/*.json, computed 2026-12-11 on the extracted Zenodo zip. See content_sha256().
FATURA_CONTENT_SHA256 = "d27ad89d1cfcc2954b96fa3451122be25e6097362845fbb258ce535820e2359c"

# field -> official Original_Format key(s). Order = output order. GST lines (one key per rate) merge into "gst".
FIELD_KEYS: dict[str, tuple[str, ...]] = {
    "document_id": ("NUMBER",),
    "date_issue": ("DATE",),
    "date_due": ("DUE_DATE",),
    "po_number": ("PO_NUMBER",),
    "amount_subtotal": ("SUB_TOTAL",),
    "amount_discount": ("DISCOUNT",),
    "amount_tax": ("TAX",),
    "gst": ("GST(1%)", "GST(5%)", "GST(7%)", "GST(9%)", "GST(12%)", "GST(18%)", "GST(20%)"),
    "amount_total": ("TOTAL",),
    "amount_due": ("AMOUNT_DUE",),
    "buyer": ("BUYER",),
    "bill_to": ("BILL_TO",),
    "ship_to": ("SEND_TO",),
    "seller_name": ("SELLER_NAME",),
    "seller_address": ("SELLER_ADDRESS",),
    "seller_email": ("SELLER_EMAIL",),
    "seller_site": ("SELLER_SITE",),
    "gstin": ("GSTIN",),
    "gstin_seller": ("GSTIN_SELLER",),
    "gstin_buyer": ("GSTIN_BUYER",),
}
FIELDS: tuple[str, ...] = tuple(FIELD_KEYS)
TEMPLATE_CONSTANT_FIELDS = frozenset(
    {"seller_name", "seller_address", "seller_email", "seller_site", "gstin", "gstin_seller", "gstin_buyer"}
)
EXCLUDED_KEYS = (
    "TITLE",
    "NOTE",
    "CONDITIONS",
    "TOTAL_WORDS",
    "PAYMENT_DETAILS",
    "TABLE",
    "LOGO",
    "OTHER",
    "INVOICE_INFO",
)
_KEY_TO_FIELD = {k: f for f, ks in FIELD_KEYS.items() for k in ks}
_LIST_ORDER = {f: i for i, f in enumerate(FIELDS)}

# Label rules, derived from the TRAIN templates of the official split only (E19 data); every alternative
# below matches at least one train label. (Four unsourced alternatives were removed on 2026-12-11.) A rule matches the
# printed label at the start of the text; the value is what follows. "last_colon" fields take the amount after the last
# colon. Fields without a rule are printed without a label (seller name, site).
_LABEL = {
    "document_id": r"(?:Invoice number|INVOICE ID|INVOICE #)\s*",
    "date_issue": r"(?:Invoice Date|Date)\s*:\s*",
    "date_due": r"Due Date\s*:\s*",
    "po_number": r"PO Number\s*:\s*",
    "amount_subtotal": r"SUB_TOTAL\s*:\s*",
    "amount_total": r"(?:TOTAL|BALANCE DUE|DUE_AMOUNT)\s*:\s*",
    "amount_due": r"(?:BALANCE_DUE|AMOUNT_DUE|DUE_AMOUNT)\s*:\s*",
    "buyer": r"(?:Bill to|Buyer)\s*:\s*",
    "bill_to": r"BILL_TO\s*:\s*",
    "ship_to": r"SHIP_TO\s*:\s*",
    "seller_address": r"Address\s*:\s*",
    "seller_email": r"Email\s*:\s*",
    "gstin": r"\(?GSTIN(?:/UIN| No\.| Code)?\s*:?\s*",
    "gstin_seller": r"\(?GSTIN(?:/UIN| No\.| Code)?\s*:?\s*",
    "gstin_buyer": r"\(?GSTIN(?:/UIN| No\.| Code)?\s*:?\s*",
}
_LABEL_RE = {f: re.compile(r"^" + p) for f, p in _LABEL.items()}
_LAST_COLON = frozenset({"amount_tax", "amount_discount", "gst"})
_WS = re.compile(r"\s+")


def fatura_dir() -> Path:
    """<project>/data/fatura (walk up to CLAUDE.md, a marker of the authors' private project folder; OI_DATA_DIR overrides, as for oi.data.cord / oi.data.docile)."""
    base = os.environ.get("OI_DATA_DIR")
    if base:
        return Path(base) / "fatura"
    for p in Path(__file__).resolve().parents:
        if (p / "CLAUDE.md").exists():
            return p / "data" / "fatura"
    raise FileNotFoundError("no data folder found: set OI_DATA_DIR (REPRODUCE-FATURA2 §1)")


def official_dir() -> Path:
    return fatura_dir() / "zenodo" / "extracted" / "invoices_dataset_final"


def template_of(doc_id: str) -> str:
    """'Template10_Instance7' -> 'Template10' (the layout ID)."""
    return doc_id.split("_", 1)[0]


def strip_label(field: str, text: str) -> str:
    """Official field text -> value (whitespace collapsed, label removed). Unmatched label rules keep the whole text."""
    t = _WS.sub(" ", str(text)).strip()
    if field in _LAST_COLON:
        t = t.rsplit(":", 1)[-1].strip()
        t = re.sub(r"^\(-\)\s*", "", t)  # discount printed as "(-) 9.39"
        return t
    rx = _LABEL_RE.get(field)
    if rx is not None:
        m = rx.match(t)
        if m:
            t = t[m.end() :]
    return t.strip(" ,")


def official_target(orig: dict) -> dict:
    """Original_Format JSON -> {"fields": {field: [value, ...]}} (fields in FIELDS order)."""
    kile: dict[str, list[str]] = {}
    for key, v in orig.items():
        f = _KEY_TO_FIELD.get(key)
        if f is None or not isinstance(v, dict) or not v.get("text"):
            continue
        val = strip_label(f, v["text"])
        if val and val not in kile.setdefault(f, []):
            kile[f].append(val)
    kile = {f: kile[f] for f in sorted(kile, key=_LIST_ORDER.__getitem__) if kile[f]}
    return {"fields": kile}


def official_blocks(hf: dict) -> list[dict]:
    """layoutlm_HF_format JSON -> blocks {text, tag, x0, y0, x1, y1}: consecutive words sharing box and tag. The
    'table' (tag 10) and 'logo' (tag 11) placeholder tokens are dropped: they carry no page text."""
    blocks: list[dict] = []
    for w, b, t in zip(hf["words"], hf["bboxes"], hf["ner_tags"], strict=True):
        if t in (10, 11) and str(w).lower() in ("table", "logo"):
            continue
        if blocks and blocks[-1]["box"] == list(b) and blocks[-1]["tag"] == t:
            blocks[-1]["words"].append(str(w))
        else:
            blocks.append({"box": list(b), "tag": t, "words": [str(w)]})
    return [
        {
            "text": " ".join(x["words"]),
            "tag": x["tag"],
            "x0": x["box"][0],
            "y0": x["box"][1],
            "x1": x["box"][2],
            "y1": x["box"][3],
        }
        for x in blocks
    ]


def render_text(hf: dict) -> str:
    """Model input: blocks as visual rows. A block joins the current row if its top is within 0.5 x the page's median
    block height of the row's first block top (same half-a-line rule as oi.data.docile.group_rows, on block tops because
    FATURA blocks can span several lines). Row segments are joined with a TAB."""
    blocks = official_blocks(hf)
    if not blocks:
        return ""
    med_h = statistics.median(max(b["y1"] - b["y0"], 1) for b in blocks)
    rows: list[list[dict]] = []
    for b in sorted(blocks, key=lambda d: (d["y0"], d["x0"])):
        if rows and abs(b["y0"] - rows[-1][0]["y0"]) <= 0.5 * med_h:
            rows[-1].append(b)
        else:
            rows.append([b])
    return "\n".join("\t".join(b["text"] for b in sorted(r, key=lambda d: d["x0"])) for r in rows)


def _read(p: Path) -> dict:
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def build_split(odir: Path | None = None) -> dict:
    """The authors' split from the layoutlm_HF_format file suffixes (used once to freeze SPLIT_FILE, and by tests)."""
    odir = odir or official_dir()
    out: dict = {
        "version": SPLIT_VERSION,
        "method": "authors' split: suffix _hugg_<split> of Annotations/layoutlm_HF_format/*.json (FATURA2, Zenodo 10371464)",
        "source": "FATURA2 official release, CC-BY-4.0; 50 templates x 200 instances",
    }
    by: dict[str, list[str]] = {"train": [], "dev": [], "test": []}
    for f in os.listdir(odir / "Annotations" / "layoutlm_HF_format"):
        stem, sp = f[: -len(".json")].rsplit("_hugg_", 1)
        by[sp].append(stem)
    key = lambda d: (int(template_of(d)[len("Template") :]), int(d.rsplit("Instance", 1)[1]))  # noqa: E731
    for s in by:
        out[s] = sorted(by[s], key=key)
    out["counts"] = {s: len(out[s]) for s in by}
    out["templates"] = {
        s: sorted({template_of(d) for d in out[s]}, key=lambda t: int(t[len("Template") :])) for s in by
    }
    return out


def split_ids(split: str) -> list[str]:
    """Frozen doc IDs of one split (never recomputed)."""
    if split not in EXPECTED_SIZES:
        raise ValueError(f"split must be one of {sorted(EXPECTED_SIZES)}")
    ids = json.loads(SPLIT_FILE.read_text())[split]
    if len(ids) != EXPECTED_SIZES[split]:
        raise ValueError(f"{SPLIT_FILE.name}: {split} has {len(ids)} ids, expected {EXPECTED_SIZES[split]}")
    return ids


def split_layouts(split: str) -> dict[str, str]:
    """doc_id -> template (layout) for the layout-level CI column. Needs no data files."""
    return {d: template_of(d) for d in split_ids(split)}


class FaturaExample:
    """Same attributes as oi.data.docile.Example: doc_id, split, layout, text, target, meta."""

    __slots__ = ("doc_id", "split", "layout", "text", "target", "meta")

    def __init__(self, doc_id: str, split: str, layout: str, text: str, target: dict, meta: dict):
        self.doc_id, self.split, self.layout, self.text, self.target, self.meta = (
            doc_id,
            split,
            layout,
            text,
            target,
            meta,
        )


def load_doc(doc_id: str, split: str, odir: Path | None = None) -> FaturaExample:
    odir = odir or official_dir()
    hf = _read(odir / "Annotations" / "layoutlm_HF_format" / f"{doc_id}_hugg_{split}.json")
    orig = _read(odir / "Annotations" / "Original_Format" / f"{doc_id}.json")
    target = official_target(orig)
    meta = {"n_fields": sum(len(v) for v in target["fields"].values()), "image": hf.get("path")}
    return FaturaExample(doc_id, split, template_of(doc_id), render_text(hf), target, meta)


def load_split(split: str, odir: Path | None = None) -> list[FaturaExample]:
    """All examples of 'train' | 'dev' | 'test' from the frozen split file. Test: once per final model."""
    return [load_doc(d, split, odir) for d in split_ids(split)]


def content_sha256(odir: Path | None = None) -> str:
    odir = odir or official_dir()
    files = sorted((odir / "Annotations" / "Original_Format").glob("*.json")) + sorted(
        (odir / "Annotations" / "layoutlm_HF_format").glob("*.json")
    )
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.relative_to(odir).as_posix()} {hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def verify_files(odir: Path | None = None) -> None:
    got = content_sha256(odir)
    if got != FATURA_CONTENT_SHA256:
        raise ValueError(f"FATURA2 files differ from the pinned download: {got} != {FATURA_CONTENT_SHA256}")


def main(argv: list[str]) -> None:
    """python -m oi.data.fatura verify | hash | freeze-split | check-split"""
    cmd = argv[0] if argv else ""
    if cmd == "verify":
        verify_files()
        print("ok: FATURA2 files match", FATURA_CONTENT_SHA256)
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
        print("wrote", SPLIT_FILE, spec["counts"], {k: len(v) for k, v in spec["templates"].items()})
    elif cmd == "check-split":
        spec, frozen = build_split(), json.loads(SPLIT_FILE.read_text())
        same = all(spec[s] == frozen[s] for s in ("train", "dev", "test"))
        print("recomputed split == frozen file:", same, spec["counts"])
        if not same:
            raise SystemExit(1)
    else:
        raise SystemExit(main.__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
