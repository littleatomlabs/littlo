"""docile_io.py — E12 input files: a laptop export of DocILE TRAIN + DEV, read back on GPU instances.

Why an export (not the raw DocILE folder on the instance):
* `oi-aws.sh sync` copies only CORD data; DocILE's raw folder is ~0.5 GB of OCR JSON (plus PDFs we never read).
* The TEST split never leaves the laptop for E12 (test-split rule): the export holds train and dev only, and
  `read_export` refuses any other split.
* The export is made by the loader of record (`oi.data.docile.load_split`, frozen split file, pinned content hash), so
  the instance sees exactly what the loader gives. `export.json` records the DocILE content sha256, the split version,
  the input order and the sha256 of every JSONL file; `read_export` re-checks the file hash and the doc-ID list against
  the committed split file, so a stale or edited export cannot be trained on silently. Every manifest carries the hash.
Input order (rows | native) is a parameter because E11 decides it; the export folder is named by the order.
The ONE test pass (A-v1-d, P2-G1; prereg E12 test_condition): `export_test` writes test.jsonl only when an
ops/test_guard.py receipt for that run_tag exists (so: gate pass + reviewer recheck + test-docile lock + no earlier TEST
row), records the receipt's sha256 in test_export.json, and refuses if a test export already exists. `read_export(...,
"test", test_guard_tag=...)` re-checks the receipt sha256, the file hash and the 590 frozen test IDs.
Usage (laptop): python -m oi.train.docile_io export <rows|native> [<out_root>]   (default out_root: <project>/data/train-e12)
                python -m oi.train.docile_io export-test <rows|native> <test_guard_run_tag>   (after the guard approves)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

EXPORT_SPLITS = ("train", "dev")  # the normal export never holds "test" (rule 6)
TEST_SPLIT = "test"  # only via export_test, behind a test-guard receipt
ORDERS = ("rows", "native")
CODE = Path(__file__).resolve().parents[2]  # code/ or a worktree of it (holds runs/test_guard/)


def guard_receipt(
    test_guard_tag: str, runs_dir: Path | None = None, task: str = "docile"
) -> tuple[dict, str]:
    """The ops/test_guard.py receipt for `test_guard_tag` and its sha256, or raise (no receipt = no test docs).
    `task` is the receipt's task (docile for E12; fatura for E19, oi.train.fatura_io); a receipt for another task is
    refused, so one dataset's receipt can never open the other's test split."""
    from oi.eval.manifest import receipt_path

    p = receipt_path(test_guard_tag, runs_dir or CODE / "runs")
    if not p.is_file():
        raise PermissionError(f"no test-guard receipt {p}: test docs only after ops/test_guard.py approves")
    rec = json.loads(p.read_text())
    if (
        rec.get("schema") != "test_guard_receipt_v1"
        or rec.get("task") != task
        or rec.get("run_tag") != test_guard_tag
    ):
        raise PermissionError(f"{p} is not a {task} test-guard receipt for run_tag {test_guard_tag!r}")
    return rec, sha256_file(p)


def default_root() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "CLAUDE.md").exists():
            return p / "data" / "train-e12"
    raise FileNotFoundError("no data folder found: pass an explicit export root")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(order: str, root: Path | None = None) -> Path:  # pragma: no cover - needs data/docile
    """Write <root>/<order>/{train,dev}.jsonl + export.json. Rows: doc_id, split, layout, text, target, meta."""
    from oi.data import docile

    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}")
    docile.verify_files()  # the pinned DocILE files, or raise
    out = (root or default_root()) / order
    out.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {
        "schema": "e12_export_v1",
        "docile_content_sha256": docile.DOCILE_CONTENT_SHA256,
        "split_version": docile.SPLIT_VERSION,
        "order": order,
        "files": {},
        "n_docs": {},
    }
    for split in EXPORT_SPLITS:
        p = out / f"{split}.jsonl"
        with open(p, "w", encoding="utf-8") as fh:
            for ex in docile.iter_split(split, order=order):
                row = {
                    "doc_id": ex.doc_id,
                    "split": ex.split,
                    "layout": ex.layout,
                    "text": ex.text,
                    "target": ex.target,
                    "meta": ex.meta,
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        info["files"][split] = sha256_file(p)
        info["n_docs"][split] = sum(1 for _ in open(p, encoding="utf-8"))
    (out / "export.json").write_text(json.dumps(info, indent=2))
    return out


def export_test(
    order: str, test_guard_tag: str, root: Path | None = None
) -> Path:  # pragma: no cover - data/docile
    """Write <root>/<order>/test.jsonl + test_export.json, only behind a test-guard receipt; never overwrites."""
    from oi.data import docile

    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}")
    _, receipt_sha = guard_receipt(test_guard_tag)
    docile.verify_files()
    out = (root or default_root()) / order
    p = out / f"{TEST_SPLIT}.jsonl"
    if p.exists() or (out / "test_export.json").exists():
        raise FileExistsError(f"{p} already exists: one test export per guarded pass")
    out.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        for ex in docile.iter_split(TEST_SPLIT, order=order):
            row = {
                "doc_id": ex.doc_id,
                "split": ex.split,
                "layout": ex.layout,
                "text": ex.text,
                "target": ex.target,
                "meta": ex.meta,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    info = {
        "schema": "e12_test_export_v1",
        "docile_content_sha256": docile.DOCILE_CONTENT_SHA256,
        "split_version": docile.SPLIT_VERSION,
        "order": order,
        "test_guard": {"run_tag": test_guard_tag, "receipt_sha256": receipt_sha},
        "files": {TEST_SPLIT: sha256_file(p)},
        "n_docs": {TEST_SPLIT: sum(1 for _ in open(p, encoding="utf-8"))},
    }
    (out / "test_export.json").write_text(json.dumps(info, indent=2))
    return out


def read_export(
    export_dir: str | Path, split: str, test_guard_tag: str | None = None, runs_dir: Path | None = None
) -> tuple[list[dict], dict]:
    """Rows of one split from an export folder, after checking the file hash and the doc IDs. Returns (rows, info).
    split="test" needs `test_guard_tag`: its receipt must exist and match the sha256 recorded at export time."""
    from oi.data.docile import SPLIT_VERSION, split_ids

    d = Path(export_dir)
    if split == TEST_SPLIT:
        if not test_guard_tag:
            raise PermissionError(
                "split 'test' needs test_guard_tag (ops/test_guard.py receipt, after written approval)"
            )
        _, receipt_sha = guard_receipt(test_guard_tag, runs_dir)
        info = json.loads((d / "test_export.json").read_text())
        if info.get("test_guard") != {"run_tag": test_guard_tag, "receipt_sha256": receipt_sha}:
            raise PermissionError(
                f"{d}/test_export.json was not made under receipt {test_guard_tag!r} as it is now"
            )
    elif split not in EXPORT_SPLITS:
        raise ValueError(f"E12 exports hold only {EXPORT_SPLITS} (+ guarded test); refusing split {split!r}")
    else:
        info = json.loads((d / "export.json").read_text())
    p = d / f"{split}.jsonl"
    got = sha256_file(p)
    if got != info["files"][split]:
        raise ValueError(f"{p}: sha256 {got} != export.json {info['files'][split]} (stale or edited export)")
    if info["split_version"] != SPLIT_VERSION:
        raise ValueError(f"export split {info['split_version']} != loader {SPLIT_VERSION}")
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [r["doc_id"] for r in rows] != split_ids(split):
        raise ValueError(f"{p}: doc IDs differ from the frozen split file ({SPLIT_VERSION}, {split})")
    return rows, info


def over_limit(n_input_tokens: int, n_target_tokens: int, limit: int) -> bool:
    """Drop rule for TRAIN docs: input text + target JSON tokens (the E10 measure: the target as
    json.dumps(target, ensure_ascii=False), no prompt) above `limit` (8,192) -> the doc is not trained on."""
    return n_input_tokens + n_target_tokens > limit


if __name__ == "__main__":  # pragma: no cover
    if len(sys.argv) >= 3 and sys.argv[1] == "export":
        print(export(sys.argv[2], Path(sys.argv[3]) if len(sys.argv) > 3 else None))
    elif len(sys.argv) == 4 and sys.argv[1] == "export-test":
        print(export_test(sys.argv[2], sys.argv[3]))
    else:
        print(__doc__)
        sys.exit(1)
