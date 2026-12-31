"""fatura_io.py — E19 input files: a laptop export of FATURA2 TRAIN + DEV, read back on GPU instances.

Same design as oi.train.docile_io (E12), for E19:
* The export is made by the loader of record (oi.data.fatura.load_split: frozen split fatura_official_v1, pinned content
  hash), so the instance sees exactly what the loader gives. `export.json` records the FATURA2 content sha256, the split
  version and the sha256 of every JSONL file; `read_export` re-checks the file hash and the doc-ID list against the
  committed split file, so a stale or edited export cannot be trained on silently. Every manifest carries the hash.
* TEST never leaves the laptop in the normal export (test-split rule). A-v1-f's ONE test pass (prereg test_condition):
  `export_test` writes test.jsonl only when an ops/test_guard.py receipt with task "fatura" exists for that run_tag
  (gate pass + reviewer recheck + `test-fatura` lock + no earlier TEST row), records the receipt's sha256, and refuses if
  a test export already exists. `read_export(..., "test", test_guard_tag=...)` re-checks the receipt and the 1,400 IDs.
* The test export lives in its OWN folder, data/train-e19-test/ (host: ~/oi/data/train-e19-test/), never beside
  train/dev (a shared folder could let test rows reach a host's sync path). `export`
  refuses a folder holding test files, `export_test` refuses one holding train/dev files, and `read_export` refuses
  either mix. Hosts get data only through scripts/e19_stage_data.sh (allowlist + `test ! -e` on the host).
* Rows: doc_id, split, layout (template), text (oi.data.fatura.render_text, visual rows), target ({"fields": ...}), meta.
  There is one rendering only, so no input-order parameter.
Usage (laptop): python -m oi.train.fatura_io export [<out_dir>]          (default <project>/data/train-e19)
                python -m oi.train.fatura_io export-test <test_guard_run_tag>   (after the guard approves; writes
                <project>/data/train-e19-test)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from oi.train.docile_io import guard_receipt, sha256_file

EXPORT_SPLITS = ("train", "dev")  # the normal export never holds "test" (rule 6)
TEST_SPLIT = "test"  # only via export_test, behind a test-guard receipt
TASK = "fatura"  # ops/test_guard.py --task fatura -> lock test-fatura


def default_root() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "CLAUDE.md").exists():
            return p / "data" / "train-e19"
    raise FileNotFoundError("no data folder found: set OI_DATA_DIR (REPRODUCE-FATURA2 §1)")


TEST_DIR_NAME = "train-e19-test"
TRAIN_DEV_FILES = ("train.jsonl", "dev.jsonl", "export.json")
TEST_FILES = ("test.jsonl", "test_export.json")


def export_dir() -> Path:
    """$OI_DATA_DIR/train-e19 on instances (oi-aws.sh run sets OI_DATA_DIR=~/oi/data), else <project>/data/train-e19."""
    import os

    base = os.environ.get("OI_DATA_DIR")
    return Path(base) / "train-e19" if base else default_root()


def guarded_test_dir() -> Path:
    """The separate test folder: $OI_DATA_DIR/train-e19-test on instances, else <project>/data/train-e19-test."""
    import os

    base = os.environ.get("OI_DATA_DIR")
    return Path(base) / TEST_DIR_NAME if base else default_root().parent / TEST_DIR_NAME


def _refuse_mix(d: Path, forbidden: tuple[str, ...], why: str) -> None:
    bad = [f for f in forbidden if (d / f).exists()]
    if bad:
        raise PermissionError(f"{d} holds {bad}: {why} (test and train/dev exports live in separate folders)")


def _row(ex) -> dict[str, Any]:
    return {
        "doc_id": ex.doc_id,
        "split": ex.split,
        "layout": ex.layout,
        "text": ex.text,
        "target": ex.target,
        "meta": ex.meta,
    }


def export(out: Path | None = None) -> Path:  # pragma: no cover - needs data/fatura
    """Write <out>/{train,dev}.jsonl + export.json."""
    from oi.data import fatura

    fatura.verify_files()  # the pinned FATURA2 files, or raise
    # $OI_DATA_DIR/train-e19 when set (a public clone has no CLAUDE.md, the private project's marker, above it)
    out = out or export_dir()
    _refuse_mix(out, TEST_FILES, "refusing to write train/dev beside test files")
    out.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {
        "schema": "e19_export_v1",
        "fatura_content_sha256": fatura.FATURA_CONTENT_SHA256,
        "split_version": fatura.SPLIT_VERSION,
        "files": {},
        "n_docs": {},
    }
    for split in EXPORT_SPLITS:
        p = out / f"{split}.jsonl"
        with open(p, "w", encoding="utf-8") as fh:
            for ex in fatura.load_split(split):
                fh.write(json.dumps(_row(ex), ensure_ascii=False) + "\n")
        info["files"][split] = sha256_file(p)
        info["n_docs"][split] = sum(1 for _ in open(p, encoding="utf-8"))
    (out / "export.json").write_text(json.dumps(info, indent=2))
    return out


def export_test(test_guard_tag: str, out: Path | None = None) -> Path:  # pragma: no cover - needs data/fatura
    """Write <out>/test.jsonl + test_export.json, only behind a fatura test-guard receipt; never overwrites."""
    from oi.data import fatura

    _, receipt_sha = guard_receipt(test_guard_tag, task=TASK)
    fatura.verify_files()
    out = out or guarded_test_dir()
    _refuse_mix(out, TRAIN_DEV_FILES, "refusing to write test beside train/dev files")
    p = out / f"{TEST_SPLIT}.jsonl"
    if p.exists() or (out / "test_export.json").exists():
        raise FileExistsError(f"{p} already exists: one test export per guarded pass")
    out.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        for ex in fatura.load_split(TEST_SPLIT):
            fh.write(json.dumps(_row(ex), ensure_ascii=False) + "\n")
    info = {
        "schema": "e19_test_export_v1",
        "fatura_content_sha256": fatura.FATURA_CONTENT_SHA256,
        "split_version": fatura.SPLIT_VERSION,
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
    split="test" needs `test_guard_tag`: its fatura receipt must exist and match the sha256 recorded at export time."""
    from oi.data.fatura import SPLIT_VERSION, split_ids

    d = Path(export_dir)
    if split == TEST_SPLIT:
        _refuse_mix(d, TRAIN_DEV_FILES, "a test folder must hold only the test export")
        if not test_guard_tag:
            raise PermissionError(
                "split 'test' needs test_guard_tag (ops/test_guard.py receipt, after written approval)"
            )
        _, receipt_sha = guard_receipt(test_guard_tag, runs_dir, task=TASK)
        info = json.loads((d / "test_export.json").read_text())
        if info.get("test_guard") != {"run_tag": test_guard_tag, "receipt_sha256": receipt_sha}:
            raise PermissionError(
                f"{d}/test_export.json was not made under receipt {test_guard_tag!r} as it is now"
            )
    elif split not in EXPORT_SPLITS:
        raise ValueError(f"E19 exports hold only {EXPORT_SPLITS} (+ guarded test); refusing split {split!r}")
    else:
        _refuse_mix(d, TEST_FILES, "a train/dev folder must not hold test files")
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


if __name__ == "__main__":  # pragma: no cover
    if len(sys.argv) >= 2 and sys.argv[1] == "export":
        print(export(Path(sys.argv[2]) if len(sys.argv) > 2 else None))
    elif len(sys.argv) == 3 and sys.argv[1] == "export-test":
        print(export_test(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(1)
