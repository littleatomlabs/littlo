"""cord.py — CORD v2 loader for post-OCR receipt parsing (text in -> JSON out).

Source: HF `naver-clova-ix/cord-v2` (CC-BY-4.0), pinned to CORD_REVISION; parquet files read from `data/cord/data/`
(downloaded by `python -m oi.data.cord download`, never committed). We read ONLY the `ground_truth` column (a JSON
string) so the 2 GB of receipt images are never loaded — this task is text-only.

Input text: built from the ground-truth `valid_line` word annotations (i.e. *oracle* OCR, no OCR noise), ordered
top-to-bottom then left-to-right into text lines. Why oracle OCR: Phase 1 measures the specialisation/data-layer
claims, not OCR quality; OCR-noise injection is a later deterministic augmentation (E03) applied to inputs only.
Target: the `gt_parse` JSON object, unchanged (no normalisation of targets; normalisation lives in graders only).

Splits: HF provides train(800)/validation(100)/test(100). We call validation "dev". Test must be touched once per
final model  — `load_split("test")` is therefore explicit and logs a warning-free but audited call.
"""

from __future__ import annotations

import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CORD_REPO = "naver-clova-ix/cord-v2"
CORD_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"  # pinned 2026-11-30 (HF dataset sha)
SPLIT_FILES = {"train": "train-", "dev": "validation-", "test": "test-"}
EXPECTED_SIZES = {"train": 800, "dev": 100, "test": 100}


def data_dir() -> Path:
    """<project>/data/cord. Found by walking up to the folder holding
    CLAUDE.md (a marker file of the authors' private project folder; absent in a public clone) (works from code/ and from
    worktrees/code-<id>/); override with OI_DATA_DIR (the parent of cord/), which is what cloud instances use."""
    import os

    base = os.environ.get("OI_DATA_DIR")
    if base:
        return Path(base) / "cord"
    for p in Path(__file__).resolve().parents:
        if (p / "CLAUDE.md").exists():
            return p / "data" / "cord"
    raise FileNotFoundError("no data folder found: set OI_DATA_DIR (REPRODUCE-FATURA2 §1)")


@dataclass
class Example:
    doc_id: str  # "<split>-<index>", stable (HF row order)
    split: str
    text: str  # OCR lines joined by "\n"
    target: dict[str, Any]  # gt_parse


def words_to_lines(words: list[dict]) -> list[str]:
    """Order words top-to-bottom, left-to-right and group into lines.

    Words whose vertical centres are within 0.5 x median word height of the running line centre share a line. The
    quad gives 4 corners (x1..x4,y1..y4); we use the bbox centre. Tie/robustness: median height floor of 1 px.
    """
    items = []
    for w in words:
        q, t = w["quad"], str(w["text"]).strip()
        if not t:
            continue
        xs, ys = [q["x1"], q["x2"], q["x3"], q["x4"]], [q["y1"], q["y2"], q["y3"], q["y4"]]
        items.append((sum(ys) / 4, min(xs), max(ys) - min(ys), t))
    if not items:
        return []
    tol = 0.5 * max(1.0, statistics.median(h for _, _, h, _ in items))
    items.sort(key=lambda a: (a[0], a[1]))
    lines: list[list[tuple[float, float, str]]] = []
    centre = None
    for cy, x, _h, t in items:
        if centre is not None and abs(cy - centre) <= tol:
            lines[-1].append((cy, x, t))
            centre = sum(c for c, _, _ in lines[-1]) / len(lines[-1])
        else:
            lines.append([(cy, x, t)])
            centre = cy
    return [" ".join(t for _, _, t in sorted(ln, key=lambda a: a[1])) for ln in lines]


def parse_ground_truth(gt: str | dict) -> tuple[str, dict]:
    """(input text, target) from one `ground_truth` value."""
    g = json.loads(gt) if isinstance(gt, str) else gt
    words = [w for vl in g["valid_line"] for w in vl["words"]]
    return "\n".join(words_to_lines(words)), g["gt_parse"]


def load_split(split: str, directory: Path | None = None) -> list[Example]:
    """Load one split ('train' | 'dev' | 'test'). Verifies the expected size (800/100/100)."""
    import pyarrow.parquet as pq

    d = directory or data_dir()
    prefix = SPLIT_FILES[split]
    # prefer the slim copy (ground_truth column only, ~MBs) when present: it is what gets synced to cloud instances
    files = sorted((d / "slim").glob(f"{prefix}*.parquet")) or sorted((d / "data").glob(f"{prefix}*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no parquet for split {split!r} in {d}/data — run `python -m oi.data.cord download`"
        )
    out: list[Example] = []
    for f in files:
        for gt in pq.read_table(f, columns=["ground_truth"]).column("ground_truth").to_pylist():
            text, target = parse_ground_truth(gt)
            out.append(Example(f"{split}-{len(out):04d}", split, text, target))
    if len(out) != EXPECTED_SIZES[split]:
        raise ValueError(f"{split}: got {len(out)} examples, expected {EXPECTED_SIZES[split]}")
    return out


def make_slim(directory: Path | None = None) -> None:
    """Write data/cord/slim/*.parquet containing only `ground_truth` (identical rows, order preserved, no images).
    Why: the full parquet is 2.1 GB of receipt images this text-only task never reads; slim files sync to instances in seconds."""
    import pyarrow.parquet as pq

    d = directory or data_dir()
    (d / "slim").mkdir(exist_ok=True)
    for f in sorted((d / "data").glob("*.parquet")):
        pq.write_table(pq.read_table(f, columns=["ground_truth"]), d / "slim" / f.name)


def download() -> None:
    """Fetch the pinned revision's parquet files (anonymous; the HF cache token may be invalid)."""
    import os

    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    from huggingface_hub import snapshot_download

    d = data_dir()
    snapshot_download(
        CORD_REPO,
        repo_type="dataset",
        revision=CORD_REVISION,
        local_dir=str(d),
        allow_patterns=["data/*", "README.md", "dataset_infos.json"],
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
    elif sys.argv[1:] == ["slim"]:
        make_slim()
    else:
        for sp in ("train", "dev", "test"):
            print(sp, len(load_split(sp)))
