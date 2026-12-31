"""g3ref.py — the 21-row dev reference file the demo's E24 G3 check reads (its REF input).

Format (fixed for the demo's check, 2026-12-16): one JSON row per doc
  {"doc_id": str, "split": "dev", "text": str, "prompt_ids": [int], "output": str}
for the E25-PRE sample (spec.precheck_ids: first 3 dev docs of each dev template), from a-v1-f-gguf-q8_0:
  prompt_ids = the HF tokenizer IDs that pre-check (a) found equal to llama-server's (21/21 required: refused otherwise);
  output     = the GATED run's raw output for that doc (the run E25-Q8 decided on), not the pre-check's.
Made only after E25-Q8 PASSED for a-v1-f (the gate file is read and must say pass with the same artefact sha256).
Dev text only (rule 6). The file stays outside git, out of the public export and out of the demo image.
Usage (laptop): python -m oi.e25.g3ref <outputs root e25/> --gate <gate verdict .json> --out <jsonl>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from oi.e25 import spec

KEY = "a-v1-f-gguf-q8_0"


def build(root: Path, gate: dict) -> list[dict]:
    from oi.train.fatura_io import export_dir, read_export

    d = root / KEY
    gated = json.loads((d / "gated" / "infer.json").read_text())
    if (
        gate.get("verdict") != "pass"
        or gate.get("model") != KEY
        or gate.get("artefact_sha256") != gated["artefact"]["sha256"]
    ):
        raise SystemExit("E25-Q8 has not passed for this exact a-v1-f Q8_0 file: no reference file")
    n = max(int(p.name.split("-")[1]) for p in d.glob("precheck-*"))
    pre = json.loads((d / f"precheck-{n}" / "infer.json").read_text())
    if pre["checks"]["a"].get("n_equal") != 21 or pre["artefact"]["sha256"] != gated["artefact"]["sha256"]:
        raise SystemExit("the last pre-check is not 21/21 on token IDs for this same file")
    ids = {
        r["doc_id"]: r["prompt_ids"] for r in map(json.loads, (d / f"precheck-{n}" / "details.jsonl").open())
    }
    out = {r["doc_id"]: r["raw"] for r in map(json.loads, (d / "gated" / "predictions.jsonl").open())}
    miss = [i for i in spec.precheck_ids() if i not in out or i not in ids]
    if miss:
        raise SystemExit(
            f"{len(miss)} sample docs missing from the gated outputs or the pre-check IDs: {miss[:3]}"
        )
    rows, _ = read_export(export_dir(), "dev")
    text = {r["doc_id"]: r["text"] for r in rows}
    return [
        {"doc_id": i, "split": "dev", "text": text[i], "prompt_ids": ids[i], "output": out[i]}
        for i in spec.precheck_ids()
    ]


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs the pulled E25 outputs
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--gate", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    rows = build(a.root, json.loads(a.gate.read_text()))
    with open(a.out, "x", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{a.out}: {len(rows)} rows, sha256 {spec.sha256_file(a.out)}")


if __name__ == "__main__":  # pragma: no cover
    main()
