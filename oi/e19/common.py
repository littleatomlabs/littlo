"""common.py — E19 frontier plumbing: arm config, output + manifest. Mirrors oi.e11.common for FATURA2.

Data revision = FATURA2 content hash pinned in oi.data.fatura.FATURA_CONTENT_SHA256) + split version + the split
file's sha256, so a manifest says exactly which documents and which text the model read. metric_versions = the FATURA2
set (f1_fatura_v1, norm_fatura_v1, parse_e11_v1). Test runs need an ops/test_guard.py receipt (--task fatura).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from oi.data import fatura
from oi.e19.score import score
from oi.eval.manifest import build_manifest, receipt_field, write_manifest

CODE = Path(__file__).resolve().parents[2]
EXP = 19


def load_models() -> dict:
    return yaml.safe_load((CODE / "configs" / "e19_models.yaml").read_text())


def data_revision() -> str:
    sha = hashlib.sha256(fatura.SPLIT_FILE.read_bytes()).hexdigest()
    return (
        f"FATURA2 official (Zenodo 10371464) content-sha256 {fatura.FATURA_CONTENT_SHA256}; "
        f"split {fatura.SPLIT_VERSION} sha256 {sha}; input oi.data.fatura.render_text (rows)"
    )


def finish(
    run_id,
    config,
    models,
    hardware,
    timings,
    costs,
    raws,
    exs,
    per_doc_extra,
    out_dir: Path,
    test_guard_tag: str | None = None,
    ledger: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics, per_doc = score(raws, exs)
    with (out_dir / "preds.jsonl").open("w") as f:
        for e, r, d, x in zip(exs, raws, per_doc, per_doc_extra, strict=True):
            f.write(json.dumps({"doc_id": e.doc_id, "raw": r, **d, **x}, ensure_ascii=False) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    extra = {"outputs": str(out_dir.relative_to(CODE)), "metric_versions": metrics["metric_versions"]}
    if test_guard_tag:
        extra["test_guard"] = receipt_field(test_guard_tag)
    m = build_manifest(
        run_id, "baselines", config, data_revision(), models, hardware, timings, costs, metrics, extra
    )
    write_manifest(m, CODE / "runs" / "manifests", ledger=ledger)
    return metrics
