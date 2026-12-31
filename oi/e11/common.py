"""common.py — shared E11 plumbing: arm config, the vendor-shots slice, the test guard hook, output + manifest.

Data revision = DocILE content hash pinned in oi.data.docile.DOCILE_CONTENT_SHA256) + split version + input order,
so a manifest says exactly which text the model read. metric_versions = the DocILE set (f1_docile_v1, norm_docile_v1,
parse_e11_v1, slices); build_manifest's Phase 1 default (CORD f1_v1) is overridden through `extra`, which it applies last.

Test split (the Phase 2 rules): a test manifest is only writable with a `test_guard`
receipt from ops/test_guard.py (oi.eval.manifest refuses otherwise). The runners take `--test-guard-tag <run_tag>` and
pass receipt_field(tag) through; without it the split=test manifest is refused by the writer, by design.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import yaml

from oi.data import docile
from oi.data.normalize_docile import norm_value
from oi.e11.score import score
from oi.eval.manifest import build_manifest, receipt_field, write_manifest

CODE = Path(__file__).resolve().parents[2]
EXP = 11


def load_models() -> dict:
    return yaml.safe_load((CODE / "configs" / "e11_models.yaml").read_text())


# Model keys as in prereg/E11-*.yaml and the ledger (arm config key -> family prefix; full key = <prefix>-<k>shot).
E11_MODEL_PREFIX = {
    "claude_sonnet55": "claude-sonnet-5-5",
    "gemini_4_hydrogen": "gemini-4-hydrogen",
    "gemini_4_argon": "gemini-4-argon",
    "base_a": "base-a",
    "base_b": "base-b",
}


def check_test_receipt(
    tag: str | None, task: str, model_key: str, run_slug: str, limit, runs_dir: Path | None = None
):
    """Refuse a test-split run BEFORE any test document is loaded (2026-12-11).

    Why here and not only in the manifest writer: the writer refuses a test manifest without a receipt, but only at
    the end, after the test text has been read (and, for API arms, paid for). This check runs first and needs:
    - a --test-guard-tag naming a receipt written by ops/test_guard.py (runs/test_guard/<tag>.json);
    - the receipt's task, model key and run tag equal to this run's (so a receipt for one arm cannot open another);
    - the tag equal to this run's slug (the writer later requires "-<tag>-" inside the run ID);
    - no --limit (a partial test pass would still be a test touch).
    Returns the manifest's `test_guard` field (receipt_field)."""
    if not tag:
        raise SystemExit(
            "test split needs --test-guard-tag (ops/test_guard.py receipt, after written approval)"
        )
    if limit:
        raise SystemExit("--limit is refused on the test split: a partial pass is still a test touch")
    if tag != run_slug:
        raise SystemExit(f"test-guard tag {tag!r} must equal this run's slug {run_slug!r}")
    p = (runs_dir or CODE / "runs") / "test_guard" / f"{tag}.json"
    if not p.is_file():
        raise SystemExit(f"no test-guard receipt {p}: run ops/test_guard.py first")
    r = json.loads(p.read_text())
    bad = [
        f"{k} {r.get(k)!r} != {v!r}"
        for k, v in (("task", task), ("model", model_key), ("run_tag", tag), ("agent", "baselines"))
        if r.get(k) != v
    ]
    if bad:
        raise SystemExit("test-guard receipt does not match this run: " + "; ".join(bad))
    return receipt_field(tag, runs_dir)


def data_revision(order: str) -> str:
    return (
        f"rossumai/docile annotated-trainval content-sha256 {docile.DOCILE_CONTENT_SHA256}; "
        f"split {docile.SPLIT_VERSION}; input order={order}"
    )


def vendor_shots(exs) -> dict[str, int]:
    """doc_id -> number of TRAIN docs sharing a normalised (case-folded) vendor_name: E10's 'seen this sender' proxy.
    Reads train annotations only (no OCR), the rule E10's data statistics used. Train labels only: no dev/test leak."""
    ddir = docile.data_dir()
    index: dict[str, set[str]] = defaultdict(set)
    for i in docile.split_ids("train"):
        t = docile.to_target(docile._read(ddir / "annotations" / f"{i}.json"))
        for v in t["kile"].get("vendor_name", []):
            index[norm_value("vendor_name", v).casefold()].add(i)
    out = {}
    for e in exs:
        hits: set[str] = set()
        for v in e.target["kile"].get("vendor_name", []):
            hits |= index.get(norm_value("vendor_name", v).casefold(), set())
        out[e.doc_id] = len(hits)
    return out


def finish(
    run_id: str,
    config: dict,
    models: dict,
    hardware: dict,
    timings: dict,
    costs: dict,
    raws: list[str],
    exs,
    per_doc_extra: list[dict],
    out_dir: Path,
    test_guard_tag: str | None = None,
    ledger: bool = True,
) -> dict:
    """Score, write preds.jsonl + metrics.json under out_dir and the manifest under runs/manifests/. Returns metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    split = config["split"]
    dd = set(docile.dedup_ids(split)) if split in ("dev", "test") else set()
    metrics, per_doc = score(raws, exs, vendor_shots(exs), dd)
    with (out_dir / "preds.jsonl").open("w") as f:
        for e, r, d, x in zip(exs, raws, per_doc, per_doc_extra, strict=True):
            f.write(json.dumps({"doc_id": e.doc_id, "raw": r, **d, **x}, ensure_ascii=False) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    extra = {"outputs": str(out_dir.relative_to(CODE)), "metric_versions": metrics["metric_versions"]}
    if test_guard_tag:
        extra["test_guard"] = receipt_field(test_guard_tag)
    m = build_manifest(
        run_id,
        "baselines",
        config,
        data_revision(config["order"]),
        models,
        hardware,
        timings,
        costs,
        metrics,
        extra,
    )
    write_manifest(m, CODE / "runs" / "manifests", ledger=ledger)
    return metrics
