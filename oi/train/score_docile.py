"""score_docile.py — score saved E12 DocILE predictions on the laptop and write the run manifest.

Metric: f1_docile_v1 (confirmed by the lead), pooled micro F1 over KILE + line-item fields = the gate number; KILE-only,
line-item-only and the li_flat grouping diagnostic beside it. Unparseable output = empty prediction (all FN), as the
metric defines.
CIs: bootstrap 95%, 10,000 resamples, (1) over documents (oi.eval.bootstrap.bootstrap_micro_f1, the Phase 1
function) and (2) over layouts (DocILE clusters; oi.eval.bootstrap.bootstrap_micro_f1_layout, added in
Phase 2, main 8eff06e), so E11 and E12 numbers carry identical CI methods.
De-dup column (the default): the same numbers without the frozen de-dup set (dev 6 docs).
Slices (named in prereg/E12-*.yaml): every field type present in dev gold (`field_type:<name>`, n = gold fields) and
the E10 doc slices (`doc:<slice>=<bin>`, n = docs). The size rule (≥ 20) is applied by whoever judges a gate; this
script reports n beside every slice so the rule can be applied directly.
Why the instance's git sha goes in the manifest: the predictions were produced by that commit (`infer.json`); the
scorer's own commit is recorded beside it (`scorer_git_sha`).
Usage: python -m oi.train.score_docile runs/aws/<name>/<iid>/outputs/<run_tag> [--ledger] [--exp 12]
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from oi.data.normalize_docile import norm_value
from oi.eval.bootstrap import bootstrap_micro_f1, bootstrap_micro_f1_layout
from oi.eval.docile_metrics import f1_docile_v1
from oi.eval.metrics import parse_output

LI_BINS = ((0, 0, "0"), (1, 2, "1-2"), (3, 5, "3-5"), (6, 15, "6-15"), (16, 10**9, "16+"))  # E10
SHOT_BINS = ((0, 0, "0"), (1, 3, "1-3"), (4, 10**9, "4+"))


def _bin(n: int, bins) -> str:
    for lo, hi, name in bins:
        if lo <= n <= hi:
            return name
    raise ValueError(n)


def _f1(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else 2 * tp / d


def doc_results(raw_by_id: dict[str, str], gold_rows: list[dict]) -> list[dict]:
    """f1_docile_v1 per gold doc, in gold order. A doc with no prediction line counts as unparseable (empty)."""
    out = []
    for g in gold_rows:
        raw = raw_by_id.get(g["doc_id"])
        pred = parse_output(raw) if raw is not None else None
        r = f1_docile_v1(pred, g["target"])
        r["parsed"] = pred is not None
        out.append(r)
    return out


def counts(results: list[dict], part: str = "") -> np.ndarray:
    """(n_docs, 3) tp/fp/fn array; part '' = all fields, 'kile_' / 'li_' / 'li_flat_' = one part."""
    return np.array([[r[f"{part}tp"], r[f"{part}fp"], r[f"{part}fn"]] for r in results], dtype=np.int64)


def summary(results: list[dict], layouts: list[int], n_boot: int = 10000) -> dict[str, Any]:
    """Point F1 + document and layout bootstrap CIs for all fields and each part, plus the parsed-JSON share."""
    s: dict[str, Any] = {"n_docs": len(results), "n_layouts": len(set(layouts))}
    for name, part in (("f1", ""), ("kile_f1", "kile_"), ("li_f1", "li_"), ("li_flat_f1", "li_flat_")):
        c = counts(results, part)
        pt, lo, hi = bootstrap_micro_f1(c, n_boot=n_boot)
        _, llo, lhi = bootstrap_micro_f1_layout(c, layouts, n_boot=n_boot)
        s[name] = {"value": pt, "ci95_doc": [lo, hi], "ci95_layout": [llo, lhi]}
    s["json_parsed"] = sum(r["parsed"] for r in results) / max(1, len(results))
    return s


def field_type_slices(results: list[dict]) -> dict[str, dict]:
    tot: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for r in results:
        for ft, (tp, fp, fn) in r["fields"].items():
            t = tot[ft]
            t[0] += tp
            t[1] += fp
            t[2] += fn
    return {
        f"field_type:{ft}": {"n_gold": tp + fn, "tp": tp, "fp": fp, "fn": fn, "f1": _f1(tp, fp, fn)}
        for ft, (tp, fp, fn) in sorted(tot.items())
    }


def vendor_index(train_rows: list[dict]) -> dict[str, set[str]]:
    """Normalised, case-folded vendor_name -> train doc IDs (E10 'vendor shots' proxy, same rule as docile_stats)."""
    idx: dict[str, set[str]] = defaultdict(set)
    for r in train_rows:
        for v in r["target"]["kile"].get("vendor_name", []):
            idx[norm_value("vendor_name", v).casefold()].add(r["doc_id"])
    return idx


def doc_slice_keys(row: dict, vidx: dict[str, set[str]] | None) -> list[str]:
    m = row["meta"]
    keys = [
        f"doc:line_items={_bin(int(m['n_line_items']), LI_BINS)}",
        f"doc:pages={m['page_count']}",
        f"doc:source={m['source']}",
        f"doc:document_type={m['document_type']}",
    ]
    if vidx is not None:
        hits: set[str] = set()
        for v in row["target"]["kile"].get("vendor_name", []):
            hits |= vidx.get(norm_value("vendor_name", v).casefold(), set())
        keys.append(f"doc:vendor_shots={_bin(len(hits), SHOT_BINS)}")
    return keys


def doc_slices(rows: list[dict], results: list[dict], vidx: dict[str, set[str]] | None) -> dict[str, dict]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        for k in doc_slice_keys(row, vidx):
            groups[k].append(i)
    out = {}
    for k in sorted(groups):
        c = counts([results[i] for i in groups[k]])
        tp, fp, fn = (int(x) for x in c.sum(axis=0))
        out[k] = {"n_docs": len(groups[k]), "tp": tp, "fp": fp, "fn": fn, "f1": _f1(tp, fp, fn)}
    return out


def score_dir(
    out_dir: Path, gold_rows: list[dict], dedup: set[str], vidx: dict | None, n_boot: int = 10000
) -> dict[str, Any]:
    """Everything except the layout CI, from a run's outputs folder."""
    raw = {}
    for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            raw[d["doc_id"]] = d["raw"]
    if set(raw) - {g["doc_id"] for g in gold_rows}:
        raise ValueError("predictions contain doc IDs that are not in the gold split")
    res = doc_results(raw, gold_rows)
    keep = [i for i, g in enumerate(gold_rows) if g["doc_id"] not in dedup]
    return {
        "official": summary(res, [g["layout"] for g in gold_rows], n_boot),
        "dedup": {
            **summary([res[i] for i in keep], [gold_rows[i]["layout"] for i in keep], n_boot),
            "removed": len(gold_rows) - len(keep),
        },
        "slices": {**field_type_slices(res), **doc_slices(gold_rows, res, vidx)},
        "per_doc": [
            {"doc_id": g["doc_id"], "layout": g["layout"], "tp": r["tp"], "fp": r["fp"], "fn": r["fn"]}
            for g, r in zip(gold_rows, res, strict=True)
        ],
        "_results": res,
    }


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs data/train-e12 exports
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs")
    ap.add_argument("--ledger", action="store_true")
    ap.add_argument("--exp", type=int, default=12)
    a = ap.parse_args(argv)

    from oi.data.docile import dedup_ids
    from oi.eval.docile_metrics import METRIC_STATUS, METRIC_VERSIONS
    from oi.eval.manifest import (
        build_manifest,
        git_sha,
        make_run_id,
        receipt_field,
        serving_setup_label,
        write_manifest,
    )
    from oi.infer.local import cost_per_1k_docs
    from oi.train.docile_io import read_export
    from oi.train.sft import docile_export_dir

    out_dir = Path(a.outputs)
    rec = json.loads((out_dir / "infer.json").read_text())
    tg = (rec.get("test_guard") or {}).get("run_tag")  # set only for the one guarded test pass
    if rec["split"] == "test" and not tg:
        raise SystemExit("test outputs without a test_guard receipt in infer.json: refusing to score")
    gold, info = read_export(docile_export_dir(rec["input_order"]), rec["split"], test_guard_tag=tg)
    if tg and receipt_field(tg) != rec["test_guard"]:
        raise SystemExit("the laptop's test-guard receipt differs from the one the instance used")
    if rec["export"]["sha256"] != info["files"][rec["split"]]:
        raise SystemExit("the instance used a different export file than the laptop holds")
    if rec["limit"]:
        gold = gold[: rec["limit"]]
    train_rows, _ = read_export(docile_export_dir(rec["input_order"]), "train")
    dedup = set(dedup_ids(rec["split"])) if rec["split"] in ("dev", "test") else set()
    s = score_dir(out_dir, gold, dedup, vendor_index(train_rows))
    s.pop("_results")
    if a.ledger:
        if rec["split"] not in ("dev", "test") or rec["limit"]:
            raise SystemExit("ledger rows need the full dev split (or the one guarded test pass)")
        if not METRIC_STATUS.startswith("confirmed"):
            raise SystemExit(
                f"metric status is {METRIC_STATUS!r}; the metric is not confirmed in this code yet"
            )
    t = rec["timings"]
    usd_1k = cost_per_1k_docs(rec["hardware"]["usd_per_h"], t["docs_per_s"])
    scored = {k: v for k, v in s.items() if k != "per_doc"}
    (out_dir / "scores.json").write_text(json.dumps({**scored, "per_doc": s["per_doc"]}, indent=1))
    print(json.dumps({k: s[k] for k in ("official", "dedup")}, indent=1))
    if not a.ledger:
        print("not a ledger run: scores.json written next to the predictions, no manifest")
        return
    scorer_sha = git_sha()
    os.environ["OI_GIT_SHA"] = rec[
        "git_sha"
    ]  # the manifest's git_sha = the commit that produced the predictions
    run_id = make_run_id(
        a.exp, "train", rec["run_tag"], now=datetime.strptime(rec["started"], "%Y-%m-%dT%H:%M:%S")
    )
    m = build_manifest(
        run_id=run_id,
        agent="train",
        config={
            "split": rec["split"],
            "adapter": rec["adapter"],
            "input_order": rec["input_order"],
            "prompt": rec["prompt"],
            "decoding": rec["decoding"],
        },
        data_revision=f"docile:{rec['export']['docile']}; export_sha256:{rec['export']['sha256']}",
        models=rec["models"],
        hardware=rec["hardware"],
        timings=t,
        costs={
            "gpu_usd_per_1k_docs": usd_1k,
            "serving_setup": serving_setup_label(rec["hardware"], rec["serving"]),
        },
        metrics=scored,
        extra={
            "s3_adapter": rec["s3_adapter"],
            # per-doc tp/fp/fn + layout: paired tests (grid rule, seed means, E13/E14) recompute from git alone,
            # without the DocILE predictions (which stay out of git: research-only data terms)
            "per_doc": s["per_doc"],
            "scorer_git_sha": scorer_sha,
            "outputs_dir": str(out_dir),
            **({"test_guard": receipt_field(tg)} if tg else {}),
            "metric_versions": {
                **METRIC_VERSIONS,
                "metric_status": METRIC_STATUS,
            },  # f1_docile_v1, not CORD f1_v1
        },
    )
    print("manifest:", write_manifest(m, Path("runs/manifests")))


if __name__ == "__main__":  # pragma: no cover
    main()
