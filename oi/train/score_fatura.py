"""score_fatura.py — score saved E19 FATURA2 predictions on the laptop and write the run manifest.

What E19's pre-registration (and the lead's metric decision) fix, and where each piece is computed here:
* Metric f1_fatura_v1 (oi.eval.fatura_metrics, confirmed by the lead): per-doc tp/fp/fn over (field, normalised value)
  pairs; pooled micro F1 is the gate number. Unparseable output = empty prediction (all FN).
* Parser: ONE rule for every E19 arm, E11's parse_e11_v1 (oi.e11.score.parse_e11): strip one leading <think> block,
  then the Phase 1 ```json fence rule, else the text from the first "{" to the last "}", else empty. json_valid_v1 (strict,
  on the think-stripped text, as oi.e19.score) and json_parsed are reported beside F1.
* Uncertainty comes from the ONE shared implementation, oi.eval.fatura_stats (the
  frontier scorer oi.e19.score uses the same module), never re-implemented here:
  - the per-template table (fatura_stats.per_template_f1) is always reported;
  - fatura_stats.paired_template_t gives the paired template t-interval (df k-1; t = 2.447 at df 6) and the win
    count, and it DECIDES wherever a rule needs an interval (the epoch pick, scripts/e19_select.py);
  - the template bootstrap (fatura_stats.template_bootstrap) and the document bootstrap (bootstrap_micro_f1) are
    reported beside it, both 10,000 resamples, rng 0; the document one is labelled as ignoring template correlation.
* Slices (prereg slices.named): field types with n gold and n templates (a slice counts only with >= 20 gold fields AND
  >= 2 templates), the two field groups (template-constant vs per-document) and each template.
* No de-dup column: 0 duplicates across splits.
Usage: python -m oi.train.score_fatura runs/aws/<name>/<iid>/<run_tag> [--ledger]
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

from oi.eval import fatura_stats
from oi.eval.bootstrap import bootstrap_micro_f1
from oi.eval.fatura_metrics import f1_fatura_v1

SIZE_RULE_MIN = 20  # size rule
MIN_TEMPLATES = 2  # size rule: >= 2 templates
DOC_CI_LABEL = "document bootstrap: ignores template correlation (reported beside; never decides)"


def _f1(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else 2 * tp / d


def parse(raw: str | None) -> tuple[dict | None, bool]:
    """(parsed dict or None, json_valid_v1 on the think-stripped text) with the shared E19 parser (parse_e11_v1)."""
    from oi.e11.score import parse_e11, strip_think
    from oi.eval.metrics import json_valid_v1

    if raw is None:
        return None, False
    return parse_e11(raw), json_valid_v1(strip_think(raw))


def metric_versions() -> dict[str, str]:
    """Versions recorded in every E19 manifest: metric + normaliser, parser, template statistics (= oi.e19.score's)."""
    from oi.eval.fatura_metrics import METRIC_VERSIONS

    return {**METRIC_VERSIONS, "parse": "parse_e11_v1", "template_stats": fatura_stats.STATS_VERSION}


def doc_results(raw_by_id: dict[str, str], gold_rows: list[dict]) -> list[dict]:
    """f1_fatura_v1 per gold doc, in gold order. A doc with no prediction line counts as unparseable (empty)."""
    out = []
    for g in gold_rows:
        pred, valid = parse(raw_by_id.get(g["doc_id"]))
        r = f1_fatura_v1(pred, g["target"])
        r["parsed"], r["json_valid"] = pred is not None, valid
        out.append(r)
    return out


def counts(results: list[dict]) -> np.ndarray:
    return np.array([[r["tp"], r["fp"], r["fn"]] for r in results], dtype=np.int64)


def per_template(results: list[dict], templates: list[str]) -> dict[str, dict]:
    """Per-template table: F1 from fatura_stats.per_template_f1 (the shared implementation), with n docs and counts."""
    f1 = fatura_stats.per_template_f1(counts(results), templates)
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for r, t in zip(results, templates, strict=True):
        a = acc[t]
        a[0] += r["tp"]
        a[1] += r["fp"]
        a[2] += r["fn"]
        a[3] += 1
    return {
        t: {"n_docs": a[3], "tp": a[0], "fp": a[1], "fn": a[2], "f1": f1[t]} for t, a in sorted(acc.items())
    }


def paired_template_t(counts_a: np.ndarray, counts_b: np.ndarray, templates: list[str]) -> dict[str, Any]:
    """The paired template t-interval of F1(a) - F1(b): fatura_stats.paired_template_t, unchanged (one implementation)."""
    return fatura_stats.paired_template_t(counts_a, counts_b, templates)


def summary(results: list[dict], templates: list[str], n_boot: int = 10000) -> dict[str, Any]:
    c = counts(results)
    pt, lo, hi = bootstrap_micro_f1(c, n_boot=n_boot, seed=0)
    tlo, thi = fatura_stats.template_bootstrap(c, templates, n_boot=n_boot, seed=0)
    table = per_template(results, templates)
    return {
        "n_docs": len(results),
        "n_templates": len(set(templates)),
        "f1": {
            "value": pt,
            "ci95_template": [tlo, thi],
            # template t-interval of the mean per-template F1 (fatura_stats; None outside 2..11 templates, e.g. a smoke)
            "template_t": fatura_stats.template_t([v["f1"] for v in table.values()])
            if 2 <= len(table) <= 11
            else None,
            "ci95_doc": [lo, hi],
            "ci95_doc_note": DOC_CI_LABEL,
        },
        "per_template": table,
        "json_valid": sum(r["json_valid"] for r in results) / max(1, len(results)),
        "json_parsed": sum(r["parsed"] for r in results) / max(1, len(results)),
    }


def slices(results: list[dict], gold_rows: list[dict], constant_fields: frozenset[str]) -> dict[str, dict]:
    """Field types (n gold, n templates, counts toward a gate?), the two field groups, and each template."""
    ft: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    ft_templates: dict[str, set[str]] = defaultdict(set)
    grp: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for r, g in zip(results, gold_rows, strict=True):
        for f in g["target"].get("fields", {}):
            if g["target"]["fields"][f]:
                ft_templates[f].add(g["layout"])
        for f, (tp, fp, fn) in r["fields"].items():
            for acc in (
                ft[f],
                grp["group:template_constant" if f in constant_fields else "group:per_document"],
            ):
                acc[0] += tp
                acc[1] += fp
                acc[2] += fn
    out: dict[str, dict] = {}
    for f, (tp, fp, fn) in sorted(ft.items()):
        n_gold, n_t = tp + fn, len(ft_templates.get(f, set()))
        out[f"field_type:{f}"] = {
            "n_gold": n_gold,
            "n_templates": n_t,
            "counts": n_gold >= SIZE_RULE_MIN and n_t >= MIN_TEMPLATES,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": _f1(tp, fp, fn),
        }
    for k, (tp, fp, fn) in sorted(grp.items()):
        out[k] = {"n_gold": tp + fn, "tp": tp, "fp": fp, "fn": fn, "f1": _f1(tp, fp, fn)}
    for t, v in per_template(results, [g["layout"] for g in gold_rows]).items():
        out[f"layout:{t}"] = v
    return out


def score_dir(out_dir: Path, gold_rows: list[dict], n_boot: int = 10000) -> dict[str, Any]:
    from oi.data.fatura import TEMPLATE_CONSTANT_FIELDS

    raw = {}
    for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            raw[d["doc_id"]] = d["raw"]
    if set(raw) - {g["doc_id"] for g in gold_rows}:
        raise ValueError("predictions contain doc IDs that are not in the gold split")
    res = doc_results(raw, gold_rows)
    templates = [g["layout"] for g in gold_rows]
    return {
        "official": summary(res, templates, n_boot),
        "slices": slices(res, gold_rows, TEMPLATE_CONSTANT_FIELDS),
        "per_doc": [
            {"doc_id": g["doc_id"], "layout": g["layout"], "tp": r["tp"], "fp": r["fp"], "fn": r["fn"]}
            for g, r in zip(gold_rows, res, strict=True)
        ],
    }


# On-demand us-east-1 USD/h used by E19 (AWS price list, recorded with its date). Only a consistency check for
# --instance-type: the price on the host (E19_PRICE -> infer.json) must be the one for the named type.
INSTANCE_USD_PER_H = {"g6e.xlarge": 1.861, "g6e.2xlarge": 2.242}


def with_instance_type(hardware: dict, instance_type: str | None) -> dict:
    """Return hardware with instance_type added; refuse if the recorded usd_per_h is not that type's price."""
    if instance_type is None:
        return hardware
    want = INSTANCE_USD_PER_H[instance_type]
    if abs(float(hardware["usd_per_h"]) - want) > 1e-9:
        raise SystemExit(
            f"--instance-type {instance_type} costs {want}/h but infer.json says {hardware['usd_per_h']}/h"
        )
    return {**hardware, "instance_type": instance_type}


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs data/train-e19 exports
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs")
    ap.add_argument("--ledger", action="store_true")
    ap.add_argument("--exp", type=int, default=19)
    # The manifest names the EC2 instance type, not only usd_per_h (E19 seed hosts were g6e.2xlarge
    # and g6e.xlarge). infer.json does not record it, so the operator passes it; the price must match the type.
    ap.add_argument("--instance-type", choices=sorted(INSTANCE_USD_PER_H))
    a = ap.parse_args(argv)

    from oi.eval.fatura_metrics import METRIC_STATUS
    from oi.eval.manifest import (
        build_manifest,
        git_sha,
        make_run_id,
        receipt_field,
        serving_setup_label,
        write_manifest,
    )
    from oi.infer.local import cost_per_1k_docs
    from oi.train.fatura_io import export_dir, guarded_test_dir, read_export

    out_dir = Path(a.outputs)
    rec = json.loads((out_dir / "infer.json").read_text())
    tg = (rec.get("test_guard") or {}).get("run_tag")  # set only for the one guarded test pass
    if rec["split"] == "test" and not tg:
        raise SystemExit("test outputs without a test_guard receipt in infer.json: refusing to score")
    src = guarded_test_dir() if rec["split"] == "test" else export_dir()  # the test export has its own folder
    gold, info = read_export(src, rec["split"], test_guard_tag=tg)
    if tg and receipt_field(tg) != rec["test_guard"]:
        raise SystemExit("the laptop's test-guard receipt differs from the one the instance used")
    if rec["export"]["sha256"] != info["files"][rec["split"]]:
        raise SystemExit("the instance used a different export file than the laptop holds")
    if rec["limit"]:
        gold = gold[: rec["limit"]]
    if a.ledger:
        if rec["split"] not in ("dev", "test") or rec["limit"]:
            raise SystemExit("ledger rows need the full dev split (or the one guarded test pass)")
        if not METRIC_STATUS.startswith("confirmed"):
            raise SystemExit(f"metric status is {METRIC_STATUS!r}; f1_fatura_v1 not confirmed on this commit")
    hardware = with_instance_type(rec["hardware"], a.instance_type)
    s = score_dir(out_dir, gold)
    t = rec["timings"]
    usd_1k = cost_per_1k_docs(rec["hardware"]["usd_per_h"], t["docs_per_s"])
    scored = {k: v for k, v in s.items() if k != "per_doc"}
    (out_dir / "scores.json").write_text(json.dumps({**scored, "per_doc": s["per_doc"]}, indent=1))
    print(json.dumps({k: v for k, v in s["official"].items() if k != "per_template"}, indent=1))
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
            "prompt": rec["prompt"],
            "decoding": rec["decoding"],
        },
        data_revision=f"fatura:{rec['export']['fatura']}; export_sha256:{rec['export']['sha256']}",
        models=rec["models"],
        hardware=hardware,
        timings=t,
        costs={
            "gpu_usd_per_1k_docs": usd_1k,
            "serving_setup": serving_setup_label(rec["hardware"], rec["serving"]),
        },
        metrics=scored,
        extra={
            "s3_adapter": rec["s3_adapter"],
            "per_doc": s["per_doc"],  # tp/fp/fn + template per doc: every paired rule re-runs from git alone
            "scorer_git_sha": scorer_sha,
            "outputs_dir": str(out_dir),
            "parser": "parse_e11_v1",
            **({"test_guard": receipt_field(tg)} if tg else {}),
            "metric_versions": {**metric_versions(), "metric_status": METRIC_STATUS},
        },
    )
    print("manifest:", write_manifest(m, Path("runs/manifests")))


if __name__ == "__main__":  # pragma: no cover
    main()
