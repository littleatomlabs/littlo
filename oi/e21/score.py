"""score.py — score one E21 output dir on the laptop and (with --ledger) write its loop/E21 run manifest.

Why not oi.train.score_fatura.main (unchanged): it writes agent "train" and needs the instance type typed in.
Everything that defines the SCORE is imported unchanged: score_fatura.score_dir (f1_fatura_v1 confirmed by the lead;
parse_e11_v1; template statistics from oi.eval.fatura_stats; per_doc tp/fp/fn kept in the manifest so every paired rule
re-runs from git), metric_versions, with_instance_type (the recorded price must be that instance type's price).
One scorer (prereg metric.scorer): the stack arm is scored with score_fatura; the raw arm's F1 is ALSO computed with
oi.e19.score.score (the frontier scorer) and refused unless both agree, so raw X and Sonnet 3-shot are scored
by the same code.
The instance type comes from infer.json (oi.datalayer.infer_d.instance_type, IMDS); a ledger run refuses "unknown".
Test outputs need the test-guard receipt (as score_fatura). Usage (laptop, code dir):
  python -m oi.e21.score runs/aws/<host>/<run_tag> [--ledger]
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

EXP = 21
AGENT = "loop"


def raw_cross_check(out_dir: Path, gold: list[dict], f1_value: float) -> float:
    """oi.e19.score.score F1 on the same raws; SystemExit unless it equals score_fatura's."""
    from oi.e19.score import score

    by_id = {}
    for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            by_id[d["doc_id"]] = d["raw"]
    exs = [SimpleNamespace(layout=g["layout"], target=g["target"]) for g in gold]
    m, _ = score([by_id.get(g["doc_id"], "") for g in gold], exs)
    if abs(m["f1"]["value"] - f1_value) > 1e-12:
        raise SystemExit(
            f"oi.e19.score F1 {m['f1']['value']} != score_fatura F1 {f1_value}: scorers disagree"
        )
    return m["f1"]["value"]


def notes_field(notes: list[str]) -> dict:
    """Manifest `extra.notes` from --note (repeatable): a provenance remark about how the run was produced, e.g. the
    2026-12-12 sync-slip note. Why a field and not a hand edit: manifests are never edited after writing, so the note must
    be in the manifest from the start. Notes never change a metric. Empty or blank notes are refused (a typo must not
    write a manifest with an empty note); no notes = no key, so older manifests and note-less runs are unchanged."""
    if any(not n.strip() for n in notes):
        raise SystemExit("refusing: --note is blank")
    return {"notes": [n.strip() for n in notes]} if notes else {}


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs the train/dev exports
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs")
    ap.add_argument("--ledger", action="store_true")
    ap.add_argument(
        "--note", action="append", default=[], help="provenance note for extra.notes (repeatable)"
    )
    a = ap.parse_args(argv)
    notes = notes_field(a.note)  # refuse a blank note before any scoring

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
    from oi.train.score_fatura import metric_versions, score_dir, with_instance_type

    out_dir = Path(a.outputs)
    rec = json.loads((out_dir / "infer.json").read_text())
    if rec.get("schema") != "e21_infer_v1":
        raise SystemExit(f"{out_dir}: not an E21 output (schema {rec.get('schema')!r})")
    tg = (rec.get("test_guard") or {}).get("run_tag")
    if rec["split"] == "test" and not tg:
        raise SystemExit("test outputs without a test_guard receipt in infer.json: refusing to score")
    src = guarded_test_dir() if rec["split"] == "test" else export_dir()
    gold, info = read_export(src, rec["split"], test_guard_tag=tg)
    if tg and receipt_field(tg) != rec["test_guard"]:
        raise SystemExit("the laptop's test-guard receipt differs from the one the host used")
    if rec["export"]["sha256"] != info["files"][rec["split"]]:
        raise SystemExit("the host used a different export file than the laptop holds")
    if rec["limit"]:
        gold = gold[: rec["limit"]]
    itype = rec["hardware"].get("instance_type", "unknown")
    if a.ledger:
        if rec["limit"]:
            raise SystemExit("ledger rows need the full dev split (or the one guarded test pass)")
        if not METRIC_STATUS.startswith("confirmed"):
            raise SystemExit(f"metric status is {METRIC_STATUS!r}; f1_fatura_v1 not confirmed on this commit")
        if itype == "unknown":
            raise SystemExit("infer.json has no instance type: a ledger row must name it (E16 hardware rule)")
    hw = {k: v for k, v in rec["hardware"].items() if k != "instance_type"}
    hardware = with_instance_type(hw, itype) if itype != "unknown" else rec["hardware"]
    s = score_dir(out_dir, gold)
    f1v = s["official"]["f1"]["value"]
    cross = raw_cross_check(out_dir, gold, f1v) if rec["arm"] == "raw-3shot" else None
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
        EXP, AGENT, rec["run_tag"], now=datetime.strptime(rec["started"], "%Y-%m-%dT%H:%M:%S")
    )
    m = build_manifest(
        run_id=run_id,
        agent=AGENT,
        config={
            "arm": rec["arm"],
            "base_key": rec["base_key"],
            "split": rec["split"],
            "adapter": rec["adapter"],
            "prompt": rec["prompt"],
            "decoding": rec["decoding"],
            **({"shots": rec["shots"]} if "shots" in rec else {}),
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
            "per_doc": s["per_doc"],
            "scorer_git_sha": scorer_sha,
            "outputs_dir": str(out_dir),
            "parser": "parse_e11_v1",
            **({"e19_score_f1_cross_check": cross} if cross is not None else {}),
            **({"test_guard": receipt_field(tg)} if tg else {}),
            "metric_versions": {**metric_versions(), "metric_status": METRIC_STATUS},
            **notes,
        },
    )
    print("manifest:", write_manifest(m, Path("runs/manifests")))


if __name__ == "__main__":  # pragma: no cover
    main()
