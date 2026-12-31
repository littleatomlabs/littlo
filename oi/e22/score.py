"""score.py — score one E22 output dir on the laptop and (with --ledger) write its loop/E22 run manifest.
Why a new file: oi/e21/score.py hard-codes experiment 21 and reads only e21_infer_v1 FATURA2 records;
E22 writes e22_infer_v1 records (sets dev / arriving / test; FATURA2 and DocILE) plus the E21-format raw phi-4 pass.
Nothing that defines a SCORE is new here. Everything is imported unchanged:
  - FATURA2: oi.train.score_fatura.score_dir (f1_fatura_v1; parse_e11_v1), metric_versions, with_instance_type;
    the raw arm's F1 is cross-checked with oi.e21.score.raw_cross_check (the frontier scorer, oi.e19.score), as in E21.
  - DocILE: oi.train.score_docile.score_dir (f1_docile_v1), vendor_index, oi.data.docile.dedup_ids (dev only).
  - manifests: oi.eval.manifest (build_manifest, make_run_id, write_manifest), oi.e21.score.notes_field (--note).
What IS new is the bookkeeping, all refusals before any score is written:
  - gold for 'arriving' = the arriving-eval subset of the TRAIN export (oi.e22.split; the same rows oi.e22.infer read);
    infer.json's doc_ids_sha256 must equal the gold's, and its export sha256 the laptop's export file.
  - every E22 trained run carries its training record into the manifest (oi.e22.gate.train_record: e22_run.json with
    trainable PASS, the arm's pinned docs, rows trained + dropped IDs); a run without it is refused.
  - a ledger run needs the full set (no --limit), a confirmed metric and a named instance type (E16 hardware rule).
  - test outputs need the test-guard receipt (as every scorer here).
Run IDs: E22-loop-<run_tag>-<started>. Usage (laptop, code dir):
  python -m oi.e22.score runs/aws/<host>/<i-…>/<run_tag> [--ledger] [--note TEXT]
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

EXP = 22
AGENT = "loop"
SETS = ("dev", "arriving", "test")
CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def config_for(run_tag: str, configs: Path = CONFIGS) -> dict[str, str]:
    """The run's E22 config block (dataset, arm, base) from its run_tag: <tag>-<set> -> configs/<tag with _>.yaml.
    The raw phi-4 3-shot pass has no training config: e22-<base>-raw-3shot-dev -> arm raw-3shot."""
    m = re.fullmatch(r"(e22[bc]?-[a-z0-9-]+?)-(dev|arriving|test)", run_tag)
    if not m:
        raise SystemExit(f"{run_tag}: not an E22 output run_tag (<tag>-dev|arriving|test)")
    tag, set_ = m.groups()
    raw = re.fullmatch(r"e22-([a-z0-9]+)-raw-3shot", tag)
    if raw:
        return {"tag": tag, "set": set_, "dataset": "fatura", "arm": "raw-3shot", "base": raw.group(1)}
    sd = re.fullmatch(
        r"e22-([a-z0-9]+)-stack-d", tag
    )  # E22-T: the guarded pass of x-stack-d (prereg test_condition)
    if sd:
        if set_ != "test":
            raise SystemExit(f"{run_tag}: x-stack-d runs only on test")
        return {"tag": tag, "set": set_, "dataset": "fatura", "arm": "all", "base": sd.group(1)}
    p = configs / f"{tag.replace('-', '_')}.yaml"
    if not p.is_file():
        raise SystemExit(f"{run_tag}: no config {p.name}")
    block, inside = {}, False
    for line in p.read_text().splitlines():
        if line.startswith("e22:"):
            inside = True
        elif inside and line.startswith("  ") and ":" in line:
            k, v = line.strip().split(":", 1)
            block[k] = v.strip()
        elif inside and line.strip() and not line.startswith(" "):
            break
    return {"tag": tag, "set": set_, **{k: block[k] for k in ("dataset", "arm", "base")}}


def normalise(rec: dict, cfg: dict[str, str]) -> dict[str, Any]:
    """One view of an E22 output record: e22_infer_v1, or the E21-format raw pass (e21_infer_v1, arm raw-3shot)."""
    if rec.get("schema") == "e22_infer_v1":
        set_ = rec["set"]
        checks = {"base_key": cfg["base"], "dataset": cfg["dataset"], "set": cfg["set"]}
        got = {"base_key": rec["base_key"], "dataset": rec["dataset"], "set": set_}
    elif rec.get("schema") == "e21_infer_v1" and rec.get("arm") == "raw-3shot" and cfg["arm"] == "raw-3shot":
        set_ = rec["split"]
        checks = {"base_key": cfg["base"], "set": cfg["set"]}
        got = {"base_key": rec["base_key"], "set": set_}
    else:
        raise SystemExit(f"not an E22 output (schema {rec.get('schema')!r}, arm {rec.get('arm')!r})")
    if got != checks:
        raise SystemExit(f"infer.json {got} does not match its run_tag/config {checks}")
    if set_ not in SETS:
        raise SystemExit(f"unknown set {set_!r}")
    return {**cfg, "set": set_, "export_split": {"arriving": "train"}.get(set_, set_)}


def check_gold(rec: dict, view: dict, gold: list[dict], info: dict) -> None:
    """The laptop's gold must be the rows the host read: same export file and (E22 records) the same doc IDs."""
    from oi.e22 import split as S

    if rec["export"]["sha256"] != info["files"][view["export_split"]]:
        raise SystemExit("the host used a different export file than the laptop holds")
    if rec.get(
        "limit"
    ):  # a --limit run read the first n docs: the export check holds, the full-set doc-ID pin does not
        return
    if "doc_ids_sha256" in rec and rec["doc_ids_sha256"] != S.ids_sha256(sorted(g["doc_id"] for g in gold)):
        raise SystemExit("infer.json doc_ids_sha256 differs from the laptop's gold for this set")


def ledger_refusals(rec: dict, view: dict, metric_status: str) -> list[str]:
    """Why this output may not get a ledger row (empty = it may)."""
    errs = []
    if rec.get("limit"):
        errs.append("ledger rows need the full set (no --limit)")
    if not metric_status.startswith("confirmed"):
        errs.append(f"metric status is {metric_status!r}, not confirmed")
    if rec["hardware"].get("instance_type", "unknown") == "unknown":
        errs.append("infer.json has no instance type: a ledger row must name it (E16 hardware rule)")
    if view["set"] == "test" and not (rec.get("test_guard") or {}).get("run_tag"):
        errs.append("test outputs without a test_guard receipt")
    return errs


def load_gold(
    view: dict, tg: str | None
) -> tuple[list[dict], dict, list[dict] | None]:  # pragma: no cover - exports
    """(gold rows, export info, DocILE train rows for vendor slices or None) for the output's set."""
    from oi.e22 import split as S

    if view["dataset"] == "fatura":
        from oi.train.fatura_io import export_dir, guarded_test_dir, read_export

        if view["set"] == "test":
            gold, info = read_export(guarded_test_dir(), "test", test_guard_tag=tg)
            return gold, info, None
        rows, info = read_export(export_dir(), view["export_split"])
        if view["set"] == "arriving":
            keep = set(S.build_fatura(rows).arriving_eval)
            rows = [r for r in rows if r["doc_id"] in keep]
        return rows, info, None
    from oi.train.docile_io import read_export
    from oi.train.sft import docile_export_dir

    if view["set"] == "test":
        raise SystemExit("E22-C has no test pass")
    train, tinfo = read_export(docile_export_dir("rows"), "train")
    if view["set"] == "arriving":
        keep = set(S.build_docile(train, S.DOCILE_ARRIVING_SHA256_PINNED).arriving_eval)
        return [r for r in train if r["doc_id"] in keep], tinfo, train
    rows, info = read_export(docile_export_dir("rows"), "dev")
    return rows, info, train


def train_source(rec: dict, out_dir: Path, stack_d_dev: str | None) -> Path:
    """Where the training record behind an output dir lives. A test pass runs on its own host (serving_ref_v1), so its
    record is stack-d's: --stack-d-dev must be that seed's dev dir (run_tag e22-<x>-stack-s<d>-dev). Other sets: the
    output dir itself (and --stack-d-dev is refused)."""
    if rec.get("set") != "test":
        if stack_d_dev:
            raise SystemExit("--stack-d-dev belongs to the test pass only")
        return Path(out_dir)
    if not stack_d_dev:
        raise SystemExit("a test pass needs --stack-d-dev (stack-d's dev dir, for its training record)")
    want = f"e22-{rec['base_key']}-stack-s{rec['stack_d_seed']}-dev"
    got = json.loads((Path(stack_d_dev) / "infer.json").read_text()).get("run_tag")
    if got != want:
        raise SystemExit(f"--stack-d-dev holds {got}, not {want}")
    return Path(stack_d_dev)


def _names_id(text: str, ids: set[str]) -> bool:
    """text is an ID, or ends in ':<id>' / '=<id>' (a slice key such as 'layout:<id>')."""
    return text in ids or any(text.endswith((f":{i}", f"={i}")) for i in ids)


def _id_leaks(obj: Any, ids: set[str], docs: set[str], parent: str = "") -> list[str]:
    """Every place an arriving cluster ID or doc ID still appears: any dict key that is one or ends in ':<id>' /
    '=<id>' (per_template-style dicts, 'layout:<id>' slices), any scalar under a layout/cluster key,
    any string that names one."""
    out: list[str] = []
    both = ids | docs
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            if _names_id(ks, both):
                out.append(f"{parent}.{ks}")
            if ("layout" in ks or "cluster" in ks) and not isinstance(v, (dict, list)) and str(v) in ids:
                out.append(f"{parent}.{ks}={v}")
            out += _id_leaks(v, ids, docs, ks)
    elif isinstance(obj, list):
        for v in obj:
            out += _id_leaks(v, ids, docs, parent)
    elif isinstance(obj, str) and _names_id(
        obj, docs
    ):  # a cluster ID as a value is caught above (layout/cluster key)
        out.append(f"{parent}:{obj}")
    return out


def docile_arriving_positional(s: dict[str, Any], arriving: list[str]) -> dict[str, Any]:
    """DocILE arriving cluster IDs never enter git, and a manifest is committed. An arriving
    doc ID names its cluster to anyone holding DocILE, so both go positional: layout -> 'arriving#NN' (position in the
    pinned sorted cluster list, as in the headroom file) and doc_id -> 'doc#NNN' (position in the sorted doc IDs of
    this output). Refuses a cluster outside the pinned list, and any ID left anywhere in the scores."""
    from oi.e22 import split as S

    if S.ids_sha256(arriving) != S.DOCILE_ARRIVING_SHA256_PINNED:
        raise SystemExit("arriving list is not the pinned one")
    pos = {c: f"arriving#{i:02d}" for i, c in enumerate(arriving)}
    docs = sorted({r["doc_id"] for r in s["per_doc"]})
    dpos = {d: f"doc#{i:03d}" for i, d in enumerate(docs)}
    if any(str(r["layout"]) not in pos for r in s["per_doc"]):
        raise SystemExit("arriving scores hold a layout outside the pinned arriving list")
    out = {
        **s,
        "per_doc": [
            {**r, "doc_id": dpos[r["doc_id"]], "layout": pos[str(r["layout"])]} for r in s["per_doc"]
        ],
        "per_doc_keys": "arriving#NN = position in the pinned sorted arriving cluster list; doc#NNN = position in "
        "this output's sorted doc IDs; IDs stay off git (inbox 027)",
        "arriving_sha256": S.DOCILE_ARRIVING_SHA256_PINNED,
    }
    leaks = _id_leaks(out, set(arriving), set(docs))
    if leaks:
        raise SystemExit(f"arriving IDs left in the scores: {leaks[:5]}")
    return out


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs the exports
    from oi.e21.score import notes_field, raw_cross_check

    ap = argparse.ArgumentParser()
    ap.add_argument("outputs")
    ap.add_argument("--ledger", action="store_true")
    ap.add_argument("--note", action="append", default=[], help="provenance note (repeatable)")
    ap.add_argument(
        "--stack-d-dev", default=None, help="test pass only: stack-d's dev output dir (its training record)"
    )
    from oi.e22.gate import _project_arg

    _project_arg(ap)  # DocILE arriving: the laptop-only pinned cluster list
    a = ap.parse_args(argv)
    notes = notes_field(a.note)

    from oi.eval.manifest import (
        build_manifest,
        git_sha,
        make_run_id,
        receipt_field,
        serving_setup_label,
        write_manifest,
    )
    from oi.infer.local import cost_per_1k_docs

    out_dir = Path(a.outputs)
    rec = json.loads((out_dir / "infer.json").read_text())
    view = normalise(rec, config_for(rec["run_tag"]))
    tg = (rec.get("test_guard") or {}).get("run_tag")
    if view["set"] == "test" and not tg:
        raise SystemExit("test outputs without a test_guard receipt in infer.json: refusing to score")
    if tg and receipt_field(tg) != rec["test_guard"]:
        raise SystemExit("the laptop's test-guard receipt differs from the one the host used")
    gold, info, train_rows = load_gold(view, tg)
    if rec.get("limit"):
        gold = gold[: rec["limit"]]
    check_gold(rec, view, gold, info)
    train = None
    if view["arm"] != "raw-3shot":
        from oi.e22.gate import train_record

        train = train_record(
            train_source(rec, out_dir, a.stack_d_dev), view["dataset"], view["arm"], view["base"]
        )
    itype = rec["hardware"].get("instance_type", "unknown")
    if view["dataset"] == "fatura":
        from oi.eval.fatura_metrics import METRIC_STATUS
        from oi.train.score_fatura import metric_versions, score_dir, with_instance_type

        s = score_dir(out_dir, gold)
        mv = {**metric_versions(), "metric_status": METRIC_STATUS}
        cross = (
            raw_cross_check(out_dir, gold, s["official"]["f1"]["value"])
            if view["arm"] == "raw-3shot"
            else None
        )
        hw = {k: v for k, v in rec["hardware"].items() if k != "instance_type"}
        hardware = with_instance_type(hw, itype) if itype != "unknown" else rec["hardware"]
    else:
        from oi.data.docile import dedup_ids
        from oi.eval.docile_metrics import METRIC_STATUS, METRIC_VERSIONS
        from oi.train.score_docile import score_dir, vendor_index

        dedup = set(dedup_ids("dev")) if view["set"] == "dev" else set()
        s = score_dir(out_dir, gold, dedup, vendor_index(train_rows))
        s.pop("_results")
        if view["set"] == "arriving":
            from oi.e22.gate import arriving_docile

            # free text cannot be scanned for short numeric IDs without false hits
            if a.note:
                raise SystemExit("--note is refused on DocILE arriving runs: notes could carry arriving IDs")

            s = docile_arriving_positional(s, arriving_docile(Path(a.project)))
        mv = {**METRIC_VERSIONS, "metric_status": METRIC_STATUS}
        cross, hardware = None, rec["hardware"]
    if a.ledger:
        errs = ledger_refusals(rec, view, METRIC_STATUS)
        if errs:
            raise SystemExit("; ".join(errs))
    t = rec["timings"]
    usd_1k = cost_per_1k_docs(rec["hardware"]["usd_per_h"], t["docs_per_s"])
    scored = {k: v for k, v in s.items() if k != "per_doc"}
    (out_dir / "scores.json").write_text(json.dumps({**scored, "per_doc": s["per_doc"]}, indent=1))
    print(
        json.dumps(
            {k: v for k, v in s["official"].items() if k not in ("per_template", "per_layout")}, indent=1
        )
    )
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
    if view["dataset"] == "fatura":
        from oi.train.prompt_fatura import PROMPT_VERSION
    else:
        from oi.train.prompt_docile import PROMPT_VERSION
    m = build_manifest(
        run_id=run_id,
        agent=AGENT,
        config={
            "arm": view["arm"],
            "base_key": view["base"],
            "dataset": view["dataset"],
            "set": view["set"],
            "config_tag": view["tag"],
            "adapter": rec["adapter"],
            "prompt": rec.get("prompt", PROMPT_VERSION),
            "decoding": rec["decoding"],
            **({"shots": rec["shots"]} if "shots" in rec else {}),
        },
        data_revision=f"{view['dataset']}:{view['export_split']}; export_sha256:{rec['export']['sha256']}",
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
            "doc_ids_sha256": rec.get("doc_ids_sha256"),
            "scorer_git_sha": scorer_sha,
            "outputs_dir": str(out_dir),
            **({"parser": "parse_e11_v1"} if view["dataset"] == "fatura" else {}),
            **({"e19_score_f1_cross_check": cross} if cross is not None else {}),
            **({"train_record": train} if train else {}),
            **({"test_guard": receipt_field(tg)} if tg else {}),
            "metric_versions": mv,
            **notes,
        },
    )
    print("manifest:", write_manifest(m, Path("runs/manifests")))


if __name__ == "__main__":  # pragma: no cover
    main()
