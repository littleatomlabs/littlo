"""score.py — E25 on the laptop: score one gated run, write its manifest and its gate verdict, print the ledger text.
Rules: prereg/E25-fatura2-release-build.yaml. The record formats are fixed: the demo's release check reads
the gate file and manifest exactly as written here (tests/test_e25.py pins them).

What it does:
  1. checks the pulled gated run: kind gated, all 1,400 dev docs (no limit), not a dry-run engine, the laptop's dev export
     hash and doc-ID hash equal the host's;
  2. scores with oi.train.score_fatura.score_dir (f1_fatura_v1, the scorer of the reference runs), and reports the
     prereg's reported_not_gated items: identical raw outputs vs the reference dev run's predictions, unparsable outputs,
     limit hits, per-template F1;
  3. |ΔF1| against the prereg reference (read from the prereg; the reference manifest's own F1 must equal it exactly);
  4. writes the manifest runs/manifests/E25-train-<model>-dev-<YYYYMMDD>-<hhmm>.json (never overwritten; the time is the
     gated run's start) and the gate_verdict_v1 file spec.gate_file_rel(gate, adapter) under the project root
     (never overwritten: E25-ONCE, the first read is final). E25-Q4 is decided on its own bound and its `ships` field
     also needs E25-Q8 PASS for the same adapter, so Q4 is scored only after Q8;
  5. prints the results-ledger row text; the row is appended by hand, with the ID passed here.
--dry-run writes to the folders given instead (never runs/manifests or the real gates folder) and allows a limit.
Usage: python -m oi.e25.score <gated dir> --ledger-row train-R<n> --ref-predictions <reference predictions.jsonl>
       [--project-root ..] [--dry-run --manifests-dir D --gates-dir G]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from oi.e25 import spec


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("gated", type=Path)
    ap.add_argument("--ledger-row", required=True)
    ap.add_argument("--ref-predictions", required=True, type=Path)
    ap.add_argument("--project-root", type=Path, default=spec.CODE_ROOT.parent)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--manifests-dir", type=Path)
    ap.add_argument("--gates-dir", type=Path)
    a = ap.parse_args(argv)
    if a.dry_run != bool(a.manifests_dir and a.gates_dir):
        raise SystemExit(
            "--dry-run needs --manifests-dir and --gates-dir, and only a dry-run may redirect them"
        )
    if not a.dry_run and not a.ledger_row.startswith("train-R"):
        raise SystemExit("--ledger-row must be a train-R<n> row ID")
    return a


def check_infer(rec: dict, dry_run: bool) -> list[str]:
    """Problems with a pulled infer.json for a gated score (unit-tested)."""
    bad = []
    if rec.get("schema") != "e25_infer_v1" or rec.get("kind") != "gated":
        bad.append("not an e25_infer_v1 gated run")
    if not dry_run:
        if rec.get("dry_run") or str(rec.get("engine", {}).get("engine", "")).endswith("dryrun"):
            bad.append("a dry-run engine or flag: never a gated score")
        if rec.get("limit") or rec.get("n_docs") != 1400:
            bad.append(
                f"gated runs score all 1,400 dev docs (n_docs {rec.get('n_docs')}, limit {rec.get('limit')})"
            )
    if rec.get("split") != "dev":
        bad.append("E25 scores dev only")
    return bad


def build_record_path(gated: Path, adapter: str, kind: str) -> Path:
    """The artefact's own build record, pulled beside the gated run: <outputs>/e25/<adapter>/merge.json (merged) or
    gguf.json (GGUF). e25_build.sh copies both there; the gated dir is <outputs>/e25/<model key>/gated."""
    return gated.parent.parent / adapter / ("merge.json" if kind == "merged" else "gguf.json")


def is_hex(v, n: int) -> bool:
    return isinstance(v, str) and len(v) == n and all(c in "0123456789abcdef" for c in v)


def artefact_git_sha(build: dict, art: dict) -> tuple[str | None, list[str]]:
    """(git_sha of the code that BUILT the artefact, problems). Why: a run may resume on newer code after the build
    step (16 Dec: merge at 4d833fc, inference at 0b1ec8e), so the manifest records both shas. The build record must
    match these bytes: for merged, every file (name, sha256); for GGUF, the file's sha256 (unit-tested)."""
    bad = []
    if build.get("schema") not in ("e25_merge_v1", "e25_gguf_v1"):
        bad.append(f"build record schema {build.get('schema')!r} is not e25_merge_v1 / e25_gguf_v1")
    if not is_hex(art.get("sha256"), 64):  # None on both sides must never match
        bad.append(f"artefact sha256 {art.get('sha256')!r} is not 64 hex characters")
    files = build.get("files")
    if art.get("kind") == "merged":
        # The index file can be byte-identical across merges of one base, so it does not pin the shards; the
        # whole folder must match the merge record, file by file (name and sha256)
        def pairs(fs):
            return sorted((f.get("name"), f.get("sha256")) for f in fs) if isinstance(fs, list) else None

        if pairs(files) is None or not pairs(art.get("files")) or pairs(files) != pairs(art.get("files")):
            bad.append("the merge record's files (name, sha256) differ from the merged artefact's")
    else:  # GGUF is one file: its sha256 must be one the gguf record lists
        hashes = (
            {f.get("sha256") for f in files.values() if is_hex(f.get("sha256"), 64)}
            if isinstance(files, dict)
            else set()
        )
        if art.get("sha256") not in hashes:
            bad.append("the build record does not list this artefact's sha256")
    sha = build.get("git_sha")
    if not is_hex(sha, 40):
        bad.append(f"build record git_sha {sha!r} is not a 40-character sha")
        sha = None
    return sha, bad


def identical(pred: Path, ref: Path) -> dict:
    def load(p):
        return {
            (d := json.loads(ln))["doc_id"]: d["raw"]
            for ln in p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }

    a, b = load(pred), load(ref)
    return {
        "n": len(a),
        "identical": sum(int(b.get(k) == v) for k, v in a.items()),
        "ref_sha256": spec.sha256_file(ref),
        "ref_n": len(b),
    }


def verdict(gate: str, diff: float, q8_pass: bool | None) -> tuple[str, bool]:
    """(verdict, ships). The bound decides the gate; Q4 ships only with Q8 PASS (prereg E25-Q4)."""
    v = "pass" if diff <= spec.tolerance(gate) else "fail"
    ships = v == "pass" and (gate != "E25-Q4" or bool(q8_pass))
    return v, ships


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs the dev export and a pulled run
    a = parse(argv)
    from oi.e11.score import parse_e11
    from oi.e22.split import ids_sha256
    from oi.eval.fatura_metrics import METRIC_STATUS
    from oi.eval.manifest import build_manifest, git_sha, make_run_id, write_manifest
    from oi.train.fatura_io import export_dir, read_export
    from oi.train.score_fatura import metric_versions, score_dir

    rec = json.loads((a.gated / "infer.json").read_text())
    bad = check_infer(rec, a.dry_run)
    gold, info = read_export(export_dir(), "dev")
    if rec["export"]["sha256"] != info["files"]["dev"]:
        bad.append("the host used a different dev export than the laptop holds")
    preds = [
        json.loads(ln)
        for ln in (a.gated / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln
    ]
    ids = {p["doc_id"] for p in preds}
    if ids_sha256(sorted(ids)) != rec["doc_ids_sha256"]:
        bad.append("predictions' doc IDs differ from infer.json's")
    build_p = build_record_path(a.gated, rec["adapter"], rec["artefact"]["kind"])
    if build_p.is_file():
        art_sha, why = artefact_git_sha(json.loads(build_p.read_text()), rec["artefact"])
        bad += why
    else:
        art_sha = None
        bad.append(f"no build record {build_p} beside the gated run (pull the whole outputs/e25 folder)")
    if not a.dry_run and not METRIC_STATUS.startswith("confirmed"):
        bad.append(f"metric status {METRIC_STATUS!r}")
    if bad:
        raise SystemExit("refused:\n  " + "\n  ".join(bad))
    if a.dry_run:
        gold = [g for g in gold if g["doc_id"] in ids]
    key, adapter, gate = rec["model"], rec["adapter"], rec["gate"]
    ref = spec.reference(adapter)
    ref_m = json.loads((spec.CODE_ROOT / ref["manifest"]).read_text())
    if ref_m["metrics"]["official"]["f1"]["value"] != ref["dev_f1"]:
        raise SystemExit("the reference manifest's F1 differs from the prereg's reference")
    gates_dir = a.gates_dir or (a.project_root / spec.EXPERIMENT_DIR_REL / "gates")
    q8_pass = None
    if gate == "E25-Q4":
        q8 = gates_dir / f"gate-E25-Q8-{adapter}.json"
        if not q8.is_file():
            raise SystemExit("score E25-Q8 for this adapter before E25-Q4 (Q4 ships only with Q8 PASS)")
        q8_pass = json.loads(q8.read_text())["verdict"] == "pass"
    gate_path = gates_dir / f"gate-{gate}-{adapter}.json"
    if gate_path.exists():
        raise SystemExit(f"{gate_path} exists: the gated score was read already (E25-ONCE)")

    s = score_dir(a.gated, gold)
    f1 = s["official"]["f1"]["value"]
    diff = abs(f1 - ref["dev_f1"])
    v, ships = verdict(gate, diff, q8_pass)
    unparsable = sum(int(parse_e11(p["raw"]) is None) for p in preds)
    same = identical(a.gated / "predictions.jsonl", a.ref_predictions)
    started = datetime.strptime(rec["started"], "%Y-%m-%dT%H:%M:%S")
    run_id = make_run_id(25, "train", spec.run_slug(key), now=started)
    art = rec["artefact"]
    artefact = {
        "kind": art["kind"],
        "quant": art["quant"],
        "file": art["file"],
        "sha256": art["sha256"],
        "bytes": art["bytes"],
    }
    if art["kind"] == "merged":
        artefact["files"] = art["files"]
    else:
        artefact["llama_cpp"] = {
            "tag": rec["llama_cpp"]["tag"],
            "commit": rec["llama_cpp"]["commit"],
            "version_line": rec["llama_cpp"].get("version_line"),
        }
        artefact["server"] = {
            k: rec["server"][k] for k in ("parallel", "batch", "ubatch", "seed", "ctx_total", "ctx_per_slot")
        }
    attempts_file = a.gated.parent / "attempts.jsonl"
    attempts = (
        [json.loads(ln) for ln in attempts_file.read_text().splitlines()] if attempts_file.is_file() else []
    )
    from oi.datalayer.infer_d import SERVING

    m = build_manifest(
        run_id=run_id,
        agent="train",
        config={"split": "dev", "prompt": rec["prompt"], "engine": rec["engine"], "gate": gate},
        data_revision=f"fatura:{rec['export']['fatura']}; export_sha256:{rec['export']['sha256']}",
        models={"base": ref_m["models"]["base"], "revision": ref_m["models"]["revision"], "adapter": adapter},
        hardware=rec["hardware"],
        timings={
            "wall_s": rec["engine"].get("wall_s"),
            "out_tokens": rec["counts"]["out_tokens"],
            "prompt_tokens": rec["counts"]["prompt_tokens_hf"],
        },
        costs={
            "serving_setup": "e25-build (not a cost measurement)",
            "engine_batching": SERVING.get("batching"),
        },
        metrics={k: v2 for k, v2 in s.items() if k != "per_doc"},
        extra={
            "model": key,
            "artefact": artefact,
            "e25": {
                "gate": gate,
                "tolerance": spec.tolerance(gate),
                "reference_manifest": ref["manifest"],
                "reference_dev_f1": ref["dev_f1"],
                "abs_diff_f1": diff,
                "precheck_attempts": attempts,
                "reported_not_gated": {
                    "identical_raw_vs_reference": same,
                    "unparsable": unparsable,
                    "limit_hits": rec["counts"]["limit_hits"],
                    "stop_ids": rec["stop_ids"],
                    # the gated run's own stop counts (stops_on_expected/stops_total, extra-only doc IDs)
                    "stops": rec["checks"]["c"],
                    "token_ids_all_docs": rec["checks"]["a"],
                },
            },
            "per_doc": s["per_doc"],
            "scorer_git_sha": git_sha(),
            "outputs_dir": str(a.gated),
            "parser": "parse_e11_v1",
            "metric_versions": {**metric_versions(), "metric_status": METRIC_STATUS},
            **({"git_sha": rec["git_sha"]} if rec.get("git_sha") else {}),
            "artefact_git_sha": art_sha,  # the code that built the artefact (merge.json / gguf.json); may differ
            **({"dry_run": True} if a.dry_run else {}),
        },
    )
    mdir = a.manifests_dir or (spec.CODE_ROOT / "runs" / "manifests")
    mpath = write_manifest(m, mdir, ledger=not a.dry_run)
    manifest_rel = f"code/runs/manifests/{mpath.name}" if not a.dry_run else str(mpath)
    g = {
        "schema": "gate_verdict_v1",
        "experiment": "E25",
        "gate": gate,
        "model": key,
        "verdict": v,
        "rule": spec.rule_ref(gate),
        "evidence": [manifest_rel, a.ledger_row],
        "artefact_sha256": art["sha256"],
        "abs_diff_f1": diff,
        "tolerance": spec.tolerance(gate),
        "dev_f1": f1,
        "reference_dev_f1": ref["dev_f1"],
        "ships": ships,
        **({"q8_pass": q8_pass} if gate == "E25-Q4" else {}),
        "decided": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "manifest_sha256": hashlib.sha256(mpath.read_bytes()).hexdigest(),
        **({"dry_run": True} if a.dry_run else {}),
    }
    gates_dir.mkdir(parents=True, exist_ok=True)
    with open(gate_path, "x") as fh:  # "x": never overwrite (E25-ONCE)
        fh.write(json.dumps(g, indent=2))
    row = (
        f"| {a.ledger_row} | {started:%Y-%m-%d} | E25 | {run_id} | {gate} {v.upper()} {key}: dev F1 {f1:.4f} vs "
        f"reference {ref['dev_f1']:.4f} (|ΔF1| {diff:.4f} <= {spec.tolerance(gate)}?), identical raw "
        f"{same['identical']}/{same['n']}, unparsable {unparsable}, limit hits {rec['counts']['limit_hits']}; "
        f"artefact sha256 {art['sha256'][:12]}…; gate file {gate_path.name}; ships {ships} |"
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "model": key,
                "gate": gate,
                "verdict": v,
                "ships": ships,
                "dev_f1": f1,
                "abs_diff_f1": diff,
                "manifest": str(mpath),
                "gate_file": str(gate_path),
            },
            indent=1,
        )
    )
    print("LEDGER ROW:", row)


if __name__ == "__main__":  # pragma: no cover
    main()
