"""gate.py — E21 verdicts on the laptop: E21-D (dev, per base X) and E21-T (test, per base X with E21-D PASS).

The rules are prereg/E21-fatura2-base-swap.yaml gates (frozen on main 38c5894). This file only applies them:
- S1: X-stack (3 seeds, per-doc counts averaged over seeds) - raw X: paired template t-interval (oi.eval.fatura_stats via
  oi.train.score_fatura.paired_template_t; 7 dev templates, df 6) lower bound > 0.
- S2: mean of X's 3 seed F1s >= S2_LINE 0.9377 (= A's 5-seed mean - 0.03, checked against A's pinned files), POINT
  ESTIMATE. Beside, never gating: paired template t of X - A (seed-averaged counts), its lower bound vs -0.06 (the D4
  option not chosen), wins/ties out of 7, per-template table.
- S4: oi.e21.slice_guard.guard on the 15 named S4 slices (checked equal to the size rule's eligible set on the data),
  jackknife se, alpha 0.02. Beside every verdict (freeze-check N4): each slice's MDD from the A-vs-A calibration
  (recomputed here from A's pinned files: the same numbers as the calibration run made before E21), X's own 3-seed SD, the template
  bootstrap variance with a label where it is degenerate (N3: a slice in <= 3 dev templates has at most 10 distinct
  template resamples, so its bootstrap is not a usable se; seller_site, 2 templates, is the case the calibration showed).
- Watch table (report-only, D6): gst, amount_tax, gstin, gstin_seller, seller_site, bill_to, date_due, document_id per
  seed for X and A (F1 and tp/fp/fn: gstin_seller has no dev gold, so its F1 is 0 or 1 and only the fp count says how
  often a model writes it), A's range, flag where X's mean < A's worst seed.
- stack-d: the seed with the highest dev F1, exact tie -> lower seed. E21-D PASS = S1 and S2 and S4.
Outputs: <out>/e21d-<x>.json (full report) and <out>/gate-e21d-<x>.json (gate_verdict_v1, read by ops/test_guard.py).
E21-T reads the ONE guarded test pass of X-stack-d (receipt checked by oi.train.fatura_io) and A-v1-f's saved test
predictions (sha256 pinned; re-scored and refused unless F1 and per_doc equal A-v1-f's manifest): S2-test >= 0.951,
S3 $/1k <= 0.593 counted only on serving_ref_v1 (g6e.xlarge). The dev gate refuses an input dir that is not
the run its label claims (M1); the test pass and run_test both refuse an adapter that is not stack-d's (S2).
Usage (laptop, code dir):
  python -m oi.e21.gate dev  <x> --raw DIR --seed 42=DIR --seed 43=DIR --seed 44=DIR --project ROOT --out DIR
  python -m oi.e21.gate test <x> --gate gate-e21d-<x>.json --x-test DIR --x-manifest FILE --a-test DIR --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from oi.e21 import slice_guard as G

S2_LINE = 0.9377  # prereg E21-D S2: A's 5-seed mean 0.9677 - 0.03
S2_BESIDE_LB = -0.06  # reported beside S2 only (not chosen as a gate)
S2_TEST_LINE = 0.951  # prereg E21-T: A-v1-f test 0.981 - 0.03 (run E19-train-e19-a-v1-f-test-20261211-1854)
S3_LINE = 0.593  # prereg E21-T: 1/10 of Sonnet 5.5 3-shot test $/1k 5.93 (run E19-baselines-claudesonnet55-3shot-test-20261211-1412)
S4_SLICES = (  # prereg slices.named, the S4 group (size-rule eligible on dev)
    "field_type:amount_discount",
    "field_type:amount_subtotal",
    "field_type:amount_tax",
    "field_type:amount_total",
    "field_type:buyer",
    "field_type:date_due",
    "field_type:date_issue",
    "field_type:document_id",
    "field_type:gst",
    "field_type:seller_address",
    "field_type:seller_email",
    "field_type:seller_name",
    "field_type:seller_site",
    "group:per_document",
    "group:template_constant",
)
WATCH = ("gst", "amount_tax", "gstin", "gstin_seller", "seller_site", "bill_to", "date_due", "document_id")
SEEDS = (42, 43, 44)
# A-v1-f's one test pass: its manifest is in git; the predictions' sha256 is pinned like A's dev files
# This code never opened or hashed this test-derived file: the sha256 was taken where the pass ran and
# pinned here on 2026-12-12, for code/runs/aws/oi-train/<instance-id>/e19-a-v1-f-test/predictions.jsonl (1,400 lines,
# 656,908 bytes; the copy pulled before teardown and scored for that run). run_test refuses any other bytes.
A_V1F_TEST = {
    "manifest": "runs/manifests/E19-train-e19-a-v1-f-test-20261211-1854.json",
    "predictions": "runs/aws/oi-train/<instance-id>/e19-a-v1-f-test/predictions.jsonl",
    "sha256": "772512d3ef99e2601c0ac354ab70018e1bc266c8bd0fa91e7430d847dd6f5713",
}
BOOT_DEGENERATE_MAX_TEMPLATES = 3


def s1(x: np.ndarray, raw: np.ndarray, templates: list[str]) -> dict[str, Any]:
    """x: [3, docs, 3] per-seed doc counts; raw: [docs, 3]. Lower bound of the paired template t-interval > 0."""
    from oi.train.score_fatura import paired_template_t

    r = paired_template_t(x.mean(axis=0), raw, templates)
    return {"rule": "X-stack - raw X: paired template t lower bound > 0", **r, "pass": bool(r["ci95"][0] > 0)}


def s2(
    x_f1: list[float], a_f1: list[float], x: np.ndarray, a: np.ndarray, templates: list[str]
) -> dict[str, Any]:
    """Point estimate of the 3-seed mean vs S2_LINE; the X - A template interval beside."""
    from oi.train.score_fatura import paired_template_t

    a_mean = float(np.mean(a_f1))
    if abs(a_mean - 0.03 - S2_LINE) > 5e-5:
        raise SystemExit(f"A's 5-seed mean {a_mean:.6f} - 0.03 is not the prereg line {S2_LINE}")
    x_mean = float(np.mean(x_f1))
    beside = paired_template_t(x.mean(axis=0), a.mean(axis=0), templates)
    return {
        "rule": f"X 3-seed mean dev F1 >= {S2_LINE} (point estimate)",
        "x_seed_f1": x_f1,
        "x_mean": x_mean,
        "x_seed_sd": float(np.std(x_f1, ddof=1)),
        "a_mean": a_mean,
        "line": S2_LINE,
        "margin": x_mean - S2_LINE,
        "pass": bool(x_mean >= S2_LINE),
        "beside_x_minus_a_template_t": beside,
        "beside_lb_vs_minus_0_06": {
            "lower": beside["ci95"][0],
            "above": bool(beside["ci95"][0] > S2_BESIDE_LB),
        },
        "claim_wording": "within 3 points of A's 5-seed mean (never 'as good as A')",
    }


def s4(
    x: np.ndarray,
    a: np.ndarray,
    templates: list[str],
    keys: list[str],
    info: dict[str, dict],
    calib: dict[str, Any],
) -> dict[str, Any]:
    """x: [3, docs, slices, 3], a: [5, ...]. Guard on the 15 S4 slices, MDD + X SD + bootstrap label beside."""
    idx = [keys.index(k) for k in S4_SLICES]
    s2a = G.seed_var(a)
    r = G.guard(x, a, templates, s2a, x.shape[0], a.shape[0], G.ALPHA)
    z = NormalDist().inv_cdf(1 - G.ALPHA / 2)
    x_seed = G.f1(x.sum(axis=1))  # [3, slices]
    a_seed = G.f1(a.sum(axis=1))
    rows = {}
    for i, k in zip(idx, S4_SLICES, strict=True):
        nt = info[k]["n_templates"]
        mdd = G.THRESHOLD + z * np.sqrt(calib["tvar_median"][i] + s2a[i] * (1 / 3 + 1 / 5))
        rows[k] = {
            "n_gold": info[k]["n_gold"],
            "n_templates": nt,
            "x_f1": float(G.f1(x.mean(axis=0).sum(axis=0))[i]),
            "a_f1": float(G.f1(a.mean(axis=0).sum(axis=0))[i]),
            "diff": float(r["diff"][i]),
            "se": float(r["se"][i]),
            "upper": float(r["upper"][i]),
            "block": bool(r["block"][i]),
            "mdd_points": float(100 * mdd),
            "x_seed_f1": x_seed[:, i].round(6).tolist(),
            "x_seed_sd": float(x_seed[:, i].std(ddof=1)),
            "a_seed_f1": a_seed[:, i].round(6).tolist(),
            "tvar_jackknife": float(r["tvar"][i]),
            "tvar_bootstrap_beside": float(r["bvar"][i]),
            "bootstrap_note": (
                f"DEGENERATE: {nt} dev templates give at most {_n_resamples(nt)} distinct template resamples; "
                "not a usable se, reported only (the jackknife decides)"
                if nt <= BOOT_DEGENERATE_MAX_TEMPLATES
                else ""
            ),
        }
    blocked = [k for k, v in rows.items() if v["block"]]
    return {
        "rule": "BLOCK if diff + 2.326 se < -0.02 (jackknife tvar + s2_A (1/3 + 1/5)); any block fails S4",
        "alpha": G.ALPHA,
        "calibration_splits_with_any_block": calib["splits_with_any_block"],
        "slices": rows,
        "blocked": blocked,
        "pass": not blocked,
    }


def _n_resamples(n: int) -> int:
    """Distinct multisets of size n drawn from n templates: C(2n - 1, n)."""
    from math import comb

    return comb(2 * n - 1, n)


def watch(x_res: list[list[dict]], a_res: list[list[dict]]) -> dict[str, Any]:
    """Per-seed field F1 for the watch fields; flag where X's mean < A's worst seed."""

    def field_counts(res: list[dict], f: str) -> np.ndarray:
        c = np.zeros(3)
        for r in res:
            if f in r["fields"]:
                c += r["fields"][f]
        return c

    def field_f1(res: list[dict], f: str) -> float:
        return float(G.f1(field_counts(res, f)))

    out = {}
    for f in WATCH:
        xs = [field_f1(r, f) for r in x_res]
        as_ = [field_f1(r, f) for r in a_res]
        out[f] = {
            "x_seed_f1": xs,
            "x_mean": float(np.mean(xs)),
            "a_seed_f1": as_,
            "a_range": [min(as_), max(as_)],
            "flag_x_mean_below_a_worst": bool(np.mean(xs) < min(as_)),
            "x_seed_tp_fp_fn": [field_counts(r, f).astype(int).tolist() for r in x_res],
            "a_seed_tp_fp_fn": [field_counts(r, f).astype(int).tolist() for r in a_res],
            "gated_in_s4": f"field_type:{f}" in S4_SLICES,
        }
    return out


def select_d(x_f1: dict[int, float]) -> int:
    """Best dev F1; exact tie -> lower seed."""
    return min(x_f1, key=lambda s: (-x_f1[s], s))


def verdict(x_key: str, gate: str, passed: bool, rule: str, evidence: list[str]) -> dict[str, Any]:
    return {
        "schema": "gate_verdict_v1",
        "experiment": "E21",
        "gate": gate,
        "model": f"e21-{x_key}-stack-d",
        "verdict": "pass" if passed else "fail",
        "rule": rule,
        "evidence": evidence,
    }


def check_test_adapter(x: str, d: int, adapter: str, s3_adapter: str) -> None:
    """The test pass's adapter must be stack-d's: its path and its S3 label name e21-<x>-stack-s<d>."""
    tag = f"e21-{x}-stack-s{d}"
    if tag not in Path(adapter).parts:
        raise SystemExit(f"adapter {adapter} is not {tag}'s (stack-d seed {d} per gate-e21d-{x}.json)")
    if s3_adapter and f"/{tag}/" not in s3_adapter:
        raise SystemExit(f"OI_ADAPTER_S3 {s3_adapter} does not name {tag} (stack-d seed {d})")


def check_inputs(x: str, seed_dirs: dict[int, Path], raw_dir: Path) -> dict[str, dict]:
    """Each input dir must be the run its label claims, and all four must be distinct runs.

    Refuses unless: seeds are exactly 42/43/44; each infer.json run_tag is the queue's name for that label
    (e21-<x>-stack-s<seed>-dev, raw e21-<x>-raw-3shot-dev); each stack seed's adapter path (and S3 label, if set) names
    its own run; no dir is given twice; no two prediction files are identical. Returns the per-input record
    (dir, run_tag, sha256, adapter, s3_adapter, instance_type) for the report and the verdict file.
    """
    if sorted(seed_dirs) != list(SEEDS):
        raise SystemExit(f"need exactly seeds {SEEDS}, got {sorted(seed_dirs)}")
    dirs: dict[str, Path] = {**{str(s): Path(seed_dirs[s]) for s in SEEDS}, "raw": Path(raw_dir)}
    if len({d.resolve() for d in dirs.values()}) != len(dirs):
        raise SystemExit("the same output dir is given for two inputs")
    out = {}
    for label, d in dirs.items():
        rec = json.loads((d / "infer.json").read_text())
        want = f"e21-{x}-raw-3shot-dev" if label == "raw" else f"e21-{x}-stack-s{label}-dev"
        if rec.get("run_tag") != want:
            raise SystemExit(f"{d}: run_tag {rec.get('run_tag')!r} != {want!r} (the input labelled {label})")
        if label != "raw":
            check_test_adapter(x, int(label), str(rec.get("adapter", "")), str(rec.get("s3_adapter", "")))
        out[label] = {
            "dir": str(d),
            "run_tag": rec["run_tag"],
            "sha256": G.sha256(d / "predictions.jsonl"),
            "adapter": rec.get("adapter", ""),
            "s3_adapter": rec.get("s3_adapter", ""),
            "instance_type": (rec.get("hardware") or {}).get("instance_type", "not recorded"),
        }
    if len({v["sha256"] for v in out.values()}) != len(out):
        raise SystemExit("two inputs have identical predictions (sha256): they are not distinct runs")
    return out


def _read_results(out_dir: Path, gold: list[dict], arm: str, base: str, split: str) -> list[dict]:
    """doc_results (per-field counts) of one E21 output dir, after checking it is the arm/base/split expected."""
    from oi.train.score_fatura import doc_results

    rec = json.loads((out_dir / "infer.json").read_text())
    want = {"schema": "e21_infer_v1", "arm": arm, "base_key": base, "split": split, "limit": 0}
    got = {k: rec.get(k) for k in want}
    if got != want:
        raise SystemExit(f"{out_dir}: infer.json {got} != expected {want}")
    raw = {}
    for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            raw[d["doc_id"]] = d["raw"]
    if set(raw) != {g["doc_id"] for g in gold}:
        raise SystemExit(f"{out_dir}: prediction doc IDs differ from the {split} gold")
    return doc_results(raw, gold)


def run_dev(a: argparse.Namespace) -> None:  # pragma: no cover - needs exports, A's files and E21 outputs
    from oi.data.fatura import TEMPLATE_CONSTANT_FIELDS
    from oi.eval.manifest import git_sha
    from oi.train.fatura_io import export_dir, read_export
    from oi.train.score_fatura import counts

    gold, info = read_export(export_dir(), "dev")
    templates = [g["layout"] for g in gold]
    keys, sinfo = G.slice_keys(gold, TEMPLATE_CONSTANT_FIELDS)
    eligible = tuple(k for k in keys if sinfo[k]["eligible"])
    if sorted(eligible) != sorted(S4_SLICES):
        raise SystemExit(f"eligible slices on this export {eligible} differ from the prereg's S4 list")
    seed_dirs = {int(k): Path(v) for k, v in (s.split("=", 1) for s in a.seed)}
    inputs = check_inputs(a.x, seed_dirs, Path(a.raw))  # M1: before any scoring
    x_res = [_read_results(seed_dirs[s], gold, "stack", a.x, "dev") for s in SEEDS]
    raw_res = _read_results(Path(a.raw), gold, "raw-3shot", a.x, "dev")
    a_res, a_checks = G.load_a(a.project, gold)
    a_hosts = {}
    for seed, v in G.A_SEEDS.items():
        man = json.loads((a.project / "code" / v["manifest"]).read_text())
        a_hosts[str(seed)] = (man.get("hardware") or {}).get(
            "instance_type"
        ) or "not recorded in its manifest"
    xc = np.stack([counts(r) for r in x_res]).astype(float)
    ac = np.stack([counts(r) for r in a_res]).astype(float)
    x_f1 = [float(G.f1(c.sum(axis=0))) for c in xc]
    a_f1 = [float(G.f1(c.sum(axis=0))) for c in ac]
    xs = np.stack([G.doc_slice_counts(r, keys, TEMPLATE_CONSTANT_FIELDS) for r in x_res])
    as_ = np.stack([G.doc_slice_counts(r, keys, TEMPLATE_CONSTANT_FIELDS) for r in a_res])
    elig = np.array([sinfo[k]["eligible"] for k in keys])
    calib = G.calibrate(as_, templates, elig, G.ALPHA)
    r1 = s1(xc, counts(raw_res).astype(float), templates)
    r2 = s2(x_f1, a_f1, xc, ac, templates)
    r4 = s4(xs, as_, templates, keys, sinfo, calib)
    d = select_d(dict(zip(SEEDS, x_f1, strict=True)))
    passed = r1["pass"] and r2["pass"] and r4["pass"]
    a.out.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "e21_gate_dev_v1",
        "prereg": "prereg/E21-fatura2-base-swap.yaml#gates.E21-D",
        "base_key": a.x,
        "code_git_sha": git_sha(),
        "dev_export_sha256": info["files"]["dev"],
        "inputs": {**inputs, "a_checks": a_checks},
        "hosts": {  # read from each infer.json / A manifest, never typed in
            "x": {k: v["instance_type"] for k, v in inputs.items()},
            "a": a_hosts,
        },
        "disclosures": [
            "the recipe was tuned on A (lr, rank, epochs: E02/E12); only the base changes",
            "chat templates differ by base (OLMo default system text, Granite empty system turn): PLAN §4a",
            "S2 false-pass band accepted (ADR-047 D4): P(pass) ~74% at a true mean of 0.945, 50% at 0.938",
        ],
        "S1": r1,
        "S2": r2,
        "S4": r4,
        "watch": watch(x_res, a_res),
        "stack_d_seed": d,
        "verdict": "pass" if passed else "fail",
    }
    rp = a.out / f"e21d-{a.x}.json"
    rp.write_text(json.dumps(report, indent=1))
    v = verdict(a.x, "E21-D", passed, "prereg/E21-fatura2-base-swap.yaml#gates.E21-D", [str(rp)])
    v["stack_d_seed"] = d
    v["stack_d"] = {k: inputs[str(d)][k] for k in ("run_tag", "sha256", "adapter", "s3_adapter")}
    v["inputs"] = {k: {kk: vv[kk] for kk in ("run_tag", "sha256", "s3_adapter")} for k, vv in inputs.items()}
    (a.out / f"gate-e21d-{a.x}.json").write_text(json.dumps(v, indent=1))
    print(
        json.dumps({"S1": r1["pass"], "S2": r2["pass"], "S4": r4["blocked"], "d": d, "verdict": v["verdict"]})
    )


def check_reference_cost(xman: dict) -> float:
    """S3 counts only on serving_ref_v1 (g6e.xlarge, vLLM offline batch); returns $/1k docs."""
    c, hw = xman.get("costs") or {}, xman.get("hardware") or {}
    if c.get("serving_setup") != "reference" or hw.get("instance_type") != "g6e.xlarge":
        raise SystemExit(
            f"S3 needs the reference serving setup on g6e.xlarge; manifest says {c.get('serving_setup')!r} "
            f"on {hw.get('instance_type')!r}"
        )
    return float(c["gpu_usd_per_1k_docs"])


def check_gate_file(x: str, gate: dict) -> int:
    """The E21-D verdict that admitted X-stack-d; returns its stack-d seed."""
    if (gate.get("schema"), gate.get("gate"), gate.get("model"), gate.get("verdict")) != (
        "gate_verdict_v1",
        "E21-D",
        f"e21-{x}-stack-d",
        "pass",
    ):
        raise SystemExit(f"not an E21-D pass verdict for e21-{x}-stack-d")
    d = int(gate["stack_d_seed"])
    if d not in SEEDS:
        raise SystemExit(f"stack_d_seed {d} is not one of {SEEDS}")
    return d


def run_test(a: argparse.Namespace) -> None:  # pragma: no cover - runs only after the guarded test pass
    from oi.train.fatura_io import guarded_test_dir, read_export
    from oi.train.score_fatura import counts, doc_results, paired_template_t, summary

    d = check_gate_file(a.x, json.loads(a.gate.read_text()))
    xrec = json.loads((a.x_test / "infer.json").read_text())
    tg = (xrec.get("test_guard") or {}).get("run_tag")
    if not tg or tg != xrec.get("run_tag") or not tg.startswith(f"e21-{a.x}-stack-d"):
        raise SystemExit("X's test outputs need a test-guard receipt whose run tag is e21-<x>-stack-d...")
    if (
        xrec.get("stack_d_seed") != d
    ):  # S2: the pass ran stack-d's adapter (infer_x checked it before reading test)
        raise SystemExit(f"test pass ran stack_d_seed {xrec.get('stack_d_seed')}, the gate file says {d}")
    check_test_adapter(a.x, d, str(xrec["adapter"]), str(xrec.get("s3_adapter", "")))
    xman = json.loads(a.x_manifest.read_text())
    usd = check_reference_cost(xman)  # S1
    if A_V1F_TEST["sha256"] is None:
        raise SystemExit(
            "A-v1-f's test predictions sha256 is not pinned yet (A_V1F_TEST): pin it from the A-v1-f test pass first"
        )
    if G.sha256(a.a_test / "predictions.jsonl") != A_V1F_TEST["sha256"]:
        raise SystemExit("A-v1-f's test predictions differ from the pinned sha256")
    aman = json.loads((a.code / A_V1F_TEST["manifest"]).read_text())
    gold, _ = read_export(guarded_test_dir(), "test", test_guard_tag=tg)
    templates = [g["layout"] for g in gold]
    x_res = _read_results(a.x_test, gold, "stack", a.x, "test")
    x_sum = summary(x_res, templates, n_boot=10)
    if x_sum["f1"]["value"] != xman["metrics"]["official"]["f1"]["value"]:
        raise SystemExit("X's re-scored test F1 differs from its manifest")
    araw = {
        json.loads(line)["doc_id"]: json.loads(line)["raw"]
        for line in (a.a_test / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    a_res = doc_results(araw, gold)
    a_f1 = summary(a_res, templates, n_boot=10)["f1"]["value"]
    a_doc = [
        {"doc_id": g["doc_id"], "layout": g["layout"], "tp": r["tp"], "fp": r["fp"], "fn": r["fn"]}
        for g, r in zip(gold, a_res, strict=True)
    ]
    if a_f1 != aman["metrics"]["official"]["f1"]["value"] or a_doc != aman["per_doc"]:
        raise SystemExit("A-v1-f's re-scored test F1 or per_doc differs from its manifest")
    x_f1 = x_sum["f1"]["value"]
    ok2, ok3 = x_f1 >= S2_TEST_LINE, usd <= S3_LINE
    beside = paired_template_t(counts(x_res).astype(float), counts(a_res).astype(float), templates)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "e21_gate_test_v1",
        "prereg": "prereg/E21-fatura2-base-swap.yaml#gates.E21-T",
        "base_key": a.x,
        "stack_d_seed": d,
        "inputs": {
            "x_test": {
                "dir": str(a.x_test),
                "sha256": G.sha256(a.x_test / "predictions.jsonl"),
                "run_tag": tg,
            },
            "a_v1_f_test": {
                "dir": str(a.a_test),
                "sha256": A_V1F_TEST["sha256"],
                "manifest": A_V1F_TEST["manifest"],
            },
        },
        "S2_test": {
            "x_f1": x_f1,
            "a_v1_f_f1": a_f1,
            "line": S2_TEST_LINE,
            "margin": x_f1 - S2_TEST_LINE,
            "pass": ok2,
            "beside_x_minus_a_template_t": beside,
            "note_small_margin": abs(x_f1 - S2_TEST_LINE) < 0.005,
        },
        "S3": {"x_usd_per_1k": usd, "line": S3_LINE, "pass": ok3, "serving": "reference (g6e.xlarge)"},
        "verdict": "pass" if ok2 and ok3 else "fail",
    }
    rp = a.out / f"e21t-{a.x}.json"
    rp.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("verdict",)}))


def main(argv: list[str] | None = None) -> None:  # pragma: no cover
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev")
    d.add_argument("x", choices=("b", "granite", "olmo"))
    d.add_argument("--raw", required=True)
    d.add_argument("--seed", action="append", required=True, help="SEED=DIR, three times")
    d.add_argument("--project", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("test")
    t.add_argument("x", choices=("b", "granite", "olmo"))
    for k in ("--gate", "--x-test", "--x-manifest", "--a-test", "--out"):
        t.add_argument(k, type=Path, required=True)
    t.add_argument("--code", type=Path, default=Path("."), help="code dir holding runs/manifests (default .)")
    a = ap.parse_args(argv)
    run_dev(a) if a.cmd == "dev" else run_test(a)


if __name__ == "__main__":  # pragma: no cover
    main()
