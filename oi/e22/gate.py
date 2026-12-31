"""gate.py — E22 gates on the laptop, from saved predictions: E22-A (A1, D) and the loop gates (headroom, L1-L4).
prereg/E22-fatura2-swap-replication.yaml, E22-fatura2-layout-loop-pilot.yaml, E22-docile-layout-loop.yaml.

Why each rule (the E22 preregs and options R2.1/R2.2):
  headroom  H = arriving layouts whose a0 3-seed mean F1 < 0.98 (per seed: that layout's pooled F1; then the mean);
            fewer than 4 (B) / 8 (C) -> "NO HEADROOM: inconclusive", L1/L2/L4 not judged. Fixed before any update arm.
  L1        u-new - u-rand over H, paired layout t lower bound > 0 (seed-averaged per-doc counts first).
  L2        u-new - a0 over H on B's group:per_document / C's line-item part (f1_docile_v1 li_ counts), lower bound > 0.
  L3 (B)    S4g (oi.e22.slice_guard) u-new-20 vs a0 on dev, 3 vs 3, s2 = E19 A's 5-seed per-slice variance (transfer
            [ASSUMED]; a0's own SD beside), no block; and u-new-20's dev mean >= a0's dev mean - 0.01.
  L3 (C)    report only: dev F1 and per-field-type diffs u-new-5 vs a0 with n gold, and the paired layout t.
  L4 (B)    granite-u-new-20 - granite0 over H_g (granite0's own headroom set), lower bound > 0 (no random control).
  E22-A1    granite 5 seeds: E21's S2 line on the 5-seed mean; S4g 5 vs 5.  E22-D: E21's S1, S2 and S4g 3 vs 5.
  verdict    gate_verdict_v1 for ops/test_guard.py from an E22-D e22_swap_v1 report, as E21's
            gate-e21d-<x>.json: re-reads the 3 seed dirs (run_tag e22-<x>-stack-sNN-dev, adapter path names that run,
            distinct prediction files) and records stack-d's run_tag, sha256, adapter, S3 adapter. Never overwrites.
The paired interval is oi.eval.fatura_stats.paired_template_t (the one implementation), with layouts as the units.
Every verdict carries the gst line (GST_LINE) verbatim where S4g is used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from oi.e22 import slice_guard as SG
from oi.eval.fatura_stats import paired_template_t

H_LINE = 0.98
MIN_H = {"fatura": 4, "docile": 8}
DEV_MARGIN = 0.01  # L3 (B): u-new-20 dev mean >= a0 dev mean - 0.01


def f1(c: np.ndarray) -> np.ndarray:
    """F1 over the last axis (tp, fp, fn); 1.0 where there is nothing to find or predict."""
    c = np.asarray(c, dtype=float)
    d = 2 * c[..., 0] + c[..., 1] + c[..., 2]
    return np.where(d == 0, 1.0, 2 * c[..., 0] / np.where(d == 0, 1, d))


def layout_seed_f1(x: np.ndarray, labels: list) -> dict[str, list[float]]:
    """x: [seeds, docs, 3] -> {layout: [per-seed pooled F1]}."""
    lab = np.array([str(v) for v in labels])
    return {t: f1(x[:, lab == t].sum(axis=1)).tolist() for t in sorted(set(lab))}


def headroom(a0: np.ndarray, labels: list, dataset: str) -> dict[str, Any]:
    """The headroom set H from a0's arriving-eval counts [seeds, docs, 3]."""
    per = {t: float(np.mean(v)) for t, v in layout_seed_f1(a0, labels).items()}
    h = sorted((t for t, v in per.items() if v < H_LINE), key=lambda t: (len(t), t))
    return {
        "rule": f"H = arriving layouts with a0 {a0.shape[0]}-seed mean F1 < {H_LINE}; need >= {MIN_H[dataset]}",
        "per_layout_a0_mean": per,
        "H": h,
        "H_sorted_by": "(name length, name): natural order for TemplateN names and numeric cluster IDs",
        "n_H": len(h),
        "enough": len(h) >= MIN_H[dataset],
        "verdict": None if len(h) >= MIN_H[dataset] else "NO HEADROOM: inconclusive",
    }


DOCILE_LIST = "experiments/E22-december-options/docile-arriving-clusters.json"  # laptop only, never in git


def arriving_docile(project: Path) -> list[str]:
    """The 20 pinned arriving DocILE cluster IDs (sorted, as str) from the laptop-only list; refuses unless the list's
    sha256 equals oi.e22.split's pin."""
    from oi.e22 import split as S

    ids = [str(c) for c in sorted(json.loads((Path(project) / DOCILE_LIST).read_text())["clusters"])]
    if S.ids_sha256(ids) != S.DOCILE_ARRIVING_SHA256_PINNED:
        raise SystemExit(
            f"{DOCILE_LIST}: sha256 {S.ids_sha256(ids)} != pinned {S.DOCILE_ARRIVING_SHA256_PINNED}"
        )
    return ids


def positional(h: dict[str, Any], arriving: list[str]) -> dict[str, Any]:
    """The DocILE headroom file must go to git but the cluster IDs must not, so
    clusters are keyed 'arriving#NN' = their position in the pinned sorted list, with the pin beside."""
    from oi.e22 import split as S

    if S.ids_sha256(arriving) != S.DOCILE_ARRIVING_SHA256_PINNED:
        raise SystemExit("arriving list is not the pinned one")
    pos = {c: f"arriving#{i:02d}" for i, c in enumerate(arriving)}
    unknown = [k for k in h["per_layout_a0_mean"] if str(k) not in pos]
    if unknown or any(str(c) not in pos for c in h["H"]):
        raise SystemExit("headroom holds a cluster outside the pinned arriving list")
    return {
        **h,
        "per_layout_a0_mean": {
            pos[str(k)]: v for k, v in sorted(h["per_layout_a0_mean"].items(), key=lambda kv: pos[str(kv[0])])
        },
        "H": sorted(pos[str(c)] for c in h["H"]),
        "H_sorted_by": "position in the pinned arriving list",
        "keys": "arriving#NN = position NN in the pinned sorted arriving cluster list; IDs stay off git (inbox 027)",
        "arriving_sha256": S.DOCILE_ARRIVING_SHA256_PINNED,
    }


def from_positional(h: dict[str, Any], arriving: list[str]) -> dict[str, Any]:
    """The inverse, on the laptop: positions back to cluster IDs. Refuses unless the file names the pin and the
    laptop list hashes to it."""
    from oi.e22 import split as S

    if (
        h.get("arriving_sha256") != S.DOCILE_ARRIVING_SHA256_PINNED
        or S.ids_sha256(arriving) != h["arriving_sha256"]
    ):
        raise SystemExit("headroom file / laptop arriving list do not match the pinned sha256")

    def back(k: str) -> str:
        if not (k.startswith("arriving#") and k[9:].isdigit() and int(k[9:]) < len(arriving)):
            raise SystemExit(f"bad positional key {k!r}")
        return arriving[int(k[9:])]

    return {
        **h,
        "per_layout_a0_mean": {back(k): v for k, v in h["per_layout_a0_mean"].items()},
        "H": sorted((back(k) for k in h["H"]), key=lambda t: (len(t), t)),  # headroom()'s natural order
    }


DOC_BOOT_NOTE = "document bootstrap: ignores cluster correlation (reported beside; never decides)"


def doc_bootstrap_beside(x: np.ndarray, y: np.ndarray, labels: list, h: list[str]) -> dict[str, Any]:
    """Prereg E22-docile-layout-loop metric.ci: "document bootstrap beside, never deciding".
    The same docs and seed-averaged counts as `lift`, resampled by document with oi.eval.bootstrap.paired_bootstrap_f1
    (the one paired implementation; 10,000 draws, rng 0): pooled micro-F1 difference and its 95% interval. No pass
    field: run_loop's verdict reads L1/L2 only."""
    from oi.eval.bootstrap import paired_bootstrap_f1

    lab = np.array([str(v) for v in labels])
    m = np.isin(lab, h)
    if m.sum() == 0:
        raise ValueError("no docs in H")
    r = paired_bootstrap_f1(x.mean(axis=0)[m], y.mean(axis=0)[m])
    return {
        "n_docs": int(m.sum()),
        "diff": r["diff"],
        "ci95": [r["ci_lo"], r["ci_hi"]],
        "p_two_sided": r["p_two_sided"],
        "note": DOC_BOOT_NOTE,
    }


def lift(x: np.ndarray, y: np.ndarray, labels: list, h: list[str], rule: str) -> dict[str, Any]:
    """Paired layout t of F1(x) - F1(y) over the layouts in h; seed-averaged per-doc counts first. PASS: lower > 0."""
    lab = np.array([str(v) for v in labels])
    m = np.isin(lab, h)
    if m.sum() == 0:
        raise ValueError("no docs in H")
    r = paired_template_t(x.mean(axis=0)[m], y.mean(axis=0)[m], lab[m].tolist())
    return {"rule": rule, **r, "pass": bool(r["ci95"][0] > 0)}


def l3_fatura(
    xu: np.ndarray,
    x0: np.ndarray,
    xu_all: np.ndarray,
    x0_all: np.ndarray,
    templates: list[str],
    keys: list[str],
    eligible: np.ndarray,
    s2_a: np.ndarray,
) -> dict[str, Any]:
    """B's L3: S4g u-new-20 vs a0 on dev (3 vs 3, s2 from E19 A), plus the dev mean rule.
    xu/x0: [3, docs, slices, 3] slice counts; xu_all/x0_all: [3, docs, 3] all-field counts."""
    r = SG.guard(xu, x0, templates, keys, eligible, s2_a)
    seed_u, seed_0 = f1(xu.sum(axis=1)), f1(x0.sum(axis=1))  # [3, slices]
    mean_u, mean_0 = float(f1(xu_all.sum(axis=1)).mean()), float(f1(x0_all.sum(axis=1)).mean())
    blocked = [keys[j] for j in np.flatnonzero(r["block"])]
    return {
        "rule": "S4g (R0|P1|P3x) u-new-20 vs a0, 3 vs 3, s2 = E19 A 5-seed variance; and dev mean >= a0 - 0.01",
        "p3x_bound_3v3": SG.p3x_bound(3, 3),
        "blocked": blocked,
        "by_path": {k: [keys[j] for j in np.flatnonzero(r[k])] for k in ("R0", "P1", "P3x")},
        "a0_seed_sd_beside": dict(zip(keys, seed_0.std(axis=0, ddof=1).round(6).tolist(), strict=True)),
        "u_seed_sd_beside": dict(zip(keys, seed_u.std(axis=0, ddof=1).round(6).tolist(), strict=True)),
        "dev_mean": {
            "u_new_20": mean_u,
            "a0": mean_0,
            "margin": DEV_MARGIN,
            "ok": mean_u >= mean_0 - DEV_MARGIN,
        },
        "gst_line": SG.GST_LINE,
        "pass": bool(not blocked and mean_u >= mean_0 - DEV_MARGIN),
    }


def gst_cells(x: np.ndarray, a: np.ndarray, templates: list[str], keys: list[str]) -> dict[str, Any]:
    """D4: X's per-template gst cell F1 per seed beside A's per-seed range. Descriptive only."""
    if "field_type:gst" not in keys:
        return {}
    j = keys.index("field_type:gst")
    names, xt = SG.per_seed_templates(x, templates)
    _, at = SG.per_seed_templates(a, templates)
    gold = at[0, :, j, 0] + at[0, :, j, 2]
    out = {}
    for t, n in enumerate(names):
        if gold[t] >= SG.CELL_MIN_GOLD:
            av = f1(at[:, t, j])
            out[n] = {
                "x_seed_f1": f1(xt[:, t, j]).round(3).tolist(),
                "a_range": [float(av.min()), float(av.max())],
            }
    return {"line": SG.GST_LINE, "descriptive_only": True, "cells": out}


def train_record(infer_dir: Path, dataset: str, arm: str, base: str) -> dict[str, Any]:
    """The training record behind one E22 output dir: <tag>-train/e22_run.json must exist with
    trainable_check PASS and, for arms other than 'all', the arm's pinned doc count and sha256 (oi.e22.configs); sft's
    train_summary.json gives the rows actually trained and the IDs dropped over the token limit, which must add up."""
    import re

    from oi.e22.configs import DOC_COUNTS, DOCS

    tag = re.sub(r"-(arriving|dev)$", "", json.loads((infer_dir / "infer.json").read_text())["run_tag"])
    tdir = infer_dir.parent / f"{tag}-train"
    try:
        run = json.loads((tdir / "e22_run.json").read_text())
        summ = json.loads((tdir / "train_summary.json").read_text())
    except FileNotFoundError as err:
        raise SystemExit(
            f"{tdir}: no training record ({err.filename}): the E22 hooks may not have run"
        ) from err
    want = {"schema": "e22_run_v1", "arm": arm, "base": base, "dataset": dataset}
    got = {k: run.get(k) for k in want}
    if got != want:
        raise SystemExit(f"{tdir}: e22_run.json {got} != expected {want}")
    if run.get("trainable_check") != "PASS":
        raise SystemExit(f"{tdir}: trainable_check {run.get('trainable_check')} is not PASS")
    if arm.startswith("u-"):
        try:
            started = json.loads((tdir / "e22_started.json").read_text())
        except FileNotFoundError as err:
            raise SystemExit(
                f"{tdir}: no e22_started.json (needed for the headroom committed-before check)"
            ) from err
    n_train, dropped = int(summ["n_train_docs"]), list(summ.get("dropped_over_tokens") or [])
    out = {"tag": tag, "trainable": run["trainable"]["total"], "n_train": n_train, "dropped": dropped}
    if arm.startswith("u-"):
        out["started"] = started
    if arm != "all":
        exp = [DOC_COUNTS[(dataset, arm)], DOCS[(dataset, arm)]]
        if run.get("docs") != exp:
            raise SystemExit(f"{tdir}: docs {run.get('docs')} != the arm's pinned {exp}")
        if n_train + len(dropped) != exp[0]:
            raise SystemExit(f"{tdir}: trained {n_train} + dropped {len(dropped)} != {exp[0]} docs")
        out["docs"] = exp
    return out


CODE_REPO = Path(__file__).resolve().parents[2]


def headroom_commit(path: Path, starts: list[dict], repo: Path = CODE_REPO) -> dict[str, Any]:
    """H must have been fixed before any update arm trained. Refuses unless the headroom file is
    tracked in git, unchanged against HEAD, last committed before the earliest update-arm start (e22_started.json), and
    that commit is an ancestor of the code sha every update run used. Returns what it checked (for the gate output)."""
    import subprocess
    from datetime import datetime

    def git(*a: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True)

    try:
        rel = str(Path(path).resolve().relative_to(Path(repo).resolve()))
    except ValueError as err:
        raise SystemExit(f"{path} is not inside the code repo {repo}") from err
    if git("ls-files", "--error-unmatch", rel).returncode:
        raise SystemExit(f"{rel} is not tracked in git: H must be committed before the update arms")
    if git("diff", "--quiet", "HEAD", "--", rel).returncode:
        raise SystemExit(f"{rel} differs from HEAD: H was changed after its commit")
    sha, when = git("log", "-1", "--format=%H %cI", "--", rel).stdout.split()
    if not starts:
        raise SystemExit("no update-arm start records")
    t_commit = datetime.fromisoformat(when)
    earliest = min(datetime.fromisoformat(s["started_utc"]) for s in starts)
    if not t_commit < earliest:
        raise SystemExit(
            f"{rel} last committed {when}, not before the earliest update-arm start {earliest.isoformat()}"
        )
    shas = sorted({s.get("git_sha", "") for s in starts})
    for g in shas:
        if not g or g.endswith("-dirty"):
            raise SystemExit(f"an update run has code sha '{g}': cannot show it held the committed H")
        if git("merge-base", "--is-ancestor", sha, g).returncode:
            raise SystemExit(f"headroom commit {sha[:12]} is not in the code {g[:12]} an update run used")
    return {
        "file": rel,
        "commit": sha,
        "committed": when,
        "earliest_update_start_utc": earliest.isoformat(),
        "update_run_code_shas": shas,
        "rule": "tracked, unchanged vs HEAD, committed before the earliest update-arm start, ancestor of every run's code",
    }


def smoke_phi4(train_dir: Path) -> dict[str, Any]:
    """smoke_phi4 (prereg): e22_run.json PASS with exactly 111,411,200 trainable on phi-4, 800 docs x 1 epoch = 50
    optimizer steps finished (train_summary present); s/step recorded to re-check the 6.5 h/seed envelope."""
    from oi.e22.bases import BASES

    try:
        run = json.loads((train_dir / "e22_run.json").read_text())
        summ = json.loads((train_dir / "train_summary.json").read_text())
    except FileNotFoundError as err:
        raise SystemExit(f"{train_dir}: smoke record missing ({err.filename})") from err
    cfg = summ.get("config", {})
    checks = {
        "base_phi4": run.get("base") == "phi4" and cfg.get("base_model") == BASES["phi4"].model,
        "trainable_pass": run.get("trainable_check") == "PASS",
        "trainable_111411200": run.get("trainable", {}).get("total") == BASES["phi4"].expect_trainable,
        "steps_50": summ.get("n_train_docs") == 800
        and cfg.get("epochs") == 1
        and cfg.get("grad_accum") == 16,
    }
    steps = 800 // 16
    return {
        "schema": "e22_smoke_phi4_v1",
        "checks": checks,
        "pass": all(checks.values()),
        "train_wall_s": summ.get("train_wall_s"),
        "s_per_step": (summ["train_wall_s"] / steps) if summ.get("train_wall_s") else None,
        "note": "this file is reported before wave A-1 starts; the queue refuses A-1 without pass",
    }


def equal_rows(new: dict[int, dict], rand: dict[int, dict]) -> dict[str, Any]:
    """S2: per seed, u-new and u-rand trained on the same number of rows (C's 599 by construction is checked here)."""
    rows = {s: [new[s]["n_train"], rand[s]["n_train"]] for s in sorted(new)}
    bad = {s: r for s, r in rows.items() if r[0] != r[1]}
    if bad:
        raise SystemExit(f"u-new and u-rand trained on different row counts: {bad}")
    return {
        "rows_per_seed": rows,
        "dropped": {s: [new[s]["dropped"], rand[s]["dropped"]] for s in sorted(new)},
    }


def outcome_b(h: dict, l1: dict | None, l2: dict | None, l3: dict) -> str:
    """B's pre-registered wording (prereg gates.outcome wording); FAIL names exactly one reason, in the order given."""
    if not h["enough"]:
        return "NO HEADROOM: inconclusive"
    if not l1["pass"]:
        return "FAIL (ii): lift beyond random data on the templates with headroom NOT SHOWN (pilot power about 0.37)"
    if not l2["pass"]:
        return "FAIL (iii): lift only on template-constant fields"
    if not l3["pass"]:
        return "FAIL (iv): dev regression"
    return "PASS (pilot)"


def outcome_c(h: dict, l1: dict | None, l2: dict | None) -> str:
    """C's pre-registered wording."""
    if not h["enough"]:
        return "NO HEADROOM: inconclusive"
    if not l1["pass"]:
        return "FAIL (ii): lift beyond random data not shown"
    if not l2["pass"]:
        return "FAIL (iii): lift only on header fields"
    return "PASS"


def read_outputs(out_dir: Path, base: str, dataset: str, set_: str, gold_ids: list[str]) -> dict[str, str]:
    """{doc_id: raw} of one E22 output dir after checking infer.json names the expected base/dataset/set, no limit,
    and exactly the gold docs (sha256 of the sorted IDs)."""
    from oi.e22.split import ids_sha256

    rec = json.loads((out_dir / "infer.json").read_text())
    want = {"schema": "e22_infer_v1", "base_key": base, "dataset": dataset, "set": set_, "limit": 0}
    got = {k: rec.get(k) for k in want}
    if got != want:
        raise SystemExit(f"{out_dir}: infer.json {got} != expected {want}")
    if rec["doc_ids_sha256"] != ids_sha256(sorted(gold_ids)):
        raise SystemExit(f"{out_dir}: doc_ids_sha256 differs from the {set_} gold")
    raw = {}
    for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            raw[d["doc_id"]] = d["raw"]
    if set(raw) != set(gold_ids):
        raise SystemExit(f"{out_dir}: prediction doc IDs differ from the gold")
    return raw


# ---------------------------------------------------------------- CLI (laptop; needs the exports and the run outputs)


def _seed_dirs(items: list[str]) -> dict[int, Path]:
    d = {int(k.removeprefix("s")): Path(v) for k, v in (x.split("=", 1) for x in items)}
    if sorted(d) != [42, 43, 44]:
        raise SystemExit(f"need seeds 42/43/44, got {sorted(d)}")
    if len({p.resolve() for p in d.values()}) != 3:
        raise SystemExit("the same dir is given for two seeds")
    return d


def _gold(dataset: str, set_: str) -> list[dict]:  # pragma: no cover - needs the exports
    from oi.e22 import split as S

    if dataset == "fatura":
        from oi.train.fatura_io import export_dir, read_export

        rows = read_export(export_dir(), "train" if set_ == "arriving" else "dev")[0]
        keep = set(S.build_fatura(rows).arriving_eval) if set_ == "arriving" else None
    else:
        from oi.train.docile_io import read_export
        from oi.train.sft import docile_export_dir

        rows = read_export(docile_export_dir("rows"), "train" if set_ == "arriving" else "dev")[0]
        keep = (
            set(S.build_docile(rows, S.DOCILE_ARRIVING_SHA256_PINNED).arriving_eval)
            if set_ == "arriving"
            else None
        )
    return [r for r in rows if keep is None or r["doc_id"] in keep]


def _results(dataset: str, dirs: dict[int, Path], base: str, set_: str, gold: list[dict]) -> list[list[dict]]:
    if dataset == "fatura":
        from oi.train.score_fatura import doc_results
    else:
        from oi.train.score_docile import doc_results
    ids = [g["doc_id"] for g in gold]
    return [doc_results(read_outputs(dirs[s], base, dataset, set_, ids), gold) for s in sorted(dirs)]


def _counts(dataset: str, res: list[list[dict]], part: str = "") -> np.ndarray:
    if dataset == "fatura":
        from oi.train.score_fatura import counts

        return np.stack([counts(r) for r in res]).astype(float)
    from oi.train.score_docile import counts as dc

    return np.stack([dc(r, part) for r in res]).astype(float)


def run_headroom(a) -> dict:  # pragma: no cover - needs exports + outputs
    gold = _gold(a.dataset, "arriving")
    res = _results(a.dataset, _seed_dirs(a.a0), a.base, "arriving", gold)
    h = headroom(_counts(a.dataset, res), [g["layout"] for g in gold], a.dataset)
    h["inputs"] = {"a0": a.a0, "base": a.base, "dataset": a.dataset}
    return positional(h, arriving_docile(a.project)) if a.dataset == "docile" else h


UPDATE_ARMS = {"fatura": ("u-new-5", "u-new-20", "u-rand-20"), "docile": ("u-new-5", "u-rand-5")}


def update_starts(dataset: str, train: dict[str, dict]) -> list[dict]:
    """H must be fixed before EVERY update arm of the dataset trained (FATURA's u-new-5 trains first,
    so it sets the earliest start), not only the two arms L1 compares. Refuses unless every update arm has 3 seeds."""
    missing = [n for n in UPDATE_ARMS[dataset] if len(train.get(n, {})) != 3]
    if missing:
        raise SystemExit(f"headroom check needs every {dataset} update arm's 3 seeds; missing: {missing}")
    return [r["started"] for n in UPDATE_ARMS[dataset] for r in train[n].values()]


def run_loop(a) -> dict:  # pragma: no cover - needs exports + outputs
    from oi.data.fatura import TEMPLATE_CONSTANT_FIELDS
    from oi.e21 import slice_guard as G

    h_file = json.loads(Path(a.headroom).read_text())
    h = from_positional(h_file, arriving_docile(a.project)) if a.dataset == "docile" else h_file
    gold = _gold(a.dataset, "arriving")
    labels = [g["layout"] for g in gold]
    k = "20" if a.dataset == "fatura" else "5"
    arms = {"a0": a.a0, f"u-new-{k}": a.unew, f"u-rand-{k}": a.urand}
    res = {n: _results(a.dataset, _seed_dirs(v), a.base, "arriving", gold) for n, v in arms.items()}
    c = {n: _counts(a.dataset, r) for n, r in res.items()}
    train = {
        n: {s: train_record(d, a.dataset, n, a.base) for s, d in _seed_dirs(v).items()}
        for n, v in arms.items()
    }
    out: dict[str, Any] = {"headroom": h_file, "inputs": arms, "train_records": train}
    out["equal_rows"] = equal_rows(train[f"u-new-{k}"], train[f"u-rand-{k}"])
    if a.dataset == "fatura":  # u-new-5 is not an L-check input, but it is an update arm
        if not a.unew5:
            raise SystemExit(
                "--unew5 (FATURA u-new-5, 3 seeds) is needed for the headroom committed-before check"
            )
        train["u-new-5"] = {
            s: train_record(d, "fatura", "u-new-5", a.base) for s, d in _seed_dirs(a.unew5).items()
        }
    out["headroom_commit"] = headroom_commit(Path(a.headroom), update_starts(a.dataset, train))
    if not h["enough"]:
        out["verdict"] = "NO HEADROOM: inconclusive"
        return out
    out["L1"] = lift(
        c[f"u-new-{k}"], c[f"u-rand-{k}"], labels, h["H"], "u-new - u-rand over H: lower bound > 0"
    )
    if a.dataset == "fatura":
        keys, _ = G.slice_keys(gold, TEMPLATE_CONSTANT_FIELDS)
        j = keys.index("group:per_document")
        pd = {
            n: np.stack([G.doc_slice_counts(x, keys, TEMPLATE_CONSTANT_FIELDS)[:, j] for x in r])
            for n, r in res.items()
        }
        out["L2"] = lift(
            pd["u-new-20"], pd["a0"], labels, h["H"], "u-new-20 - a0 on group:per_document over H"
        )
    else:
        li = {n: _counts("docile", r, "li_") for n, r in res.items()}
        out["L2"] = lift(
            li["u-new-5"], li["a0"], labels, h["H"], "u-new-5 - a0 on the line-item part (li_) over H"
        )
        out["doc_bootstrap_beside"] = {
            "L1": doc_bootstrap_beside(c["u-new-5"], c["u-rand-5"], labels, h["H"]),
            "L2": doc_bootstrap_beside(li["u-new-5"], li["a0"], labels, h["H"]),
        }
    dev = _gold(a.dataset, "dev")
    dl = [g["layout"] for g in dev]
    dres = {
        n: _results(a.dataset, _seed_dirs(v), a.base, "dev", dev)
        for n, v in (("a0", a.a0_dev), ("u", a.unew_dev))
    }
    if a.dataset == "fatura":
        keys, info = G.slice_keys(dev, TEMPLATE_CONSTANT_FIELDS)
        el = np.array([info[q]["eligible"] for q in keys])
        sc = {
            n: np.stack([G.doc_slice_counts(x, keys, TEMPLATE_CONSTANT_FIELDS) for x in r])
            for n, r in dres.items()
        }
        a_res, a_checks = G.load_a(Path(a.project), dev)
        s2 = G.seed_var(np.stack([G.doc_slice_counts(x, keys, TEMPLATE_CONSTANT_FIELDS) for x in a_res]))
        out["L3"] = l3_fatura(
            sc["u"], sc["a0"], _counts("fatura", dres["u"]), _counts("fatura", dres["a0"]), dl, keys, el, s2
        )
        out["L3"]["a_checks"] = a_checks
        if a.granite0 and a.granite_unew:
            hg = json.loads(Path(a.headroom_granite).read_text())
            g0 = _counts("fatura", _results("fatura", _seed_dirs(a.granite0), "granite", "arriving", gold))
            gu = _counts(
                "fatura", _results("fatura", _seed_dirs(a.granite_unew), "granite", "arriving", gold)
            )
            for n, v in (("a0", a.granite0), ("u-new-20", a.granite_unew)):
                train[f"granite-{n}"] = {
                    s: train_record(d, "fatura", n, "granite") for s, d in _seed_dirs(v).items()
                }
            out["headroom_granite_commit"] = headroom_commit(
                Path(a.headroom_granite), [r["started"] for r in train["granite-u-new-20"].values()]
            )
            if hg["enough"]:
                out["L4"] = lift(
                    gu, g0, labels, hg["H"], "granite-u-new-20 - granite0 over H_g (no random control)"
                )
                out["L4"]["wording"] = (
                    "the same correction log lifts granite (3 seeds)"
                    if out["L4"]["pass"]
                    else "lift on granite not shown (pilot power)"
                )
            else:
                out["L4"] = {"verdict": "NO HEADROOM on granite: L4 not judged"}
        out["verdict"] = outcome_b(h, out["L1"], out["L2"], out["L3"])
    else:
        from oi.train.score_docile import field_type_slices

        u, z = _counts("docile", dres["u"]), _counts("docile", dres["a0"])
        out["L3_report_only"] = {
            "dev_f1": {"u_new_5": f1(u.sum(axis=1)).tolist(), "a0": f1(z.sum(axis=1)).tolist()},
            "paired_layout_t": paired_template_t(u.mean(axis=0), z.mean(axis=0), [str(x) for x in dl]),
            "field_types": {
                "u_new_5": [field_type_slices(r) for r in dres["u"]],
                "a0": [field_type_slices(r) for r in dres["a0"]],
            },
        }
        out["verdict"] = outcome_c(h, out["L1"], out["L2"])
    return out


def run_swap(a) -> dict:  # pragma: no cover - needs the dev export, A's files and the outputs
    """E22-A1 (granite, seeds 42-46, dev only) or E22-D (phi4, seeds 42-44 + raw 3-shot)."""
    from oi.data.fatura import TEMPLATE_CONSTANT_FIELDS
    from oi.e21 import gate as E21
    from oi.e21 import slice_guard as G
    from oi.train.score_fatura import doc_results

    gold = _gold("fatura", "dev")
    ids = [g["doc_id"] for g in gold]
    templates = [g["layout"] for g in gold]
    keys, sinfo = G.slice_keys(gold, TEMPLATE_CONSTANT_FIELDS)
    if sorted(k for k in keys if sinfo[k]["eligible"]) != sorted(E21.S4_SLICES):
        raise SystemExit("eligible dev slices differ from the prereg's S4 list")
    want = (42, 43, 44, 45, 46) if a.x == "granite" else (42, 43, 44)
    dirs = {int(k.removeprefix("s")): Path(v) for k, v in (x.split("=", 1) for x in a.seed)}
    if tuple(sorted(dirs)) != want or len({d.resolve() for d in dirs.values()}) != len(want):
        raise SystemExit(f"need distinct dirs for seeds {want}")
    x_res = []
    for s_ in want:
        rec = json.loads((dirs[s_] / "infer.json").read_text())
        if (
            rec.get("schema") == "e21_infer_v1"
        ):  # granite s42-s44 are E21's dev passes (their run manifests are in runs/manifests/)
            if a.x != "granite" or s_ > 44 or rec.get("run_tag") != f"e21-granite-stack-s{s_}-dev":
                raise SystemExit(f"{dirs[s_]}: an E21 dir is allowed only for granite s42-s44")
            x_res.append(E21._read_results(dirs[s_], gold, "stack", "granite", "dev"))
        else:
            train_record(dirs[s_], "fatura", "all", a.x)  # M1c: trainable PASS, hooks ran
            x_res.append(doc_results(read_outputs(dirs[s_], a.x, "fatura", "dev", ids), gold))
    a_res, a_checks = G.load_a(Path(a.project), gold)
    xc, ac = _counts("fatura", x_res), _counts("fatura", a_res)
    x_f1 = [float(f1(c.sum(axis=0))) for c in xc]
    a_f1 = [float(f1(c.sum(axis=0))) for c in ac]
    xs = np.stack([G.doc_slice_counts(r, keys, TEMPLATE_CONSTANT_FIELDS) for r in x_res])
    as_ = np.stack([G.doc_slice_counts(r, keys, TEMPLATE_CONSTANT_FIELDS) for r in a_res])
    el = np.array([sinfo[k]["eligible"] for k in keys])
    g = SG.guard(xs, as_, templates, keys, el, G.seed_var(as_))
    s4g = {
        "rule": "S4g = R0 | P1 | P3x (oi/e22/slice_guard.py), kx vs 5 A seeds",
        "kx": len(want),
        "blocked": [keys[j] for j in np.flatnonzero(g["block"])],
        "by_path": {k: [keys[j] for j in np.flatnonzero(g[k])] for k in ("R0", "P1", "P3x")},
        "diff": {keys[j]: float(g["diff"][j]) for j in np.flatnonzero(el)},
        "lost_a_cells": SG.lost_reference_cells(as_, templates, keys, el),
        "gst": gst_cells(xs, as_, templates, keys),
    }
    s4g["pass"] = not s4g["blocked"]
    out: dict[str, Any] = {
        "gate": "E22-A1" if a.x == "granite" else "E22-D",
        "base_key": a.x,
        "S2": E21.s2(x_f1, a_f1, xc, ac, templates),
        "S4g": s4g,
        "a_checks": a_checks,
        "disclosures": [
            SG.GST_LINE,
            "the recipe was tuned on A (lr, rank, epochs: E02/E12); only the base changes",
        ],
    }
    if a.x == "granite":
        out["note"] = (
            "dev statement only: granite's test claim stays the single E21 s44 pass; no granite test in E22"
        )
        out["verdict"] = "pass" if out["S2"]["pass"] and s4g["pass"] else "fail"
    else:
        raw = E21._read_results(Path(a.raw), gold, "raw-3shot", a.x, "dev")
        out["S1"] = E21.s1(xc, _counts("fatura", [raw])[0], templates)
        out["stack_d_seed"] = E21.select_d(dict(zip(want, x_f1, strict=True)))
        out["verdict"] = "pass" if out["S1"]["pass"] and out["S2"]["pass"] and s4g["pass"] else "fail"
    return out


# ---- E22-T (prereg gates.E22-T: this analysis is fixed and reviewed before any test number exists)

PREREG = "prereg/E22-fatura2-swap-replication.yaml"


def e22t_texts(prereg: dict) -> dict[str, Any]:
    """The words E22-T must carry, taken verbatim from the frozen prereg (never retyped): the CLAIM sentence, the fused
    qkv disclosure, the guard's measured power, and A's per-template gst ranges (for the check below)."""
    import re

    rule = next(g["rule"] for g in prereg["gates"] if str(g["id"]).startswith("E22-T"))
    claim = re.search(r'S3: "([^"]+)"', rule)
    fused = re.search(r'for phi-4 "([^"]+)"', rule)
    ranges = {
        t: (float(lo), float(hi)) for t, lo, hi in re.findall(r"(Template\d+) ([0-9.]+)-([0-9.]+)", rule)
    }
    if not (claim and fused and len(ranges) == 3):
        raise SystemExit(f"{PREREG}: E22-T rule text not as frozen (claim / fused-qkv / gst ranges)")
    trainable = " ".join(str(prereg["comparators"].get("trainable_parameters", "")).split())
    disclosure = " ".join(str(prereg["guard"].get("disclosure", "")).split())
    p1 = (
        disclosure[disclosure.find("Also stated: ") + len("Also stated: ") :]
        if "Also stated: " in disclosure
        else ""
    )
    if "Stated beside every swap claim" not in trainable or not p1.startswith(
        "P1 ignores X's own seed variance"
    ):
        raise SystemExit(f"{PREREG}: trainable_parameters / guard.disclosure text not as frozen")
    return {
        "claim": claim.group(1),
        "fused_qkv": fused.group(1),
        "power": " ".join(str(prereg["guard"]["power"]).split()),
        "trainable_parameters": trainable,  # stated beside every swap claim
        "p1_disclosure": p1,  # guard.disclosure's "Also stated"
        "gst_ranges": ranges,
    }


def e22t_report(
    x: str,
    gate_file: dict,
    d_report: dict,
    xrec: dict,
    xman: dict,
    x_f1: float,
    a_f1: float,
    usd: float,
    beside: dict,
    texts: dict,
    x_sha256: str = "",
) -> dict[str, Any]:
    """E22-T for x-stack-d from its single guarded test pass. Refuses unless every input is the run its label claims.
    S2-test x test F1 >= 0.951 (point) and S3 $/1k on serving_ref_v1 <= 0.593 (both E21-T's lines, oi.e21.gate). CLAIM iff
    E22-D PASS (gate file) and S2-test and S3, with the gst line verbatim; beside it, descriptive only: x's per-seed dev
    gst cells vs A's 5-seed ranges, the guard's power, the tuned-on-A and fused-qkv disclosures."""
    from oi.e21 import gate as E21

    model = f"e22-{x}-stack-d"
    if (
        gate_file.get("schema"),
        gate_file.get("experiment"),
        gate_file.get("gate"),
        gate_file.get("model"),
    ) != (
        "gate_verdict_v1",
        "E22",
        "E22-D",
        model,
    ) or gate_file.get("verdict") != "pass":
        raise SystemExit(f"not an E22-D pass verdict for {model}")
    d = int(gate_file["stack_d_seed"])
    if d not in (42, 43, 44) or d_report.get("stack_d_seed") != d or d_report.get("verdict") != "pass":
        raise SystemExit("gate file / E22-D report disagree on stack_d_seed or the report is not a pass")
    if (d_report.get("schema"), d_report.get("gate"), d_report.get("base_key")) != (
        "e22_swap_v1",
        "E22-D",
        x,
    ):
        raise SystemExit(f"not the E22-D report for {x}")
    if GST_LINE not in d_report.get("disclosures", []):
        raise SystemExit("the E22-D report lacks the gst line")
    tg = (xrec.get("test_guard") or {}).get("run_tag")
    if not tg or tg != xrec.get("run_tag") or not tg.startswith(model):
        raise SystemExit(f"test outputs need a test-guard receipt whose run tag is {model}...")
    if (xrec.get("schema"), xrec.get("set"), xrec.get("base_key"), xrec.get("dataset")) != (
        "e22_infer_v1",
        "test",
        x,
        "fatura",
    ) or xrec.get("limit"):
        raise SystemExit("not a full FATURA2 test pass of this base")
    if xrec.get("stack_d_seed") != d:
        raise SystemExit(f"test pass ran stack_d_seed {xrec.get('stack_d_seed')}, the gate file says {d}")
    tag = f"e22-{x}-stack-s{d}"
    if tag not in Path(str(xrec.get("adapter", ""))).parts or f"/{tag}/" not in str(
        xrec.get("s3_adapter", "")
    ):
        raise SystemExit(f"test adapter {xrec.get('adapter')} / {xrec.get('s3_adapter')} is not {tag}'s")
    if xman.get("run_id", "").find(tg) < 0 or xman["metrics"]["official"]["f1"]["value"] != x_f1:
        raise SystemExit("the TEST manifest is not this pass, or its F1 differs from the re-scored F1")
    cells = (d_report.get("S4g") or {}).get("gst", {}).get("cells", {})
    if sorted(cells) != sorted(texts["gst_ranges"]):
        raise SystemExit("the E22-D report's gst cells are not the prereg's three templates")
    for t, (lo, hi) in texts["gst_ranges"].items():
        if [round(v, 3) for v in cells[t]["a_range"]] != [lo, hi] or len(cells[t]["x_seed_f1"]) != 3:
            raise SystemExit(f"{t}: A's gst range {cells[t]['a_range']} is not the prereg's {lo}-{hi}")
    ok2, ok3 = x_f1 >= E21.S2_TEST_LINE, usd <= E21.S3_LINE
    claim = ok2 and ok3  # E22-D PASS is checked above
    return {
        "schema": "e22_gate_test_v1",
        "prereg": f"{PREREG}#gates.E22-T",
        "base_key": x,
        "model": model,
        "stack_d_seed": d,
        "inputs": {
            "x_test": {
                "run_tag": tg,
                "adapter": xrec["adapter"],
                "s3_adapter": xrec["s3_adapter"],
                "sha256": x_sha256,  # as E21-T
            },
            "x_manifest": xman["run_id"],
            "a_v1_f_test": {"sha256": E21.A_V1F_TEST["sha256"], "manifest": E21.A_V1F_TEST["manifest"]},
        },
        "S2_test": {
            "x_f1": x_f1,
            "a_v1_f_f1": a_f1,
            "line": E21.S2_TEST_LINE,
            "margin": x_f1 - E21.S2_TEST_LINE,
            "pass": ok2,
            "beside_x_minus_a_template_t": beside,
            "note_small_margin": abs(x_f1 - E21.S2_TEST_LINE) < 0.005,
        },
        "S3": {"x_usd_per_1k": usd, "line": E21.S3_LINE, "pass": ok3, "serving": "reference (g6e.xlarge)"},
        "verdict": "pass" if claim else "fail",
        "claim": {"holds": claim, "text": texts["claim"] if claim else None, "gst_line": GST_LINE},
        "beside_descriptive_only": {
            "gst_cells_dev": cells,
            "guard_power": texts["power"],
            "tuned_on_a": "the recipe was tuned on A (lr, rank, epochs: E02/E12); only the base changes",
            "fused_qkv": texts["fused_qkv"],
            "trainable_parameters": texts["trainable_parameters"],
            "p1_disclosure": texts["p1_disclosure"],
            "e22d_s2_false_pass_band": f"E22-D's S2 is a point estimate; E21's false-pass band: {FALSE_PASS_BAND}",
        },
    }


def run_test(a) -> dict:  # pragma: no cover - runs only after the guarded test pass
    import yaml

    from oi.e21 import gate as E21
    from oi.e21 import slice_guard as SG21
    from oi.train.fatura_io import guarded_test_dir, read_export
    from oi.train.score_fatura import counts, doc_results, paired_template_t, summary

    xrec = json.loads((a.x_test / "infer.json").read_text())
    tg = (xrec.get("test_guard") or {}).get("run_tag")
    xman = json.loads(a.x_manifest.read_text())
    usd = E21.check_reference_cost(xman)
    if SG21.sha256(a.a_test / "predictions.jsonl") != E21.A_V1F_TEST["sha256"]:
        raise SystemExit("A-v1-f's test predictions differ from the pinned sha256")
    aman = json.loads((CODE_REPO / E21.A_V1F_TEST["manifest"]).read_text())
    gold, _ = read_export(guarded_test_dir(), "test", test_guard_tag=tg)
    templates = [g["layout"] for g in gold]
    x_res = doc_results(read_outputs(a.x_test, a.x, "fatura", "test", [g["doc_id"] for g in gold]), gold)
    x_f1 = summary(x_res, templates, n_boot=10)["f1"]["value"]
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
    beside = paired_template_t(counts(x_res).astype(float), counts(a_res).astype(float), templates)
    texts = e22t_texts(yaml.safe_load((CODE_REPO / PREREG).read_text()))
    return e22t_report(
        a.x,
        json.loads(a.gate.read_text()),
        json.loads(a.d_report.read_text()),
        xrec,
        xman,
        x_f1,
        a_f1,
        usd,
        beside,
        texts,
        SG21.sha256(a.x_test / "predictions.jsonl"),
    )


def find_project(start: Path) -> Path | None:
    """The project root = the nearest ancestor holding CLAUDE.md, a marker file of the authors'
    private project folder (from code/ or a worktree, worktrees/code-<id>/).
    None in any other clone (e.g. the FATURA2 release): then the CLI needs --project; no silent fallback."""
    return next((p for p in Path(start).resolve().parents if (p / "CLAUDE.md").is_file()), None)


PROJECT = find_project(Path(__file__))


def _project_arg(parser) -> None:
    """--project defaults to PROJECT when found, else it is required."""
    if PROJECT is None:
        parser.add_argument("--project", required=True, help="project root (no CLAUDE.md ancestor found)")
    else:
        parser.add_argument("--project", default=str(PROJECT))


GST_LINE = "gst is not guarded against whole-template losses: A itself loses every gst template on some seed"
# E22-D's S2 is "point; E21's false-pass band disclosed" (prereg/E22-fatura2-swap-replication.yaml gates.E22-D); the
# band's wording, verbatim from prereg/E21-fatura2-base-swap.yaml (lines 104-105):
FALSE_PASS_BAND = (
    "The lead accepted S2's false-pass band knowingly (P(pass) about 74% at a true mean of 0.945, 50% at 0.938, "
    "6% at 0.920, normal model, SD 0.020)."
)


def gate_verdict(report: dict, report_path: str, x: str, seed_dirs: dict[int, Path]) -> dict[str, Any]:
    """gate_verdict_v1 (ops/test_guard.py check_gate) from an E22-D swap report. Refuses unless the report is E22-D for x
    and each seed dir is that seed's own run (as E21 check_inputs)."""
    import hashlib

    if report.get("schema") != "e22_swap_v1" or report.get("gate") != "E22-D" or report.get("base_key") != x:
        raise SystemExit(f"{report_path}: not an E22-D swap report for {x}")
    if report.get("verdict") not in ("pass", "fail"):
        raise SystemExit(f"{report_path}: verdict {report.get('verdict')!r}")
    if GST_LINE not in report.get("disclosures", []):
        raise SystemExit(f"{report_path}: the gst line (GST_LINE) is missing from the report's disclosures")
    if sorted(seed_dirs) != [42, 43, 44] or len({d.resolve() for d in seed_dirs.values()}) != 3:
        raise SystemExit("need three distinct dirs for seeds 42, 43, 44")
    inputs: dict[str, dict] = {}
    for s, d in sorted(seed_dirs.items()):
        rec = json.loads((d / "infer.json").read_text())
        tag = f"e22-{x}-stack-s{s}"
        if rec.get("run_tag") != f"{tag}-dev" or rec.get("set") != "dev" or rec.get("base_key") != x:
            raise SystemExit(f"{d}: run {rec.get('run_tag')!r} is not {tag}-dev")
        if tag not in Path(rec["adapter"]).parts or (
            rec.get("s3_adapter") and f"/{tag}/" not in rec["s3_adapter"]
        ):
            raise SystemExit(f"{d}: adapter {rec['adapter']} / {rec.get('s3_adapter')} is not {tag}'s")
        inputs[str(s)] = {
            "run_tag": rec["run_tag"],
            "sha256": hashlib.sha256((d / "predictions.jsonl").read_bytes()).hexdigest(),
            "adapter": rec["adapter"],
            "s3_adapter": rec.get("s3_adapter", ""),
        }
    if len({v["sha256"] for v in inputs.values()}) != 3:
        raise SystemExit("two seed dirs hold identical predictions")
    d = int(report["stack_d_seed"])
    return {
        "schema": "gate_verdict_v1",
        "experiment": "E22",
        "gate": "E22-D",
        "model": f"e22-{x}-stack-d",
        "verdict": report["verdict"],
        "rule": "prereg/E22-fatura2-swap-replication.yaml#gates.E22-D",
        "evidence": [report_path],
        "disclosures": [
            *report["disclosures"],
            f"S2 is a point estimate; E21's false-pass band (prereg/E21-fatura2-base-swap.yaml): {FALSE_PASS_BAND}",
        ],
        "stack_d_seed": d,
        "stack_d": inputs[str(d)],
        "inputs": {k: {kk: v[kk] for kk in ("run_tag", "sha256", "s3_adapter")} for k, v in inputs.items()},
    }


def main(argv: list[str] | None = None) -> None:  # pragma: no cover
    import argparse

    from oi.eval.manifest import git_sha

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("headroom")
    p.add_argument("--dataset", choices=sorted(MIN_H), required=True)
    p.add_argument("--base", default="a")
    p.add_argument("--a0", nargs=3, required=True, metavar="sNN=DIR")
    _project_arg(p)
    p.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("loop")
    q.add_argument("--dataset", choices=sorted(MIN_H), required=True)
    q.add_argument("--base", default="a")
    q.add_argument("--headroom", required=True)
    for f in ("a0", "unew", "urand", "a0-dev", "unew-dev"):
        q.add_argument(f"--{f}", nargs=3, required=True, metavar="sNN=DIR")
    q.add_argument(
        "--unew5", nargs=3, default=None, metavar="sNN=DIR", help="FATURA u-new-5 (any set; train records)"
    )
    q.add_argument("--granite0", nargs=3, default=None)
    q.add_argument("--granite-unew", nargs=3, default=None)
    q.add_argument("--headroom-granite", default=None)
    _project_arg(q)
    q.add_argument("--out", type=Path, required=True)
    w = sub.add_parser("swap")
    w.add_argument("--x", choices=("granite", "phi4"), required=True)
    w.add_argument("--seed", nargs="+", required=True, metavar="sNN=DIR")
    w.add_argument("--raw", default=None, help="raw 3-shot dev dir (phi4)")
    _project_arg(w)
    w.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("smoke")
    m.add_argument("--train-dir", type=Path, required=True, help="runs/outputs/e22-phi4-smoke-train (pulled)")
    m.add_argument(
        "--out", type=Path, required=True, help="runs/e22/smoke_phi4.json (commit it before wave A-1)"
    )
    v = sub.add_parser("verdict", help="gate_verdict_v1 for ops/test_guard.py from an E22-D swap report")
    v.add_argument("--report", type=Path, required=True)
    v.add_argument("--x", choices=("phi4",), required=True)
    v.add_argument("--seed", nargs=3, required=True, metavar="sNN=DIR")
    v.add_argument("--out", type=Path, required=True, help="gates/gate-E22-D-<x>.json")
    t = sub.add_parser("test", help="E22-T from x-stack-d's single guarded test pass (prereg gates.E22-T)")
    t.add_argument("--x", choices=("phi4",), required=True)
    t.add_argument("--gate", type=Path, required=True, help="gates/gate-E22-D-<x>.json (gate_verdict_v1)")
    t.add_argument("--d-report", type=Path, required=True, help="gates/E22-D-<x>.json (e22_swap_v1)")
    t.add_argument("--x-test", type=Path, required=True, help="the pulled e22-<x>-stack-d-test output dir")
    t.add_argument("--x-manifest", type=Path, required=True, help="its TEST manifest (oi.e22.score --ledger)")
    t.add_argument("--a-test", type=Path, required=True, help="A-v1-f's pinned test output dir")
    t.add_argument("--out", type=Path, required=True, help="gates/e22t-<x>.json")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; verdicts are never overwritten")
    if a.cmd == "verdict":
        dirs = {int(k.removeprefix("s")): Path(p) for k, p in (x.split("=", 1) for x in a.seed)}
        g = gate_verdict(json.loads(a.report.read_text()), str(a.report.resolve()), a.x, dirs)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(g, indent=1))
        print(json.dumps({k: g[k] for k in ("model", "verdict", "stack_d_seed")}))
        return
    r = {
        "headroom": run_headroom,
        "loop": run_loop,
        "swap": run_swap,
        "smoke": lambda a: smoke_phi4(a.train_dir),
        "test": run_test,
    }[a.cmd](a)
    r = {"schema": f"e22_{a.cmd}_v1", "code_git_sha": git_sha(), **r}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps({k: r[k] for k in r if k in ("n_H", "H", "verdict")}))


if __name__ == "__main__":  # pragma: no cover
    main()
