"""score.py — E44 scoring, the dev selection file and the fixed paired reading (prereg/E44-fatura2-qwen9b-untuned.yaml).

Three subcommands, each refusing anything the rule does not allow:
  score  <outputs_dir> [--ledger] [--note TEXT]
         Scores one E44 output dir with the REVIEWED E21 scorer, oi.e21.score.main, unchanged: f1_fatura_v1 via
         oi.train.score_fatura.score_dir, parse_e11_v1, the template t-interval (df 6) plus template and document
         bootstraps from oi.eval.fatura_stats, json validity, per-doc tp/fp/fn in the manifest, the instance-type price
         check, the test-guard receipt checks. Only its two module constants are set for this process: EXP = 44 and
         AGENT = "baselines" (the oi.e22.raw precedent: a reviewed runner widened at call time, never edited).
         Cross-check with oi.e19.score (the frontier scorer): oi.e21.score applies it to arm "raw-3shot" (dev and test);
         for the 0-shot arm on DEV this wrapper runs the same raw_cross_check itself, before oi.e21.score, and refuses on a
         mismatch; the 0-shot arm on test (only if it wins on dev) has no cross-check.
         Where: dev arms are scored once without --ledger on the dev host (a trial of the scorer before the test pass;
         the host records its rc) and with --ledger on the laptop, which refuses unless the host's scores.json equals the
         laptop's score (pooled F1 and per-template counts; host_match). The ONE test pass is scored ON THE TEST HOST, inside the
         same run_once.sh start as the export and the inference: the scorer reads the answers once, prints aggregates and
         counts only, and the host is then terminated.
  select <dev manifest 0-shot> <dev manifest 3-shot> [--out FILE]
         The prereg's selection rule on the two dev manifests only: the higher dev f1_fatura_v1 point estimate goes to
         test; an exact tie goes to 3-shot. Writes the gate_verdict_v1 file the test guard reads (gate E44-SELECT,
         "not a performance gate"); never overwrites.
  paired <Littlo-9B manifest> <E44 manifest> [--split test|dev]
         The comparison fixed before any run: Littlo-9B minus untuned Qwen3.5-9B, per-template F1 differences
         over the same 7 templates (test: Littlo-9B's test pass; dev: its own dev pass, reported beside, deciding nothing) (each template's pooled F1 from the SAVED per-template tp/fp/fn in the two
         manifests; no prediction is rescored or opened), 95% template t-interval (df 6, oi.eval.fatura_stats.template_t,
         as the report). The reading is fixed here, before the number exists: lower bound > 0 -> "above"; upper bound < 0
         -> "below"; otherwise "not shown".
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

EXP = 44
AGENT = "baselines"
GATE = "E44-SELECT"
LITTLO_TEST_RUN_ID = "E19-train-e19-a-v1-f-test-20261211-1854"  # Littlo-9B's one FATURA2 test pass
LITTLO_RUN_IDS = {
    "test": LITTLO_TEST_RUN_ID,
    "dev": "E19-train-e19-a-g1-s44-dev-20261211-1801",  # seed 44 = a-v1-f, its own dev pass
}
N_TEST_TEMPLATES = 7
N_DOCS = 1400
READINGS = {  # what is compared, nothing more: the two sides differ in training AND in prompt (PROMPT_NOTE)
    "above": (
        "On this test Littlo-9B scores higher than its own base, not fine-tuned and with the frontier prompt: "
        "the paired interval over the 7 test templates lies above zero."
    ),
    "not shown": "The paired interval over the 7 test templates includes zero, so this test cannot tell the two apart.",
    "below": (
        "On this test Littlo-9B scores lower than its own base, not fine-tuned and with the frontier prompt: "
        "the paired interval over the 7 test templates lies below zero."
    ),
}
PROMPT_NOTE = (
    "The two set-ups differ in prompt as well as in training: Littlo-9B gets its one-line instruction, its base gets the "
    "frontier prompt, which does not state the buyer and bill_to labelling rule."
)
DEV_NOTE = (
    "dev, reported beside; decides nothing. a-v1-f was itself chosen on dev as the best of five seeds, so this dev "
    "difference leans towards Littlo-9B."
)


# ---------- pure rules (unit-tested) ----------
def pick(f1_0shot: float, f1_3shot: float) -> int:
    """Selection rule: the higher dev point estimate; exact tie -> 3-shot (prereg selection.rule / tie_reason)."""
    return 3 if f1_3shot >= f1_0shot else 0


def reading(ci95: list[float]) -> str:
    """Fixed reading of the paired interval Littlo-9B minus untuned (prereg comparison_with_littlo_9b.reading)."""
    lo, hi = ci95
    if lo > 0:
        return "above"
    if hi < 0:
        return "below"
    return "not shown"


def dev_arm(m: dict, k: int) -> float:
    """The dev F1 of one E44 dev manifest, after checking it is exactly that arm on the full dev split."""
    c = m.get("config", {})
    want = f"E{EXP}-{AGENT}-e44-qwen9b-raw-{k}shot-dev-"
    if not str(m.get("run_id", "")).startswith(want):
        raise SystemExit(f"{m.get('run_id')!r} is not an E44 {k}-shot dev run ({want}...)")
    if (
        m.get("agent") != AGENT
        or c.get("split") != "dev"
        or c.get("arm") != f"raw-{k}shot"
        or c.get("base_key") != "a"
    ):
        raise SystemExit(f"{m.get('run_id')}: agent/split/arm/base is not baselines/dev/raw-{k}shot/a")
    if c.get("adapter") != "none" or (c.get("shots") or {}).get("n") != k:
        raise SystemExit(f"{m.get('run_id')}: adapter must be none and shots n must be {k}")
    o = m["metrics"]["official"]
    if o.get("n_docs") != N_DOCS:
        raise SystemExit(f"{m.get('run_id')}: n_docs {o.get('n_docs')} != {N_DOCS} (the full dev split)")
    return float(o["f1"]["value"])


def selection_file(m0: dict, m3: dict, today: str | None = None) -> dict:
    """The gate_verdict_v1 dict for the dev-chosen arm (the test guard's --gate)."""
    f0, f3 = dev_arm(m0, 0), dev_arm(m3, 3)
    k = pick(f0, f3)
    chosen = m3 if k == 3 else m0
    return {
        "schema": "gate_verdict_v1",
        "experiment": f"E{EXP}",
        "gate": GATE,
        "model": f"e44-qwen9b-raw-{k}shot",
        "verdict": "pass",
        "rule": "prereg/E44-fatura2-qwen9b-untuned.yaml#selection (higher dev f1_fatura_v1 point estimate; exact tie -> 3-shot)",
        "note": "selected on dev; not a performance gate (a comparison, published whatever the test score)",
        "dev": {"0shot_f1": f0, "3shot_f1": f3, "chosen_run_id": chosen["run_id"]},
        "evidence": [
            f"code/runs/manifests/{m0['run_id']}.json",
            f"code/runs/manifests/{m3['run_id']}.json",
            "prereg/E44-fatura2-qwen9b-untuned.yaml",
        ],
        "test_run_tag": f"e44-qwen9b-raw-{k}shot-test",
        "written_by": AGENT,
        "written": today or date.today().isoformat(),
    }


def per_template(m: dict) -> dict[str, dict]:
    pt = m["metrics"]["official"]["per_template"]
    if len(pt) != N_TEST_TEMPLATES:
        raise SystemExit(f"{m.get('run_id')}: {len(pt)} templates, not {N_TEST_TEMPLATES}")
    return pt


def paired(littlo: dict, e44: dict, split: str = "test") -> dict:
    """Littlo-9B minus untuned Qwen3.5-9B on one split, by template, from the saved per-template counts only."""
    from oi.eval.fatura_stats import template_t

    want = LITTLO_RUN_IDS[split]
    if littlo.get("run_id") != want:
        raise SystemExit(f"Littlo-9B's {split} manifest must be {want}, got {littlo.get('run_id')!r}")
    if e44.get("config", {}).get("split") != split or not str(e44.get("run_id", "")).startswith(
        f"E{EXP}-{AGENT}-"
    ):
        raise SystemExit(f"{e44.get('run_id')!r} is not an E44 {split} manifest")
    a, b = per_template(littlo), per_template(e44)
    if sorted(a) != sorted(b) or any(a[t]["n_docs"] != b[t]["n_docs"] for t in a):
        raise SystemExit("the two manifests do not cover the same test templates with the same doc counts")

    def f1(c: dict) -> float:
        d = 2 * c["tp"] + c["fp"] + c["fn"]
        return 1.0 if d == 0 else 2 * c["tp"] / d

    tpl = sorted(a)
    diffs = [f1(a[t]) - f1(b[t]) for t in tpl]
    r = template_t(diffs)
    r["wins_littlo"] = sum(d > 0 for d in diffs)
    r["ties"] = sum(d == 0 for d in diffs)
    r["per_template"] = {
        t: {"littlo": f1(a[t]), "untuned": f1(b[t]), "diff": d} for t, d in zip(tpl, diffs, strict=True)
    }
    r["pooled"] = {
        "littlo": littlo["metrics"]["official"]["f1"]["value"],
        "untuned": e44["metrics"]["official"]["f1"]["value"],
    }
    r["reading"] = reading(r["ci95"])
    if split == "test":  # the fixed readings speak of the test templates; the dev pairing gets no sentence
        r["sentence"] = READINGS[r["reading"]]
        r["prompt_note"] = PROMPT_NOTE
    r["inputs"] = {"littlo": littlo["run_id"], "untuned": e44["run_id"], "split": split}
    if split == "dev":
        r["note"] = DEV_NOTE
    return r


def host_match(host: dict, laptop: dict) -> None:
    """The dev host's scorer trial must give exactly the laptop's score: pooled F1 and every template's tp/fp/fn."""
    h, l_ = host["official"], laptop["official"]
    if h["f1"]["value"] != l_["f1"]["value"]:
        raise SystemExit(
            f"host F1 {h['f1']['value']} != laptop F1 {l_['f1']['value']}: the scorer differs between them"
        )
    ph, pl = h["per_template"], l_["per_template"]
    if sorted(ph) != sorted(pl) or any(
        (ph[t]["tp"], ph[t]["fp"], ph[t]["fn"]) != (pl[t]["tp"], pl[t]["fp"], pl[t]["fn"]) for t in ph
    ):
        raise SystemExit("host and laptop per-template counts differ")


# ---------- commands ----------
def cmd_score(argv: list[str]) -> None:  # pragma: no cover - needs the exports
    import oi.e21.score as S

    p = argparse.ArgumentParser(prog="python -m oi.e44.score score")
    p.add_argument("outputs")
    a, _ = p.parse_known_args(argv)
    rec = json.loads((Path(a.outputs) / "infer.json").read_text())
    if rec.get("experiment") != f"E{EXP}" or rec.get("base_key") != "a" or rec.get("adapter") != "none":
        raise SystemExit(f"{a.outputs}: not an E44 output (experiment/base/adapter)")
    S.EXP, S.AGENT = EXP, AGENT
    out = Path(a.outputs)
    if rec["split"] == "dev" and "--ledger" in argv:
        # laptop ledger scoring of a dev arm: the dev host's trial (its scores.json, pulled with the outputs) must match
        # exactly; it is kept as scores.host.json because oi.e21.score rewrites scores.json
        hs = out / "scores.host.json"
        if not hs.exists():
            if not (out / "scores.json").exists():
                raise SystemExit(f"{out}: no scores.json from the dev host's scorer trial")
            (out / "scores.json").rename(hs)
        from oi.train.fatura_io import export_dir, read_export
        from oi.train.score_fatura import score_dir

        gold, _ = read_export(export_dir(), "dev")
        gold = gold[: rec["limit"]] if rec["limit"] else gold
        lap = score_dir(out, gold)
        host_match(json.loads(hs.read_text()), lap)
        print("dev host scorer trial = laptop score: equal")
        argv = [
            *argv,
            "--note",
            "dev host scorer trial equal to the laptop score (pooled F1 and per-template counts)",
        ]
        if rec["arm"] == "raw-0shot":
            S.raw_cross_check(
                out, gold, lap["official"]["f1"]["value"]
            )  # SystemExit on a mismatch, before any manifest
            print("0-shot cross-check with oi.e19.score: equal")
            argv = [
                *argv,
                "--note",
                f"0-shot dev cross-check with oi.e19.score equal (f1 {lap['official']['f1']['value']:.6f})",
            ]
    S.main(argv)


def cmd_select(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="python -m oi.e44.score select")
    p.add_argument("m0")
    p.add_argument("m3")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; the selection is written once")
    v = selection_file(json.loads(Path(a.m0).read_text()), json.loads(Path(a.m3).read_text()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(v, indent=2) + "\n")
    print(json.dumps({k: v[k] for k in ("model", "dev", "test_run_tag")}))


def cmd_paired(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="python -m oi.e44.score paired")
    p.add_argument("littlo")
    p.add_argument("e44")
    p.add_argument("--split", default="test", choices=sorted(LITTLO_RUN_IDS))
    a = p.parse_args(argv)
    r = paired(json.loads(Path(a.littlo).read_text()), json.loads(Path(a.e44).read_text()), a.split)
    print(json.dumps(r, indent=1))


def main(argv: list[str] | None = None) -> None:
    args = list(argv if argv is not None else sys.argv[1:])
    cmds = {"score": cmd_score, "select": cmd_select, "paired": cmd_paired}
    if not args or args[0] not in cmds:
        raise SystemExit(f"usage: python -m oi.e44.score {{{'|'.join(cmds)}}} ...")
    cmds[args[0]](args[1:])


if __name__ == "__main__":  # pragma: no cover
    main()
