#!/usr/bin/env python3
"""test_guard.py — the ONE mechanical gate before any test-split run.

Why: in Phase 1 the A-v2 test pass ran before its pre-registered condition (G2) had cleanly passed, and
the protocol relied on people reading the rules. This script makes the rule mechanical. It REFUSES (exit 1, nothing
written) unless ALL of these hold:
  1. the gate verdict JSON names this model and says `"verdict": "pass"` (format: code/prereg/README.md, gate_verdict_v1);
  2. the reviewer's recheck file exists and contains the line `RECHECK <gate> <model> PASS` (a second, independent check);
  3. the lock `test-<task>` (the project's lock folder) is held by $OI_AGENT and is not stale;
  4. the results ledger has no TEST row for this model on the same test set yet (test split once per final model per
     test set, the test-split rule; the test set = the prereg's `data: dataset:`; see check_ledger);
  5. the experiment's pre-registration (code/prereg/...) is committed in git and unmodified (rules fixed before results);
  6. no earlier test-guard receipt exists for this task + model (a second pass needs the lead: --second-pass-adr).
On success it writes the receipt code/runs/test_guard/<run_tag>.json (sha256 of every piece of evidence, the code sha, the
lock holder and time) and prints `OI_TEST_APPROVED=<run_tag>`. The manifest writer (oi.eval.manifest.write_manifest)
refuses a test-split ledger manifest that does not carry a matching receipt (oi.eval.manifest.receipt_field).

Runs on the LAPTOP (the locks, the ledger and the experiment records live in the project folder, outside git). `oi-aws.sh sync`
then carries the receipt to the instance with the code. Standard library only, so it runs before `uv sync`.

Usage:
  OI_AGENT=<id> python ops/test_guard.py --task docile --model <model-key> --run-tag <tag> --gate <gate.json> \
      --recheck <review .md> --prereg prereg/E12-....yaml [--second-pass-adr ADR-0nn]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]  # code/ or a worktree of it
STALE_MIN = 60  # a lock not renewed for 60 min is stale
TAG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")  # run_tag becomes the run-ID slug (oi.eval.manifest.RUN_ID_RE)


def project_root(start: Path) -> Path:
    """The project folder = the first ancestor holding CLAUDE.md, a marker file of the authors'
    private project folder (worktrees/code-<id> and code/ both live under it)."""
    for p in [start, *start.parents]:
        if (p / "CLAUDE.md").is_file() and (p / "coordination").is_dir():
            return p
    raise SystemExit("refusing: cannot find the project root (CLAUDE.md + coordination/) above " + str(start))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_gate(path: Path, model: str) -> tuple[list[str], dict]:
    if not path.is_file():
        return [f"gate verdict file not found: {path}"], {}
    try:
        g = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        return [f"gate verdict {path} is not JSON: {e}"], {}
    errs = []
    if g.get("schema") != "gate_verdict_v1":
        errs.append(f"gate verdict {path}: schema must be gate_verdict_v1 (got {g.get('schema')!r})")
    if g.get("model") != model:
        errs.append(f"gate verdict {path} is for model {g.get('model')!r}, not {model!r}")
    if str(g.get("verdict", "")).lower() != "pass":
        errs.append(f"gate verdict {path} says {g.get('verdict')!r}, not 'pass'")
    if not g.get("gate"):
        errs.append(f"gate verdict {path} names no gate")
    return errs, g


def check_recheck(path: Path, gate: str, model: str) -> list[str]:
    if not path.is_file():
        return [f"reviewer recheck file not found: {path}"]
    pat = re.compile(rf"^\s*RECHECK\s+{re.escape(gate)}\s+{re.escape(model)}\s+PASS\s*$", re.M)
    if not pat.search(path.read_text()):
        return [f"recheck {path} has no line 'RECHECK {gate} {model} PASS'"]
    return []


def check_lock(root: Path, task: str, agent: str, now: float) -> tuple[list[str], dict]:
    info_p = root / "coordination" / "locks" / f"test-{task}.lock" / "info"
    if not info_p.is_file():
        return [f"lock test-{task} is not held (coordination/lock acquire test-{task})"], {}
    info = dict(line.split("=", 1) for line in info_p.read_text().splitlines() if "=" in line)
    errs = []
    if info.get("agent") != agent:
        errs.append(f"lock test-{task} is held by {info.get('agent')!r}, not by {agent!r}")
    try:
        age = (now - int(info.get("renewed", "0"))) / 60
    except ValueError:
        age = 1e9
    if age > STALE_MIN:
        errs.append(f"lock test-{task} is stale ({age:.0f} min since renewal; renew it)")
    return errs, info


def prereg_dataset(path: Path) -> tuple[str | None, str | None]:
    """(experiment, dataset) from a prereg YAML: top-level `experiment: E<nn>` and `dataset:` under `data:`.
    A tiny line parser (standard library only, like the rest of this file); None where a field is missing."""
    exp = ds = None
    in_data = False
    for line in path.read_text().splitlines():
        m = re.match(r"experiment:\s*(E\d+)\b", line)
        if m:
            exp = m.group(1)
        if re.match(r"\S", line):
            in_data = line.rstrip() == "data:"
        elif in_data and ds is None:
            m = re.match(r"\s+dataset:\s*[\"']?([A-Za-z0-9_.-]+)", line)
            if m:
                ds = m.group(1)
    return exp, ds


# The test sets the project knows (case-folded). A prereg `dataset:` outside this table counts as UNKNOWN, and unknown
# blocks (2026-12-11): a spelling like "DocILE" or "docile_v1" in a future prereg must never make the
# same test set look new and open a second pass. Add a line here when a new test set is pre-registered.
KNOWN_TEST_SETS = {"docile", "fatura2", "cord"}
UNKNOWN = "<unknown>"


def canonical_test_set(name: str | None) -> str:
    """Canonical test-set name: case-folded and in KNOWN_TEST_SETS, else UNKNOWN."""
    n = (name or "").casefold()
    return n if n in KNOWN_TEST_SETS else UNKNOWN


def check_ledger(path: Path, model: str, prereg: Path) -> list[str]:
    """A results-ledger row whose split column is 'test', that mentions the model key AND is on the same test set blocks a new pass.

    Why scoped (2026-12-11): rule 6 is "test split once per model per TEST SET". Matching any test row
    for the model blocked a first FATURA2 frontier pass because of that arm's DocILE pass (E11). The ledger has
    no dataset column, so a row's test set is looked up from its experiment column (E<nn>, all of them if several) in
    the prereg files next to --prereg; this pass's test set is --prereg's `data: dataset:`.
    A row is a TEST row when the first word of its split column is "test", ignoring markdown: `test`, `**TEST** test`
    and `test (590 docs, 115 layouts)` all count (an exact `== "test"` missed the last two forms, e.g. a DocILE test row and
    the Phase 1 `**TEST** test` rows; follow-up, 2026-12-11). `train-hold …` and `dev …` do not.
    Dataset names are case-folded and must be in KNOWN_TEST_SETS; any other name is unknown.
    Fail safe: if this pass's dataset is unknown, or a row's experiment has no prereg naming a dataset (e.g. Phase 1
    E01/E03/E05 on CORD), the row BLOCKS, as before. Only a row known to be on a different test set is let through.
    """
    if not path.is_file():
        return [f"results ledger not found: {path}"]
    cur = canonical_test_set(prereg_dataset(prereg)[1] if prereg.is_file() else None)
    exp_ds: dict[str, set[str]] = {}
    for p in sorted(prereg.parent.glob("*.yaml")) if prereg.parent.is_dir() else []:
        e, d = prereg_dataset(p)
        if e and d:
            exp_ds.setdefault(e, set()).add(canonical_test_set(d))
    hits = []
    for line in path.read_text().splitlines():
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) >= 6 and re.match(r"\W*test\b", cols[5], re.I) and model in line:
            row_ds = set().union(*(exp_ds.get(e, set()) for e in re.findall(r"E\d+", cols[2])))
            if cur == UNKNOWN or not row_ds or UNKNOWN in row_ds or cur in row_ds:
                hits.append(f"{cols[0]} ({cols[2]}: {', '.join(sorted(row_ds)) or 'test set unknown'})")
    raw = prereg_dataset(prereg)[1] if prereg.is_file() else None
    where = (
        f"test set {cur!r}"
        if cur != UNKNOWN
        else f"an unknown test set (--prereg data: dataset: {raw!r}, known: {', '.join(sorted(KNOWN_TEST_SETS))})"
    )
    return (
        [f"results ledger already has a TEST row for {model!r} on {where}: {', '.join(hits)}"] if hits else []
    )


def check_prereg(path: Path) -> tuple[list[str], str]:
    """The pre-registration must be tracked by git and unmodified; returns the commit that last touched it."""
    if not path.is_file():
        return [f"pre-registration not found: {path}"], ""
    rel = path.resolve()
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(rel)], cwd=CODE, capture_output=True, text=True
    )
    if tracked.returncode != 0:
        return [f"pre-registration {path} is not committed to git"], ""
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", str(rel)], cwd=CODE, capture_output=True, text=True
    ).stdout.strip()
    if dirty:
        return [f"pre-registration {path} has uncommitted changes"], ""
    commit = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", str(rel)], cwd=CODE, capture_output=True, text=True
    ).stdout.strip()
    return [], commit


def check_receipts(runs: Path, task: str, model: str, second_pass_adr: str | None) -> list[str]:
    d = runs / "test_guard"
    prev = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if r.get("task") == task and r.get("model") == model:
            prev.append(p.name)
    if prev and not second_pass_adr:
        return [
            f"a test pass for {model!r} on {task!r} was already guarded ({', '.join(prev)}); a second pass needs "
            "the lead's approval (record the ADR, then --second-pass-adr ADR-0nn)"
        ]
    return []


def code_sha() -> str:
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=CODE, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=CODE, capture_output=True, text=True
    ).stdout.strip()
    return f"{out}-dirty" if dirty else (out or "unknown")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, help="test lock suffix, e.g. docile -> lock test-docile")
    ap.add_argument("--model", required=True, help="model key exactly as in the gate verdict JSON")
    ap.add_argument("--run-tag", required=True, help="run-ID slug of the test run (lower-case, hyphens)")
    ap.add_argument("--gate", required=True, type=Path)
    ap.add_argument("--recheck", required=True, type=Path)
    ap.add_argument("--prereg", required=True, type=Path)
    ap.add_argument("--ledger", type=Path, help="default: <project>/journal/results-ledger.md")
    ap.add_argument("--second-pass-adr", help="only with the lead's recorded approval of a second test pass")
    a = ap.parse_args(argv)

    agent = os.environ.get("OI_AGENT", "")
    root = project_root(CODE)
    runs = CODE / "runs"
    now = time.time()
    errs: list[str] = []
    if not agent:
        errs.append("OI_AGENT is not set")
    if not TAG_RE.match(a.run_tag):
        errs.append(f"bad run tag {a.run_tag!r} (lower-case letters, digits, hyphens)")
    receipt = runs / "test_guard" / f"{a.run_tag}.json"
    if receipt.exists():
        errs.append(f"receipt {receipt} already exists (one receipt per run tag)")
    gerrs, gate = check_gate(a.gate, a.model)
    errs += gerrs
    errs += check_recheck(a.recheck, str(gate.get("gate", "?")), a.model)
    lerrs, lock = check_lock(root, a.task, agent, now)
    errs += lerrs
    ledger = a.ledger or root / "journal" / "results-ledger.md"
    errs += check_ledger(ledger, a.model, a.prereg)
    perrs, prereg_commit = check_prereg(a.prereg)
    errs += perrs
    errs += check_receipts(runs, a.task, a.model, a.second_pass_adr)

    if errs:
        print("TEST GUARD: REFUSED", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    rec = {
        "schema": "test_guard_receipt_v1",
        "run_tag": a.run_tag,
        "task": a.task,
        "model": a.model,
        "agent": agent,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_git_sha": code_sha(),
        "gate": {"path": str(a.gate), "sha256": sha256(a.gate), "gate": gate.get("gate"), "verdict": "pass"},
        "recheck": {"path": str(a.recheck), "sha256": sha256(a.recheck)},
        "prereg": {"path": str(a.prereg), "commit": prereg_commit},
        "lock": {"name": f"test-{a.task}", "agent": lock.get("agent"), "taken": lock.get("taken", "")},
        "ledger_checked": {"path": str(ledger), "sha256": sha256(ledger)},
        "second_pass_adr": a.second_pass_adr,
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(f"TEST GUARD: PASS -> {receipt}")
    print(f"OI_TEST_APPROVED={a.run_tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
