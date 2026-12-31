#!/usr/bin/env python3
"""prereg_check.py — checks prereg/*.yaml and their commit order against run manifests (2026-12-02).

Why: Phase 1 rules were not in git, so the order "rule first, results second" could not be proven, and one gate was judged
on fewer slices than pre-registered. This makes both mechanical:
  1. every prereg file has the required keys, names its slices explicitly, and contains no "TBD";
  2. every manifest runs/manifests/E<nn>-*.json with nn >= PHASE2_FIRST_EXP has a prereg/E<nn>-*.yaml, first committed
     strictly BEFORE the first commit that added any E<nn> manifest (git author times; uncommitted manifests count as
     "now", so a prereg must be committed before the first result is committed).
Phase 1 experiments (E00-E06) predate this rule and are exempt; E10 is data work (no gated results).
Usage: python ops/prereg_check.py [code_dir]   -> exit 1 with the problems listed, else "prereg ok".
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

PHASE2_FIRST_EXP = 11  # Phase 2 starts at E11
REQUIRED = (
    "experiment",
    "title",
    "owner",
    "written",
    "question",
    "data",
    "metric",
    "seeds",
    "models",
    "gates",
    "slices",
    "test_condition",
)
NAME_RE = re.compile(r"^(E\d{2})-[a-z0-9][a-z0-9-]*\.yaml$")


def _git(code: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=code, capture_output=True, text=True, check=False
    ).stdout.strip()


def first_commit_time(code: Path, rel: str) -> int | None:
    """Unix time of the first commit that added `rel` at this path (None if never committed).

    No --follow, and --no-renames (fixed 2026-12-03): --follow's rename/copy detection mapped each new
    E13 manifest onto a near-identical E12 manifest (same per_doc lists) and returned the E12 commit time, a false
    "prereg not before the first manifest". The same detection could also map a new prereg copied from an older one onto
    the old file's time, a false PASS. For a prereg the path's own add is never looser (a renamed prereg counts from its
    rename). For manifests a later time IS looser, so check() also takes the earliest add of any path that ever matched
    runs/manifests/<exp>-*.json (renamed or deleted results still count from their first add).
    """
    out = _git(code, "log", "--diff-filter=A", "--no-renames", "--format=%at", "--", rel)
    return int(out.splitlines()[-1]) if out else None


def check_file(p: Path) -> list[str]:
    errs = []
    try:
        d = yaml.safe_load(p.read_text()) or {}
    except yaml.YAMLError as e:
        return [f"{p.name}: not valid YAML ({e})"]
    errs += [f"{p.name}: missing key {k!r}" for k in REQUIRED if k not in d]
    m = NAME_RE.match(p.name)
    if p.name != "TEMPLATE.yaml":
        if not m:
            errs.append(f"{p.name}: file name must be E<nn>-<slug>.yaml")
        elif str(d.get("experiment")) != m.group(1):
            errs.append(f"{p.name}: experiment {d.get('experiment')!r} does not match the file name")
        if "TBD" in yaml.safe_dump(d):  # values only; comments may mention it
            errs.append(f"{p.name}: contains TBD")
    sl = d.get("slices") or {}
    if not isinstance(sl, dict) or not sl.get("named") or not sl.get("size_rule"):
        errs.append(f"{p.name}: slices must have 'size_rule' and a non-empty 'named' list")
    elif any(str(s).strip().lower() in {"all", "all slices", "*"} for s in sl["named"]):
        errs.append(f"{p.name}: slices must be named one by one, not 'all'")
    if not isinstance(d.get("gates"), list) or not all(
        isinstance(g, dict) and g.get("id") and g.get("rule") for g in d.get("gates") or []
    ):
        errs.append(f"{p.name}: gates must be a list of {{id, rule}}")
    return errs


def check(code: Path) -> list[str]:
    pre = code / "prereg"
    errs: list[str] = []
    files = sorted(pre.glob("*.yaml")) if pre.is_dir() else []
    for p in files:
        errs += check_file(p)
    by_exp: dict[str, list[Path]] = {}
    for p in files:
        m = NAME_RE.match(p.name)
        if m:
            by_exp.setdefault(m.group(1), []).append(p)
    man_by_exp: dict[str, list[Path]] = {}
    for mf in sorted((code / "runs" / "manifests").glob("E*.json")):
        exp = mf.name[:3]
        if exp[1:].isdigit() and int(exp[1:]) >= PHASE2_FIRST_EXP:
            man_by_exp.setdefault(exp, []).append(mf)
    now = int(time.time())
    for exp, mans in sorted(man_by_exp.items()):
        if exp not in by_exp:
            errs.append(f"{exp}: {len(mans)} manifest(s) but no prereg/{exp}-*.yaml")
            continue
        t_pre = [first_commit_time(code, str(p.relative_to(code))) for p in by_exp[exp]]
        t_pre_ok = [t for t in t_pre if t is not None]
        if not t_pre_ok:
            errs.append(f"{exp}: prereg not committed, but results exist")
            continue
        t_man = min(first_commit_time(code, str(m.relative_to(code))) or now for m in mans)
        # Earliest add of ANY path that ever matched this experiment's manifests, deleted or renamed ones included
        # (2026-12-03): for manifests a LATER add time is the loose direction, so a result
        # renamed, or deleted and replaced, after its prereg must still count from its first add. Nothing is followed,
        # so the copy false positive (an E13 manifest mapped onto an E12 one) cannot come back.
        hist = _git(
            code,
            "log",
            "--diff-filter=A",
            "--no-renames",
            "--format=%at",
            "--",
            f"runs/manifests/{exp}-*.json",
        )
        if hist:
            t_man = min(t_man, min(int(x) for x in hist.split()))
        if min(t_pre_ok) >= t_man:
            errs.append(
                f"{exp}: prereg first committed at {min(t_pre_ok)}, not before the first manifest ({t_man})"
            )
    return errs


def main(argv: list[str]) -> int:
    code = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[1]
    errs = check(code)
    for e in errs:
        print("PREREG:", e, file=sys.stderr)
    if not errs:
        print("prereg ok")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
