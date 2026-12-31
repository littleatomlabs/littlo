"""manifest.py — one JSON manifest per run in runs/manifests/ (a number needs a run ID + manifest).

Run ID format: E<nn>-<agent>-<slug>-<YYYYMMDD>-<hhmm>. Manifests record agent ID, git SHA, config, data
revision, model IDs, hardware, timings, costs, metrics and metric versions so any ledger row can be re-derived.

Phase 2 guards, added 2026-12-02:
- **Code version.** Every Phase 1 E04 manifest says `git_sha: "unknown"`, because the instance copy of the code is an rsync
  with no usable .git. `git_sha()` now resolves, in order: env `OI_GIT_SHA` (set by `oi-aws.sh run`), the `.oi_git_sha`
  stamp that `oi-aws.sh sync` writes next to the code, then `git rev-parse HEAD`. `write_manifest(..., ledger=True)` (the
  default) refuses a manifest whose sha is not a clean 40-hex commit ("unknown", empty, or "<sha>-dirty"). Smoke runs that
  will never be a ledger row pass `ledger=False`.
- **Test split.** A ledger manifest with `config.split == "test"` must carry a `test_guard` field that matches a receipt
  written by `ops/test_guard.py` (runs/test_guard/<run_tag>.json; sha256 checked). Without it the writer refuses, so a
  test number cannot become a ledger row unless the guard passed first.
- **Serving cost.** `serving_setup_label()` marks a run's $/1k docs as `reference` (the one fixed setup in
  ops/serving_reference.yaml) or `debug:<why>`. It labels; it never refuses (Phase 1 callers keep working unchanged).
- **Test pass runs once** (2026-12-02): `require_test_once(run_tag)` refuses a test-split inference that was
  not started by ops/run_once.sh (no retry loop can start a second one). Called by test-split inference entry points.
- **No dirty sha anywhere** (2026-12-11): a ledger manifest is also refused if ANY other git sha
  in it is marked dirty: a key ending in `git_sha` (scorer_git_sha, analysis_git_sha, code_git_sha, ... at any depth)
  whose value says "dirty", or any value shaped `<hex>-dirty`. Why: rule 1 needs the number to be reproducible from the
  manifest, and a dirty tree's sha doesn't name the code that scored it. Validation only: no metric changes, and
  `ledger=False` stays permissive for debugging. Existing manifests are never rewritten.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from oi.eval.metrics import METRIC_VERSIONS

# The slug may hold "_" (E25, 2026-12-16): the E25 model keys carry llama.cpp quant names (a-v1-f-gguf-q8_0), and
# the demo's release check expects that run ID; the agent part and every other rule are unchanged.
RUN_ID_RE = re.compile(r"^E\d{2}-[a-z][a-z0-9-]*-[a-z0-9][a-z0-9_-]*-\d{8}-\d{4}$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DIRTY_SHA_RE = re.compile(r"^[0-9a-f]{7,40}-dirty$")  # git_sha()'s "<sha>-dirty", under any key name
CODE_ROOT = Path(__file__).resolve().parents[2]  # code/ (or a worktree / the instance's ~/oi/code)
SHA_STAMP = ".oi_git_sha"  # written by `oi-aws.sh sync` next to the code on an instance
REQUIRED = (
    "run_id",
    "agent",
    "git_sha",
    "config",
    "data_revision",
    "models",
    "hardware",
    "timings",
    "costs",
    "metrics",
    "metric_versions",
)


def make_run_id(exp: int, agent: str, slug: str, now: datetime | None = None) -> str:
    now = now or datetime.now()
    rid = f"E{exp:02d}-{agent}-{slug}-{now:%Y%m%d-%H%M}"
    if not RUN_ID_RE.match(rid):
        raise ValueError(f"bad run id {rid!r}")
    return rid


def git_sha(repo: Path | None = None) -> str:
    """The commit this code came from: env OI_GIT_SHA > <code root>/.oi_git_sha stamp > git rev-parse HEAD > "unknown".

    Why this order: on an instance there is no usable .git (rsync), so the launcher's value must win; on the laptop the env
    is unset and git answers. "unknown" is still returned (never raised) so non-ledger callers keep working; the writer
    refuses it for ledger runs.
    """
    env = os.environ.get("OI_GIT_SHA", "").strip()
    if env:
        return env
    stamp = (repo or CODE_ROOT) / SHA_STAMP
    if stamp.is_file():
        val = stamp.read_text().strip()
        if val:
            return val
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo or CODE_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo or CODE_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return f"{out}-dirty" if dirty else out
    except Exception:  # noqa: BLE001 - not a git checkout (e.g. rsynced to an instance): record that fact
        return "unknown"


def build_manifest(
    run_id: str,
    agent: str,
    config: dict,
    data_revision: str,
    models: dict,
    hardware: dict,
    timings: dict,
    costs: dict,
    metrics: dict,
    extra: dict[str, Any] | None = None,
) -> dict:
    if not RUN_ID_RE.match(run_id):
        raise ValueError(f"bad run id {run_id!r}")
    m = {
        "run_id": run_id,
        "agent": agent,
        "git_sha": git_sha(),
        "config": config,
        "data_revision": data_revision,
        "models": models,
        "hardware": hardware,
        "timings": timings,
        "costs": costs,
        "metrics": metrics,
        "metric_versions": METRIC_VERSIONS,
    }
    m.update(extra or {})
    return m


def validate_manifest(m: dict) -> list[str]:
    """Return a list of problems (empty = ok)."""
    errs = [f"missing {k}" for k in REQUIRED if k not in m]
    if "run_id" in m and not RUN_ID_RE.match(str(m["run_id"])):
        errs.append("bad run_id format")
    return errs


def _split(m: dict) -> str | None:
    cfg = m.get("config")
    return m.get("split") or (cfg.get("split") if isinstance(cfg, dict) else None)


def receipt_path(run_tag: str, runs_dir: Path) -> Path:
    return runs_dir / "test_guard" / f"{run_tag}.json"


def receipt_field(run_tag: str, runs_dir: Path | None = None) -> dict:
    """The `test_guard` manifest field for a guarded test run: {run_tag, receipt_sha256}. Raises if there is no receipt."""
    p = receipt_path(run_tag, runs_dir or CODE_ROOT / "runs")
    if not p.is_file():
        raise FileNotFoundError(f"no test-guard receipt {p}; run ops/test_guard.py first")
    return {"run_tag": run_tag, "receipt_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def require_test_once(run_tag: str, once_dir: Path | None = None) -> Path:
    """Refuse a test-split inference not started by ops/run_once.sh for this run_tag (2026-12-02).

    Why: the instance run wrappers retry a failed CMD up to 5 times; a test pass that crashed after reading test data
    would then run again unattended (a second test-split run is a [HUMAN] gate). run_once.sh creates the start sentinel
    ~/oi/test_once/<run_tag>/started atomically, exports OI_TEST_ONCE=<run_tag>, runs once and always exits 0. A job
    started in plain tmux or by hand has neither, so it is refused before any test file is opened. Returns the sentinel.
    """
    if os.environ.get("OI_TEST_ONCE") != run_tag:
        raise PermissionError(
            f"test split needs OI_TEST_ONCE={run_tag!r}: launch with `oi-aws.sh run --test {run_tag} TAG CMD` "
            "(or `bash ~/oi/code/ops/run_once.sh <run_tag> CMD`), never plain tmux / a retry loop"
        )
    s = (once_dir or Path(os.environ.get("OI_ONCE_DIR") or Path.home() / "oi" / "test_once")) / run_tag
    if not (s / "started").is_file():
        raise PermissionError(f"no run-once sentinel {s}/started: start the test job through ops/run_once.sh")
    if (s / "rc").exists():
        raise PermissionError(f"{s}/rc exists: this run_tag's single test attempt already finished")
    return s


def dirty_shas(m: dict) -> list[str]:
    """`path='value'` for every git sha in the manifest marked dirty, except the top-level git_sha, which
    ledger_problems already requires to be a clean 40-hex sha. Walks nested dicts and lists."""
    found: list[str] = []

    def walk(x: Any, path: str, key: str) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{path}.{k}" if path else str(k), str(k))
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]", key)
        elif isinstance(x, str) and path != "git_sha":
            if (key.endswith("git_sha") and "dirty" in x.lower()) or DIRTY_SHA_RE.match(x.strip()):
                found.append(f"{path}={x!r}")

    walk(m, "", "")
    return found


def ledger_problems(m: dict, runs_dir: Path) -> list[str]:
    """Extra checks for a manifest that may become a results-ledger row (see module docstring)."""
    errs = []
    sha = str(m.get("git_sha", ""))
    if not SHA_RE.match(sha):
        errs.append(
            f"git_sha {sha!r} is not a clean commit sha (set OI_GIT_SHA / use `oi-aws.sh sync` from a clean "
            "tree; pass ledger=False only for smoke runs that will never be a ledger row)"
        )
    dirty = dirty_shas(m)
    if dirty:
        errs.append(
            f"dirty git sha in a ledger manifest: {', '.join(dirty)} (the code behind this number is not a commit; "
            "commit and rescore from a clean tree; pass ledger=False only for debugging, never for a ledger row)"
        )
    if _split(m) == "test":
        tg = m.get("test_guard")
        if not isinstance(tg, dict) or not tg.get("run_tag") or not tg.get("receipt_sha256"):
            errs.append(
                "test-split manifest has no test_guard field (run ops/test_guard.py; use receipt_field())"
            )
        else:
            p = receipt_path(str(tg["run_tag"]), runs_dir)
            if not p.is_file():
                errs.append(f"test_guard receipt missing: {p}")
            elif hashlib.sha256(p.read_bytes()).hexdigest() != tg["receipt_sha256"]:
                errs.append(f"test_guard receipt {p} does not match the manifest's sha256")
            elif f"-{tg['run_tag']}-" not in str(m.get("run_id", "")):
                errs.append(
                    f"run_id {m.get('run_id')!r} does not carry the guarded run_tag {tg['run_tag']!r}"
                )
            else:
                r = json.loads(p.read_text())
                if r.get("agent") != m.get("agent"):
                    errs.append(f"receipt agent {r.get('agent')!r} != manifest agent {m.get('agent')!r}")
    return errs


def write_manifest(m: dict, directory: Path, ledger: bool = True) -> Path:
    """Write runs/manifests/<run_id>.json. Never overwrites. `ledger=True` (default) adds the sha and test-guard checks."""
    errs = validate_manifest(m)
    if ledger:
        errs += ledger_problems(m, Path(directory).parent)
    if errs:
        raise ValueError("; ".join(errs))
    path = directory / f"{m['run_id']}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; manifests are never overwritten")
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m, indent=2, sort_keys=True))
    return path


# --- fixed reference serving setup  -------------------------------------------------------
SERVING_REFERENCE = CODE_ROOT / "ops" / "serving_reference.yaml"


def serving_setup_label(hardware: dict, serving: dict | None = None, ref_path: Path | None = None) -> str:
    """'reference' if (instance type, GPU, engine, batching) match ops/serving_reference.yaml, else 'debug:<mismatches>'.

    Why: Phase 1 measured $/1k docs on several GPUs (A10G, L40S, A100 on GCP), so cost columns were not comparable. Only a
    run on the reference setup feeds a cost claim; anything else is labelled debug. Labels only, never refuses.
    """
    import yaml

    ref = yaml.safe_load((ref_path or SERVING_REFERENCE).read_text())["match"]
    have = {**(hardware or {}), **(serving or {})}
    bad = [f"{k}={have.get(k)!r}!={v!r}" for k, v in ref.items() if str(have.get(k, "")) != str(v)]
    return "reference" if not bad else "debug:" + ",".join(bad)
