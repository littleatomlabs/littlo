"""docile_hold.py — the train-internal held-out slice "train-hold" for E13 failure analysis (data layer v1).

Why: in Phase 1 the corrections were shaped by DEV failures and then judged on dev, so
the G2 gain was partly fitted to the very docs that judged it. In Phase 2 dev is used only for the gates. Failure
analysis instead runs on train-hold: whole train LAYOUTS (DocILE clusters) set aside, an "analysis adapter" (E12 recipe)
trained on train minus train-hold, and its predictions on train-hold are the only failures the data layer sees.
Why whole layouts: dev and test are held-out layouts (cluster split), so the analysis slice must have the same property
(every train-hold doc has 0 docs of its layout in the analysis adapter's training data), or the failure profile would
be the easier "seen layout" one.
Why ~586 docs: dev's size, so the analysis has the statistical resolution of a dev pass.
Why a hash order (not random.shuffle): the selection is a pure function of (cluster id, HOLD_SEED), stable across
Python versions, and needs no RNG state. The ID list is committed to git (doc IDs only, like the frozen split file)
BEFORE any analysis adapter exists, so it provably was not chosen by its results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HOLD_VERSION = "train_hold_v1"
HOLD_SEED = "loop-train-hold-v1"
TARGET_DOCS = 586  # dev's size (E10)
HOLD_FILE = Path(__file__).parent / "splits" / f"{HOLD_VERSION}.json"


def _key(cluster: int | str) -> str:
    return hashlib.sha256(f"{HOLD_SEED}|{cluster}".encode()).hexdigest()


def select_hold(layout_by_doc: dict[str, int], target_docs: int = TARGET_DOCS) -> list[str]:
    """Whole clusters in sha256(HOLD_SEED|cluster) order until >= target_docs docs; returns sorted doc IDs."""
    by_cluster: dict[int | str, list[str]] = {}
    for d, c in layout_by_doc.items():
        by_cluster.setdefault(c, []).append(d)
    picked: list[str] = []
    for c in sorted(by_cluster, key=_key):
        if len(picked) >= target_docs:
            break
        picked += by_cluster[c]
    return sorted(picked)


def write_hold_file(layout_by_doc: dict[str, int], path: Path = HOLD_FILE) -> dict:
    ids = select_hold(layout_by_doc)
    rec = {
        "version": HOLD_VERSION,
        "seed": HOLD_SEED,
        "rule": "whole train clusters in sha256(seed|cluster) order until >= 586 docs (oi.datalayer.docile_hold)",
        "n_docs": len(ids),
        "n_layouts": len({layout_by_doc[d] for d in ids}),
        "ids": ids,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def hold_ids(path: Path = HOLD_FILE) -> list[str]:
    rec = json.loads(Path(path).read_text())
    if rec.get("version") != HOLD_VERSION:
        raise ValueError(f"{path}: version {rec.get('version')} != {HOLD_VERSION}")
    return list(rec["ids"])
