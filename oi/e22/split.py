"""split.py — E22-B/C new-layout split: arriving layouts, correction pools, arriving eval, replay and random control.
The data rules of the E22-B (FATURA2) and E22-C (DocILE) pre-registrations.

Why these choices: the loop question is "do k corrected docs from a NEW layout beat k random docs from
known layouts", so whole train layouts are held out ("arriving"), their first docs are the corrections and the rest the
arriving eval; the control has the same row count and the same replay, only no new layout. Everything comes from the
TRAIN split (rule 6: dev only for the regression check, test never), and corrections are train gold (rule 7).
Built from the train export's `layout` field, so every host rebuilds the same sets from the same export; git holds the
rule and the sha256 of each list, not the DocILE IDs (oi.data.docile: cluster IDs are annotation metadata, kept out of
git; DocILE terms). Draws: numpy default_rng(22), replace=False, over sorted keys; one fresh generator per draw.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

SEED = 22
# FATURA2 (B): 18 of 36 train templates arrive; Instance0-19 per arriving template are the correction pool
FATURA = {"n_arriving": 18, "pool": 20, "replay": 500, "control": 360}
# DocILE (C): 20 of the train clusters with >= 20 train docs arrive; first 5 docs by sorted doc ID are the corrections
DOCILE = {"min_docs": 20, "n_arriving": 20, "pool": 5, "replay": 500, "control": 100}
# The prereg's lists (checked by build(): a different export or rule fails loudly, never silently changes the sets)
FATURA_ARRIVING = tuple(
    f"Template{i}" for i in (1, 5, 6, 9, 14, 15, 18, 20, 21, 22, 26, 32, 38, 40, 41, 44, 45, 47)
)
# sha256 of the sorted arriving cluster IDs (as strings), pinned from the laptop export before freeze; build_docile checks it
DOCILE_ARRIVING_SHA256_PINNED = "42560241f9e83198473428fa6f914725eda7f4c6e1c53e7f78e785ea338208da"


def template_number(layout: str) -> int:
    """'Template12' -> 12 (FATURA2 layout names)."""
    return int(str(layout).removeprefix("Template"))


def instance_number(doc_id: str) -> int:
    """'Template1_Instance19' -> 19 (FATURA2 doc IDs)."""
    return int(doc_id.rsplit("_Instance", 1)[1])


def ids_sha256(ids: list) -> str:
    """sha256 of the JSON list of IDs in the given order (lists here are always sorted first)."""
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


def draw(keys: list, n: int) -> list:
    """n of keys, numpy default_rng(SEED).choice without replacement; keys must already be in their sorted order."""
    return np.random.default_rng(SEED).choice(np.array(keys, dtype=object), n, replace=False).tolist()


@dataclass
class LayoutSplit:
    """One dataset's E22 split. All doc ID lists are sorted (FATURA: template, instance; DocILE: doc ID)."""

    dataset: str
    arriving: list  # arriving layouts, sorted
    base_docs: list  # a0 trains on these
    pools: dict[int, list]  # k -> the first k docs of every arriving layout
    arriving_eval: list  # every arriving doc not in the largest pool
    replay: list  # base docs replayed in every update
    control: list  # base docs not in replay: the random control's rows
    by_layout: dict = field(default_factory=dict)  # arriving layout -> (pool doc IDs, eval doc IDs)

    def arm_docs(self, arm: str) -> list:
        """Train doc IDs for an arm: a0 = base; u-new-<k> = pool k + replay; u-rand-<n> = control + replay."""
        if arm == "a0":
            return self.base_docs
        if arm.startswith("u-new-"):
            return sorted(set(self.pools[int(arm.removeprefix("u-new-"))]) | set(self.replay), key=self._key)
        if arm.startswith("u-rand-"):
            n = int(arm.removeprefix("u-rand-"))
            want = FATURA["control"] if self.dataset == "fatura" else DOCILE["control"]
            if n * len(self.arriving) != want:
                raise ValueError(f"{arm}: control size {n} x {len(self.arriving)} layouts != {want}")
            return sorted(set(self.control) | set(self.replay), key=self._key)
        raise ValueError(f"unknown arm {arm}")

    def _key(self, d: str):
        return (template_number(d.split("_")[0]), instance_number(d)) if self.dataset == "fatura" else d

    def summary(self) -> dict:
        """Sizes and sha256 of every list: what the configs pin and the run records."""
        out = {
            "dataset": self.dataset,
            "seed": SEED,
            "n_arriving": len(self.arriving),
            "arriving_sha256": ids_sha256([str(x) for x in self.arriving]),
            "base_docs": [len(self.base_docs), ids_sha256(self.base_docs)],
            "arriving_eval": [len(self.arriving_eval), ids_sha256(self.arriving_eval)],
            "replay": [len(self.replay), ids_sha256(self.replay)],
            "control": [len(self.control), ids_sha256(self.control)],
        }
        out.update({f"pool_{k}": [len(v), ids_sha256(v)] for k, v in sorted(self.pools.items())})
        return out


def _finish(
    dataset: str, rows: list[dict], arriving: list, keyf, pool_sizes: tuple, cfg: dict
) -> LayoutSplit:
    by: dict = defaultdict(list)
    for r in rows:
        by[r["layout"]].append(r["doc_id"])
    pools: dict[int, list] = {k: [] for k in pool_sizes}
    ev, by_layout = [], {}
    kmax = max(pool_sizes)
    for lay in arriving:
        docs = sorted(by[lay], key=keyf)
        if len(docs) <= kmax:
            raise ValueError(f"layout {lay} has {len(docs)} docs: needs more than {kmax}")
        for k in pool_sizes:
            pools[k] += docs[:k]
        ev += docs[kmax:]
        by_layout[lay] = (docs[:kmax], docs[kmax:])
    arr = set(arriving)
    base = sorted((r["doc_id"] for r in rows if r["layout"] not in arr), key=keyf)
    replay = sorted(draw(base, cfg["replay"]), key=keyf)
    rest = [d for d in base if d not in set(replay)]
    control = sorted(draw(rest, cfg["control"]), key=keyf)
    return LayoutSplit(
        dataset,
        list(arriving),
        base,
        {k: sorted(v, key=keyf) for k, v in pools.items()},
        sorted(ev, key=keyf),
        replay,
        control,
        by_layout,
    )


def build_fatura(rows: list[dict], check: bool = True) -> LayoutSplit:
    """E22-B split from FATURA2 TRAIN export rows ({doc_id, layout, ...}). Pools k = 5 and 20."""
    if any(r.get("split", "train") != "train" for r in rows):
        raise ValueError("E22 splits are built from train rows only")
    templates = sorted({r["layout"] for r in rows}, key=template_number)
    arriving = sorted(draw(templates, FATURA["n_arriving"]), key=template_number)
    if check and tuple(arriving) != FATURA_ARRIVING:
        raise ValueError(f"arriving templates {arriving} != the prereg's {FATURA_ARRIVING}")

    def keyf(d):
        return (template_number(d.split("_")[0]), instance_number(d))

    return _finish("fatura", rows, arriving, keyf, (5, FATURA["pool"]), FATURA)


def build_docile(rows: list[dict], expect_sha256: str | None = None) -> LayoutSplit:
    """E22-C split from DocILE TRAIN export rows. Pool k = 5. expect_sha256 pins the arriving cluster list."""
    if any(r.get("split", "train") != "train" for r in rows):
        raise ValueError("E22 splits are built from train rows only")
    n: dict = defaultdict(int)
    for r in rows:
        n[r["layout"]] += 1
    big = sorted(k for k, v in n.items() if v >= DOCILE["min_docs"])
    arriving = sorted(draw(big, DOCILE["n_arriving"]))
    got = ids_sha256([str(x) for x in arriving])
    if expect_sha256 and got != expect_sha256:
        raise ValueError(f"arriving clusters sha256 {got} != pinned {expect_sha256}")
    return _finish("docile", rows, arriving, lambda d: d, (DOCILE["pool"],), DOCILE)


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs the train exports
    """Print both splits' summaries (sizes + sha256) from the local train exports: the values the configs pin."""
    import argparse

    from oi.train.docile_io import read_export as read_docile
    from oi.train.fatura_io import export_dir, read_export
    from oi.train.sft import docile_export_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="write the summaries (JSON) here as well")
    a = ap.parse_args(argv)
    f = build_fatura(read_export(export_dir(), "train")[0])
    d = build_docile(read_docile(docile_export_dir("rows"), "train")[0], DOCILE_ARRIVING_SHA256_PINNED)
    out = {"fatura": f.summary(), "docile": d.summary()}
    print(json.dumps(out, indent=1))
    if a.out:
        from pathlib import Path

        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":  # pragma: no cover
    main()
