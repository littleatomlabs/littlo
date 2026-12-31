"""train.py — E22 training entry: oi.train.sft.main (UNCHANGED) with three E22 hooks.

Why a wrapper (shared code stays as it is): E22 needs (1) an arm's train-doc
subset (a0 = base layouts; u-new-k / u-rand-n = corrections or control + replay; oi.e22.split), (2) for the update arms
the LoRA of a0's final adapter as the starting point (sft only resumes Trainer checkpoints), and (3) per base the LoRA
target set + the smoke's trainable-parameter check (oi.e22.bases). sft.main reads `load_train_docs` from its module
globals and imports `get_peft_model` from peft inside main, so both are replaced for this process only, before
sft.main runs; everything else (tokenisation, masking, optimiser, schedule, checkpoint/resume, S3 sync, summary) is
sft's. An update starts a fresh Trainer: new optimiser state and a new 3-epoch cosine schedule (prereg arms.u-new-k).
Config: an sft config plus an `e22:` block:
  e22: {dataset: fatura|docile, arm: a0|u-new-<k>|u-rand-<n>|all, base: <oi.e22.bases key>, docs_sha256: <hex>,
        init_adapter: <dir with a0's adapter> (update arms only), check_trainable: true|false}
Writes <ckpt>/<run_tag>/e22_run.json (arm, doc count + sha256, trainable report, init adapter) next to sft's summary.
Usage (host, ~/oi/code): python -m oi.e22.train <config.yaml>
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from oi.e22 import bases as B
from oi.e22 import split as S


def arm_doc_ids(e: dict) -> list[str]:
    """The arm's train doc IDs, rebuilt from the train export (same on every host), checked against docs_sha256."""
    if e["arm"] == "all":
        raise ValueError("arm 'all' needs no doc filter")
    if e["dataset"] == "fatura":
        from oi.train.fatura_io import export_dir, read_export

        sp = S.build_fatura(read_export(export_dir(), "train")[0])
    elif e["dataset"] == "docile":
        from oi.train.docile_io import read_export
        from oi.train.sft import docile_export_dir

        sp = S.build_docile(
            read_export(docile_export_dir("rows"), "train")[0], S.DOCILE_ARRIVING_SHA256_PINNED
        )
    else:
        raise ValueError(f"unknown dataset {e['dataset']}")
    ids = sp.arm_docs(e["arm"])
    if S.ids_sha256(ids) != e["docs_sha256"]:
        raise SystemExit(f"{e['arm']} doc list sha256 {S.ids_sha256(ids)} != config {e['docs_sha256']}")
    return ids


def check_config(cfg: dict) -> dict:
    """Refusals before any model or data is loaded (unit-tested)."""
    e = cfg.get("e22")
    if not e:
        raise SystemExit("config has no e22 block (use oi.train.sft for non-E22 runs)")
    for k in ("dataset", "arm", "base"):
        if k not in e:
            raise SystemExit(f"e22.{k} missing")
    base = B.BASES[e["base"]]
    if (cfg["base_model"], cfg["revision"]) != (base.model, base.revision):
        raise SystemExit(f"base_model/revision {cfg['base_model']}@{cfg['revision']} != registry {e['base']}")
    if cfg.get("target_modules") != base.target_modules:
        raise SystemExit(f"target_modules {cfg.get('target_modules')} != registry {base.target_modules}")
    is_update = e["arm"].startswith("u-")
    if is_update != bool(e.get("init_adapter")):
        raise SystemExit("update arms (u-*) need e22.init_adapter; a0/all must not have one")
    if e["arm"] != "all" and not e.get("docs_sha256"):
        raise SystemExit("e22.docs_sha256 missing")
    if cfg.get("exclude_doc_ids") or cfg.get("corrections_path"):
        raise SystemExit("E22 selects docs itself: exclude_doc_ids / corrections_path must be unset")
    return e


def _same_targets(a, b) -> bool:
    """LoRA target_modules equal: a regex string as given, or the same set of names."""
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return set(a or ()) == set(b or ())


def install_hooks(
    cfg: dict,
    out_dir: Path,
    ids: list[str] | None = None,
    sft_mod=None,
    peft_mod=None,
    trainer_cls=None,
) -> dict:
    """Replace sft.load_train_docs (doc filter), peft.get_peft_model (init adapter / targets / trainable check) and
    guard Trainer.train. Fails CLOSED: if sft stops calling either hook (a module-level import, a
    renamed loader, another trainer), training refuses before step 1, and main() refuses after the run.
      - the get_peft hook refuses unless the doc filter fired (every arm but 'all');
      - Trainer.train refuses unless the get_peft hook fired, the filter fired (arm != all) and e22_run.json exists;
      - check_fired() (main, after sft.main) refuses unless all of that happened.
    ids / sft_mod / peft_mod / trainer_cls are injectable for the stub tests (tests/test_e22_hooks.py)."""
    if sft_mod is None:
        import oi.train.sft as sft_mod
    if peft_mod is None:
        import peft as peft_mod
    if trainer_cls is None:
        from transformers import Trainer as trainer_cls

    e = cfg["e22"]
    base = B.BASES[e["base"]]
    state = {"filter": e["arm"] == "all", "peft": False, "out": out_dir / "e22_run.json"}
    rec: dict = {
        "schema": "e22_run_v1",
        "arm": e["arm"],
        "base": e["base"],
        "dataset": e["dataset"],
        "state": state,
    }
    if e["arm"] != "all":
        keep = set(ids if ids is not None else arm_doc_ids(e))
        if len(keep) == 0:
            raise SystemExit("empty doc list")
        real_load = sft_mod.load_train_docs

        def load_filtered(c):
            docs, info = real_load(c)
            out = [d for d in docs if d.doc_id in keep]
            if len(out) != len(keep):
                raise SystemExit(f"{len(keep) - len(out)} of the arm's docs are not in the train export")
            rec["docs"] = [len(out), e["docs_sha256"]]
            state["filter"] = True
            return out, {**info, "e22_docs": [len(out), e["docs_sha256"]]}

        sft_mod.load_train_docs = load_filtered
    real_get = peft_mod.get_peft_model

    def get_peft(model, lcfg, *a, **k):
        if not state["filter"]:
            raise SystemExit(
                "E22 doc filter did not run before get_peft_model (sft changed?): refusing to train"
            )
        if e.get("init_adapter"):
            m = peft_mod.PeftModel.from_pretrained(model, e["init_adapter"], is_trainable=True)
            old = m.peft_config["default"]
            for f in ("r", "lora_alpha", "lora_dropout"):
                if getattr(old, f) != getattr(lcfg, f):
                    raise SystemExit(f"init adapter {f} {getattr(old, f)} != config {getattr(lcfg, f)}")
            if not _same_targets(old.target_modules, lcfg.target_modules):
                raise SystemExit(
                    f"init adapter target_modules {old.target_modules} != config {lcfg.target_modules}"
                )
            rec["init_adapter"] = {"dir": e["init_adapter"], "s3": e.get("init_adapter_s3", "")}
        else:
            if base.target_parameters:
                lcfg.target_parameters = list(base.target_parameters)
            m = real_get(model, lcfg, *a, **k)
        rep = B.trainable_report(m.named_parameters())
        n_layers = getattr(getattr(model, "config", None), "num_hidden_layers", None)
        bad = (
            B.check_report(base, rep, n_layers) if e.get("check_trainable", True) else ["check_trainable off"]
        )
        rec["trainable"] = rep
        rec["trainable_check"] = "PASS" if not bad else bad
        state["peft"] = True
        state["out"].write_text(json.dumps({k: v for k, v in rec.items() if k != "state"}, indent=1))
        print(f"E22 trainable {rep['total']:,} check {rec['trainable_check']}", flush=True)
        if bad:
            raise SystemExit(f"trainable-parameter check failed: {bad}")
        return m

    peft_mod.get_peft_model = get_peft
    real_train = trainer_cls.train

    def guarded_train(self, *a, **k):
        check_fired(rec)  # before step 1
        return real_train(self, *a, **k)

    trainer_cls.train = guarded_train
    return rec


def check_fired(rec: dict) -> None:
    """Refuse unless the doc filter (arm != all) and the get_peft hook ran and e22_run.json was written."""
    st = rec["state"]
    missing = [n for n, ok in (("doc filter", st["filter"]), ("get_peft hook", st["peft"])) if not ok]
    if not st["out"].exists():
        missing.append("e22_run.json")
    if missing:
        raise SystemExit(f"E22 hooks did not take effect ({', '.join(missing)}): refusing (sft changed?)")


def write_started(out_dir: Path, git_sha: str) -> dict:
    """Once per run (never overwritten on resume): UTC start + the code sha this host runs. oi.e22.gate checks that the
    headroom file was committed before the earliest update-arm start and is in that code."""
    from datetime import UTC, datetime

    p = out_dir / "e22_started.json"
    if not p.exists():
        p.write_text(
            json.dumps({"started_utc": datetime.now(UTC).isoformat(timespec="seconds"), "git_sha": git_sha})
        )
    return json.loads(p.read_text())


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a GPU host
    import sys

    import oi.train.sft as sft

    path = (argv or sys.argv[1:])[0]
    cfg = sft.load_config(path)
    check_config(cfg)
    out_dir = Path(os.environ.get("OI_CKPT_DIR", str(Path.home() / "oi/ckpt"))) / cfg["run_tag"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e22_run.json").unlink(missing_ok=True)  # a resumed attempt must write its own record again
    write_started(out_dir, os.environ.get("OI_GIT_SHA", ""))
    rec = install_hooks(cfg, out_dir)
    sft.main(path)
    check_fired(rec)  # after the run too: a trainer that bypassed Trainer.train is caught here


if __name__ == "__main__":  # pragma: no cover
    main()
