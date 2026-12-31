"""sft.py — QLoRA supervised fine-tuning of a base model on the TRAIN split: CORD v2 (E02, default) or DocILE (E12).

Why plain transformers + peft + bitsandbytes (not Unsloth) as the default: Qwen3.5 / Gemma 4 are new multimodal-class
architectures and Unsloth support was not verified; this stack is the least surprising. Unsloth stays an
optional later speed-up. [UNVERIFIED until the GPU smoke run on Qwen3.5-0.8B.]
Why loss on target tokens only: we want to learn the mapping text -> JSON, not to model the OCR text.
Why checkpoint every `save_steps` + S3 sync + auto-resume: AWS jobs must survive a dropped session (the project's compute
rules); `oi-aws.sh run` re-runs this command until exit 0 and this script resumes from the latest checkpoint.
Why a deterministic seed everywhere: the 3-seed variance study (WP7) must differ only by seed.
Data hygiene: only split "train" is read here (rule 6). Dev is used by the dev evaluation for model selection; test never.
E19 addition (2026-12-11; additive): `dataset: fatura` reads the FATURA2 train export (oi.train.fatura_io; hash +
doc IDs checked) with the FATURA2 prompt (oi.train.prompt_fatura, fatura_prompt_v1). Nothing else changes.
E12 additions (2026-12-02; all additive, a config without `dataset` behaves exactly as before):
* `dataset: docile` reads the laptop export of DocILE train (oi.train.docile_io; hash + doc IDs checked) rendered in
  `input_order` (rows | native, decided by E11), with the DocILE prompt (oi.train.prompt_docile).
* `drop_over_tokens: 8192` drops TRAIN docs whose input + target exceed 8,192 tokens (~0.2% of train). The
  dropped doc IDs are logged and written to train_summary.json, so the training set is exactly reproducible.
* `save_epoch_adapters: true` saves the adapter at the end of every epoch (adapter-ep<N>/): the E12 grid scores epoch
  checkpoints of one run instead of training one run per epoch count (pre-registered in prereg/E12-*.yaml).
* `stop_after_epoch: k` stops after epoch k while keeping the schedule of `epochs` (the grid cell's protocol).
* `target_only_logits: true` computes logits only at supervised (target) positions and the cross-entropy in fp32 chunks
  under activation checkpointing. Why: at 8k tokens the full-sequence 248k-vocab logits plus their fp32 loss copy need
  ~15 GB and OOM'd the L40S in the E12 smoke (2026-12-02). Same objective as the default loss: summed token CE over
  target tokens divided by the number of target tokens in the accumulation window (num_items_in_batch).
E13/E14 additions (2026-12-02; additive; configs without these keys are unchanged):
* `exclude_doc_ids: <path>` leaves the TRAIN docs listed in that JSON file (key `ids`) out of training. Why: the E13
  analysis adapter is trained on train minus train-hold (oi.datalayer.docile_hold), so its failures on train-hold are
  held-out failures and dev stays untouched by the data layer.
* DocILE corrections: with `dataset: docile`, `corrections_path` is resolved against the data dir ($OI_DATA_DIR on
  instances, <project>/data on the laptop; the file is DocILE-derived and never in git), every row's source_doc_id must
  be a doc ID of the TRAIN export, and `corrections_sha256` (required) must match the file, so B-replay provably
  replays the same bytes as A-v2-d.
Usage: python -m oi.train.sft configs/e02_<name>.yaml
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

IGNORE = -100


def latest_checkpoint(out_dir: Path) -> Path | None:
    """Highest-numbered `checkpoint-N` dir that finished writing (has trainer_state.json), else None."""
    best, best_n = None, -1
    for p in out_dir.glob("checkpoint-*"):
        m = re.fullmatch(r"checkpoint-(\d+)", p.name)
        if m and (p / "trainer_state.json").exists() and int(m.group(1)) > best_n:
            best, best_n = p, int(m.group(1))
    return best


def mask_labels(prompt_ids: list[int], target_ids: list[int], max_len: int) -> tuple[list[int], list[int]]:
    """input_ids = prompt + target (+EOS already in target_ids); labels = IGNORE on the prompt. Truncate to max_len.

    Truncation cuts the END (the target tail), which would teach broken JSON, so callers must check `truncated`
    counts; CORD max total is ~1.1k tokens so max_len 1536 truncates nothing (asserted in the run log).
    """
    ids = prompt_ids + target_ids
    labels = [IGNORE] * len(prompt_ids) + target_ids
    return ids[:max_len], labels[:max_len]


def load_corrections(path: str | Path) -> list:
    """Read a data-layer corrections.jsonl into Example-like rows (additive hook for E03/E04).

    Why here: the training set stays "train split + corrections built from train only"; rows carry `source_doc_id`
    (a train doc) so the hygiene check below can refuse anything else. Default behaviour (no `corrections_path`) is unchanged.
    """
    from types import SimpleNamespace

    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    bad = [r["id"] for r in rows if not str(r.get("source_doc_id", "")).startswith("train-")]
    if bad:
        raise ValueError(f"corrections must derive from the train split only; offending ids: {bad[:3]}")
    return [SimpleNamespace(doc_id=r["id"], text=r["text"], target=r["target"]) for r in rows]


def data_root() -> Path:
    """$OI_DATA_DIR on instances (oi-aws.sh run sets it), else <project>/data on the laptop."""
    import os

    base = os.environ.get("OI_DATA_DIR")
    if base:
        return Path(base)
    for p in Path(__file__).resolve().parents:
        if (p / "CLAUDE.md").exists():
            return p / "data"
    raise FileNotFoundError("no data folder found: set OI_DATA_DIR (REPRODUCE-FATURA2 §1)")


def load_docile_corrections(path: str | Path, sha256: str, train_ids: set[str]) -> list:
    """DocILE corrections (E13/E14): hash-checked, train-only rows as Example-like objects."""
    import hashlib
    from types import SimpleNamespace

    p = Path(path) if Path(path).is_absolute() else data_root() / path
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != sha256:
        raise ValueError(f"{p}: sha256 {got} != config corrections_sha256 {sha256}")
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    bad = [r["id"] for r in rows if r.get("source_doc_id") not in train_ids]
    if bad:
        raise ValueError(f"corrections must derive from the train split only; offending ids: {bad[:3]}")
    return [SimpleNamespace(doc_id=r["id"], text=r["text"], target=r["target"]) for r in rows]


def apply_exclusions(docs: list, cfg: dict) -> tuple[list, list[str]]:
    """Drop the train docs listed in cfg['exclude_doc_ids'] (path to JSON with `ids`; relative to the code dir)."""
    if not cfg.get("exclude_doc_ids"):
        return docs, []
    ids = set(json.loads(Path(cfg["exclude_doc_ids"]).read_text())["ids"])
    missing = ids - {d.doc_id for d in docs}
    if missing:
        raise ValueError(f"exclude_doc_ids lists {len(missing)} IDs that are not train docs")
    return [d for d in docs if d.doc_id not in ids], sorted(ids)


def docile_export_dir(order: str) -> Path:
    """Where the E12 export of one input order lives: $OI_DATA_DIR/train-e12/<order> on instances (oi-aws.sh run sets
    OI_DATA_DIR=~/oi/data), else <project>/data/train-e12/<order> on the laptop."""
    import os

    from oi.train.docile_io import default_root

    base = os.environ.get("OI_DATA_DIR")
    return (Path(base) / "train-e12" if base else default_root()) / order


def load_train_docs(cfg: dict) -> tuple[list, dict]:
    """TRAIN docs for the configured dataset as objects with .doc_id/.text/.target, plus provenance info. Only the
    train split is ever read here (rule 6)."""
    from types import SimpleNamespace

    if cfg.get("dataset", "cord") == "docile":
        from oi.train.docile_io import read_export

        order = cfg["input_order"]
        rows, info = read_export(docile_export_dir(order), "train")
        docs = [SimpleNamespace(doc_id=r["doc_id"], text=r["text"], target=r["target"]) for r in rows]
        return docs, {"export": info, "export_sha256_train": info["files"]["train"]}
    if cfg.get("dataset", "cord") == "fatura":  # E19: FATURA2 train export, one rendering
        from oi.train.fatura_io import export_dir, read_export

        rows, info = read_export(export_dir(), "train")
        docs = [SimpleNamespace(doc_id=r["doc_id"], text=r["text"], target=r["target"]) for r in rows]
        return docs, {"export": info, "export_sha256_train": info["files"]["train"]}
    from oi.data.cord import load_split

    return load_split("train"), {}


def prompt_builder(cfg: dict):
    """(build_user_message, target_text) for the configured dataset."""
    if cfg.get("dataset", "cord") == "docile":
        from oi.train import prompt_docile as P
    elif cfg.get("dataset", "cord") == "fatura":
        from oi.train import prompt_fatura as P
    else:
        from oi.train import prompt as P
    return P.build_user_message, P.target_text


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for k in ("name", "run_tag", "base_model", "revision", "lora_r", "lora_alpha", "lr", "epochs", "seed"):
        if k not in cfg:
            raise ValueError(f"config missing {k}")
    return cfg


def s3_sync(
    local: Path, bucket: str, agent: str, tag: str, step: object = None, status_file: Path | None = None
) -> bool:
    """Upload checkpoints under s3://<bucket>/<agent>/<tag>/ only. Returns True if the sync worked.

    Failure must not kill training, but it must be LOUD (the E17 slip): a non-zero return code or an
    exception prints `!!! S3-SYNC-FAILED: ... (checkpoint step N)` to stderr (the job log under `oi-aws.sh run`) and,
    when the host status file's folder exists (~/oi/logs/S3-STATUS, written by ops/aws/host/oi-s3-sync.sh), records
    `FAILED <utc> sft-checkpoint <detail>` there, the same format the host sync uses, so `oi-aws.sh status` sees it.
    If that status file cannot be written (OSError: root-owned, full disk, a directory), a second `!!! S3-STATUS NOT
    WRITTEN` line is printed and training still continues.
    """
    dest = f"s3://{bucket}/{agent}/{tag}/"
    try:
        rc = subprocess.run(
            ["aws", "s3", "sync", str(local), dest, "--only-show-errors"], check=False, timeout=900
        ).returncode
        detail = None if rc == 0 else f"aws s3 sync to {dest} exited {rc}"
    except Exception as e:  # noqa: BLE001 - any failure (timeout, no aws CLI) is reported, never raised
        detail = f"aws s3 sync to {dest} raised {type(e).__name__}: {e}"
    if detail is None:
        return True
    where = f" (checkpoint step {step})" if step is not None else ""
    print(
        f"!!! S3-SYNC-FAILED: {detail}{where} (checkpoints are NOT being saved to S3; ask the project owner to give the instance an S3 role in the AWS console)",
        file=sys.stderr,
        flush=True,
    )
    st = status_file if status_file is not None else Path.home() / "oi" / "logs" / "S3-STATUS"
    try:  # the status write must never crash training (root-owned file, full disk, a directory)
        if st.parent.is_dir():
            from datetime import UTC, datetime

            ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            st.write_text(f"FAILED {ts} sft-checkpoint {detail}{where}\n")
    except OSError as e:
        print(
            f"!!! S3-STATUS NOT WRITTEN: {st}: {type(e).__name__}: {e} (the S3 failure above still stands)",
            file=sys.stderr,
            flush=True,
        )
    return False


def main(cfg_path: str) -> None:  # pragma: no cover - needs GPU stack (torch, peft, bitsandbytes)
    import os

    # E14 GPU-hour accounting counts the whole process (model load + tokenisation + train)
    t_process = time.time()
    # less fragmentation for 8k sequences of varying length (E12); must be set before CUDA initialises
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    cfg = load_config(cfg_path)
    agent = os.environ.get("OI_AGENT", "train")
    bucket = os.environ.get("OI_BUCKET", "")
    out_dir = Path(os.environ.get("OI_CKPT_DIR", str(Path.home() / "oi/ckpt"))) / cfg["run_tag"]
    out_dir.mkdir(parents=True, exist_ok=True)
    max_len = int(cfg.get("max_len", 1536))

    tok = AutoTokenizer.from_pretrained(cfg["base_model"], revision=cfg["revision"], trust_remote_code=False)
    docs, data_info = load_train_docs(cfg)
    build_msg, tgt_text = prompt_builder(cfg)
    if cfg.get("smoke_doc_ids"):  # smoke only: named train docs (e.g. the longest ones, to test memory at 8k)
        want = set(cfg["smoke_doc_ids"])
        docs = [d for d in docs if d.doc_id in want]
    if cfg.get("limit_docs"):  # smoke only
        docs = docs[: int(cfg["limit_docs"])]
    docs, excluded = apply_exclusions(docs, cfg)  # E13 analysis adapter only; no-op without the key
    if excluded:
        print(f"- excluded {len(excluded)} train docs listed in {cfg['exclude_doc_ids']}", flush=True)
    if cfg.get("corrections_path") and cfg.get("dataset", "cord") == "docile":  # E13/E14 data layer v1
        train_ids = {d.doc_id for d in load_train_docs(cfg)[0]}
        docs = docs + load_docile_corrections(cfg["corrections_path"], cfg["corrections_sha256"], train_ids)
        print(f"+ corrections from {cfg['corrections_path']} ({cfg['corrections_sha256'][:12]})", flush=True)
    elif cfg.get(
        "corrections_path"
    ):  # E03/E04: data-layer corrections (train-derived only), appended after the train docs
        docs = docs + load_corrections(cfg["corrections_path"])
        print(f"+ corrections from {cfg['corrections_path']}", flush=True)

    rows, truncated, dropped, n_tokens = [], 0, [], 0
    drop_limit = cfg.get("drop_over_tokens")
    for d in docs:
        if drop_limit:
            from oi.train.docile_io import over_limit

            n_in = len(tok(d.text, add_special_tokens=False)["input_ids"])
            n_tg = len(tok(json.dumps(d.target, ensure_ascii=False), add_special_tokens=False)["input_ids"])
            if over_limit(n_in, n_tg, int(drop_limit)):
                dropped.append(d.doc_id)
                continue
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": build_msg(d.text)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(tgt_text(d.target) + (tok.eos_token or ""), add_special_tokens=False)["input_ids"]
        ids, labels = mask_labels(p_ids, t_ids, max_len)
        truncated += int(len(p_ids) + len(t_ids) > max_len)
        n_tokens += len(ids)
        rows.append({"input_ids": ids, "labels": labels})
    max_seq = max(len(r["input_ids"]) for r in rows)
    print(
        f"train docs {len(rows)}, dropped over {drop_limit} tokens {len(dropped)} {dropped}, truncated {truncated}, "
        f"tokens {n_tokens}, longest {max_seq}",
        flush=True,
    )
    if truncated:
        raise SystemExit("truncation would cut JSON targets: raise max_len")

    class DS(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            return rows[i]

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch])
        lab = torch.tensor([b["labels"] + [IGNORE] * (n - len(b["labels"])) for b in batch])
        att = torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch])
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        revision=cfg["revision"],
        quantization_config=bnb,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            target_modules=cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    class Sync(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            if bucket:
                s3_sync(out_dir, bucket, agent, cfg["run_tag"], step=state.global_step)

        def on_epoch_end(self, args, state, control, **kw):
            # E12 grid: an adapter per epoch (adapter-ep1, -ep2, ...); a resumed run keeps the ones already on disk
            if cfg.get("save_epoch_adapters"):
                ep = int(round(state.epoch or 0))
                model.save_pretrained(out_dir / f"adapter-ep{ep}")
                tok.save_pretrained(out_dir / f"adapter-ep{ep}")
                print(f"saved adapter-ep{ep} at step {state.global_step}", flush=True)
            # E12 early-cell protocol: keep the full `epochs` cosine schedule but stop after epoch k, so a seed run
            # reproduces a grid cell "end of epoch k of the 3-epoch run", as E12 pre-registered
            if cfg.get("stop_after_epoch") and int(round(state.epoch or 0)) >= int(cfg["stop_after_epoch"]):
                control.should_training_stop = True
                print(
                    f"stop_after_epoch {cfg['stop_after_epoch']}: stopping at step {state.global_step}",
                    flush=True,
                )

    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=int(cfg.get("batch_size", 8)),
        gradient_accumulation_steps=int(cfg.get("grad_accum", 2)),
        learning_rate=cfg["lr"],
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # float < 1 = fraction of total steps (transformers 5 replaced warmup_ratio)
        bf16=True,
        logging_steps=5,
        save_steps=int(cfg.get("save_steps", 25)),
        save_total_limit=2,
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        report_to=[],
        remove_unused_columns=False,
        gradient_checkpointing=True,
    )

    class TargetOnlyLossTrainer(Trainer):
        """Loss on target tokens only, without full-sequence logits (cfg target_only_logits; see module docstring)."""

        chunk = 2048

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            import torch.nn.functional as F
            from torch.utils.checkpoint import checkpoint

            labels = inputs.pop("labels")
            nxt = labels[:, 1:]  # position p predicts token p+1
            keep = torch.cat([nxt != IGNORE, torch.zeros_like(nxt[:, :1], dtype=torch.bool)], dim=1)
            out = model(**inputs, logits_to_keep=keep)  # (n_target, vocab), row-major order of `keep`
            logits, tgt = out.logits, nxt[nxt != IGNORE]

            def ce(lg, t):
                return F.cross_entropy(lg.float(), t, reduction="sum")

            total = sum(
                checkpoint(ce, logits[i : i + self.chunk], tgt[i : i + self.chunk], use_reentrant=False)
                for i in range(0, tgt.numel(), self.chunk)
            )
            n = num_items_in_batch if num_items_in_batch is not None else tgt.numel()
            loss = total / n
            return (loss, out) if return_outputs else loss

    trainer_cls = TargetOnlyLossTrainer if cfg.get("target_only_logits") else Trainer
    trainer = trainer_cls(
        model=model, args=args, train_dataset=DS(), data_collator=collate, callbacks=[Sync()]
    )
    resume = latest_checkpoint(out_dir)
    print(f"resume from {resume}" if resume else "fresh start", flush=True)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    wall = time.time() - t0
    (out_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "config": cfg,
                "train_wall_s": wall,
                "gpu": torch.cuda.get_device_name(0),
                # E12 additions: the exact training set and its size (resumed runs: wall time covers this attempt only)
                "n_train_docs": len(rows),
                "dropped_over_tokens": dropped,
                "train_tokens_per_epoch": n_tokens,
                "longest_seq": max_seq,
                "git_sha": os.environ.get("OI_GIT_SHA", ""),
                "excluded_doc_ids": len(excluded),  # E13 analysis adapter (0 otherwise)
                "process_wall_s": time.time() - t_process,  # this attempt, from process start (E14 C2)
                "n_corrections": sum(1 for d in docs if "+" in str(d.doc_id)),
                **data_info,
            }
        )
    )
    if bucket:
        s3_sync(out_dir, bucket, agent, cfg["run_tag"], step="final")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv[1])
