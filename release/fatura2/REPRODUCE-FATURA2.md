<!-- REPRODUCE-FATURA2.md: how to rebuild the FATURA2 results of the three Littlo adapters from a clean clone.
Every number names its source in the Sources list at the end: a run manifest in runs/manifests/ or a gate file in
release/fatura2/gates/. Times, GPU types and prices come from those records, not from estimates. The internal run names
(A-v1-f, granite-stack-d, e22-phi4-stack-d) are kept because the records use them. Code and adapters: Apache-2.0; the 14B merged and GGUF
files also hold Microsoft's phi-4 part, which stays under MIT (see NOTICE). -->

# Reproducing the FATURA2 results: A-v1-f, granite-stack-d and e22-phi4-stack-d

**The numbers** (f1_fatura_v1 on the 1,400 test documents of the 7 FATURA2 test templates, which were held out from training):

| adapter (release repo) | base | test F1 | template t-interval (7 templates, df 6) | USD per 1k docs (serving_ref_v1) | source |
|---|---|---|---|---|---|
| A-v1-f (seed 44; `littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0`) | Qwen/Qwen3.5-9B @`c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 0.981 | [0.944, 1.023] | 0.035 | [r1] |
| granite-stack-d (seed 44; `littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0`) | ibm-granite/granite-4.2-8b @`a7042144125ce5ae64f89610e8289647fc000b9a` | 0.9739 | [0.8861, 1.0408] | 0.0264 | [r2] |
| e22-phi4-stack-d (seed 43; `littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0`) | microsoft/phi-4 @`2db69c1c3e91a05d2c64a3185acfbaf36f744e25` | 0.9600 | [0.9127, 1.0062] | 0.0424 | [r3] |

- Manifests:
  - `runs/manifests/E19-train-e19-a-v1-f-test-20261211-1854.json` (inference and scoring code `6a95f4a`).
  - `runs/manifests/E21-loop-e21-granite-stack-d-test-20261213-0308.json` (code `fda5a68`).
  - `runs/manifests/E22-loop-e22-phi4-stack-d-test-20261213-1657.json` (code `9a06668`).
- Steps 1–3 and 7 run on CPU. Steps 4–6 and the dev runs in section 9 need one NVIDIA L40S (48 GB).
- t-intervals that run past 1.0 are reported as computed. They are symmetric around the mean of the 7 per-template F1s,
  and they are not clipped (prereg rule).
- Licences: the code and the adapter weights are Apache-2.0 (`LICENSE`, `NOTICE`); the weights are on Hugging Face,
  one repo per adapter. The bases keep their own licences (Apache-2.0 for Qwen3.5-9B and granite-4.2-8b, MIT for
  phi-4; copies in this folder). FATURA2 is CC BY 4.0 and is not included.

## 0. What you need
- Python ≥ 3.11 on the laptop and [uv](https://docs.astral.sh/uv/). We ran the CPU steps on Python 3.13; a clean-clone
  check with uv's default choice, Python 3.14, ran steps 1–3 and the step-4 export. GPU hosts use Python 3.13 with
  vLLM 0.34.0: on 3.11 and 3.12, uv resolves vLLM 0.5.0, which cannot load Qwen3.5.
- The FATURA2 release from Zenodo (CC BY 4.0, no access form; step 2).
- For steps 4–6 and the dev runs in section 9: one L40S. We served on AWS `g6e.xlarge` (1× L40S, 4 vCPU, us-east-1) at 1.861 USD/h
  (`ops/serving_reference.yaml`, version serving_ref_v1).

## 1. Environment
The data loaders read and write under one data folder, set by `OI_DATA_DIR`. It is a folder of your own, outside the
clone (the `data/` folder is never committed), and it holds `fatura/` (step 2) and the exports (`train-e19/`,
`train-e19-test/`; steps 4 and 6). Set it in every shell before steps 2 to 7 and before the commands in sections 8 and 9, on the laptop and on the GPU host. The tests run without it.

The first command below gets the code and moves into it; the second makes the data folder (the parent of `fatura/`)
and sets `OI_DATA_DIR`. `uv sync --extra dev`
installs what the laptop needs: data, export, scoring and tests. `make check` runs ruff and pytest on synthetic data, so
the folder may still be empty. Three tests are skipped in a fresh clone, with bash, zsh and jq installed (more without them): one needs the CORD download, one needs every
private run manifest, and one ssh-rules case is covered by another test.
```bash
git clone https://github.com/littleatomlabs/littlo && cd littlo
mkdir -p ../oi-data && export OI_DATA_DIR="$(cd ../oi-data && pwd)"
uv sync --extra dev
make check
```
On the GPU host, clone the repository and set `OI_DATA_DIR` the same way (jobs started with `ops/aws/oi-aws.sh run`
already get `OI_DATA_DIR=~/oi/data` there, so put the data under `~/oi/data` and do not override it), then:
```bash
uv sync --python 3.13 --extra dev --extra gpu --extra train --extra fla
```

## 2. FATURA2 data (CC BY 4.0; not redistributed here)
FATURA2 is published by its authors on Zenodo (record 10371464) with the paper arXiv:2311.11856. It is also on Hugging
Face as `mathieu1256/FATURA2-invoices`; at revision `bcbb2fbb3c4701b87f5659ecbfbc55ad695aac21` that copy carries the same
licence. We train and score from the **Zenodo** files, because only they carry the authors' split (step 3).
1. Download `FATURA2.zip` (690,717,658 bytes) from Zenodo record 10371464.
   Its sha256 is `984e3812b8b7c632e668a2dd92afab5ae44631face24efe53e543910e5fca474` (`shasum -a 256 FATURA2.zip`).
2. Extract it so that `$OI_DATA_DIR/fatura/zenodo/extracted/invoices_dataset_final/` exists:
   ```bash
   mkdir -p "$OI_DATA_DIR/fatura/zenodo/extracted"
   unzip -q FATURA2.zip -d "$OI_DATA_DIR/fatura/zenodo/extracted"
   ```
   - Two annotation folders are read: `Annotations/layoutlm_HF_format/` and `Annotations/Original_Format/`.
   - `OI_DATA_DIR` (step 1) is the parent of `fatura/`.
3. Check that your files match ours. This is a content hash over the annotation files the loader reads:
   ```bash
   uv run python -m oi.data.fatura verify
   ```
   It prints:
   ```text
   ok: FATURA2 files match d27ad89d1cfcc2954b96fa3451122be25e6097362845fbb258ce535820e2359c
   ```
   If it says that the files differ, check first that the folder in step 2 is right.
   The images are not used; the models read text only.

## 3. The split: the authors' own, template-held-out (frozen as doc IDs)
The official annotation file names carry the authors' split (`<Template>_<Instance>_hugg_{train,dev,test}.json`). Whole
templates (layouts) are held out. This split is encoded only in those file names: the release's Zenodo description
gives two other splits (a random split within each template, and one in which dev and test share templates), and the
file-name split differs from both. The archive's `strat1_*.csv` and `Strat2_Split.txt` files hold those two other splits;
we don't use them.

| split | templates | docs |
|---|---|---|
| train | 36 | 7,200 |
| dev | 7 (Template 2, 4, 7, 12, 24, 39, 48) | 1,400 |
| test | 7 (Template 3, 10, 11, 23, 30, 49, 50) | 1,400 |

- Frozen as `oi/data/splits/fatura_official_v1.json`, sha256
  `92d70955820e81e1c86db169dfaed71965cddac707de04ce6973cf01ce575b32`.
- Recompute it from your files:
  ```bash
  uv run python -m oi.data.fatura check-split
  ```
  It prints `recomputed split == frozen file: True` and the counts.
- **De-dup:** no exact or near duplicates across splits (0 at a 0.9 threshold, and 0 at 0.8), so there is no de-dup
  column (our data check before training).
- Because this is the authors' split, anyone using the official files gets the same split. Our test templates are also
  the Hugging Face copy's test set.

## 4. Export and train (GPU, ≈ 3 h per adapter)
**Input and target.**
- **Input:** the layoutlm word stream, with blocks rendered as visual rows (`oi.data.fatura.render_text`). There is one
  rendering, so there is no input-order choice.
- **Target:** `{"fields": {field: [value]}}` over 20 fields. Each value is the official text with whitespace collapsed
  and its printed label stripped by fixed rules made from the **train** templates only (`oi/data/fatura.py`).
- No line items: FATURA2 has no line-item labels.

The export writes `$OI_DATA_DIR/train-e19/{train,dev}.jsonl` and `export.json`, with no test rows:
```bash
uv run python -m oi.train.fatura_io export
```
The export we trained and dev-scored on has these sha256 values:
- `train.jsonl`: `3ffcda7def2fcfa397d1b62c8f54f64a095e83ba2b4b42749ebe9e6f568e20b1` (`train` in the three
  `gates/*-train_summary.json` files);
- `dev.jsonl`: `251a64e8bc4c1e1ed86944409fd13998f7d14667ed30832850d5c29331cbac41` (`data_revision` in every E19/E21/E22
  dev manifest of an open model). The test split is not exported here; see step 6.

**Recipe** (frozen in the E19 pre-registration before training; the full settings are below and in
`configs/e19_a_g1_s4*.yaml`; E21 changed only the base and its LoRA target-module names). Its
settings were tuned in sweeps on Qwen3.5-9B (E02 on CORD, E12 on DocILE) and not re-tuned for granite (the tuned-on-A disclosure) or phi-4 (E22):
- QLoRA: 4-bit nf4, double quantisation, bf16 compute;
- LoRA r 32, α 64, dropout 0.05 on the q, k, v, o, gate, up and down projections (on Qwen3.5-9B the attention projections are
  matched only in its 8 full-attention layers: 58,195,968 trainable parameters; granite 98,959,360; phi-4 uses its fused
  names `qkv_proj`/`gate_up_proj` plus `o_proj`/`down_proj`, 111,411,200; see the model cards);
- lr 1e-4, cosine schedule, 5% warmup;
- 3 epochs, batch 1 × gradient accumulation 16, max_len 2,048, loss on target tokens only;
- all 7,200 train docs.

| adapter | config | measured training | source |
|---|---|---|---|
| A-v1-f | `configs/e19_a_g1_s44.yaml` (seed 44) | 3.0 h on one L40S (g6e.2xlarge) (`train_summary.json` `train_wall_s`) | [r25, r4] |
| granite-stack-d | `configs/e21_granite_stack_s44.yaml` (seed 44; adds `target_modules` for granite's layer names) | 1,350 steps (7,200 docs × 3 epochs ÷ effective batch 16), 12,256 s (≈ 3.4 h) on one L40S (g6e.2xlarge) (`train_summary.json` `train_wall_s`) | [r26, r5] |
| e22-phi4-stack-d | `configs/e22_phi4_stack_s43.yaml` (seed 43; phi-4's `target_modules`; an `e22:` block read by `oi.e22.train`) | 1,350 steps (7,200 docs × 3 epochs ÷ effective batch 16), 9,834 s (≈ 2.7 h) on one L40S (`train_summary.json` `train_wall_s`) | [r27, r6] |

```bash
uv run python -m oi.train.sft configs/e19_a_g1_s44.yaml
uv run python -m oi.train.sft configs/e21_granite_stack_s44.yaml
uv run python -m oi.e22.train configs/e22_phi4_stack_s43.yaml
```
- `oi.e22.train` is `oi.train.sft` plus E22's check of the target modules and the trainable parameter count.
- Training runs on the GPU host and reads `$OI_DATA_DIR/train-e19` there, so the export above must be in that folder on
  the host (copy it, or run the export on the host). Each run saves its adapter to `$OI_CKPT_DIR/<run_tag>/adapter`
  (default `~/oi/ckpt/<run_tag>/adapter`; `<run_tag>` is set in the config).
- On AWS we ran these through `ops/aws/oi-aws.sh` (tmux, checkpoints, resume, verified pulls; its header comment lists
  the commands and settings).
  The queue scripts were `scripts/e19_queue.sh` (E19), `scripts/e21_queue.sh` (E21) and `scripts/e22_queue.sh` (E22).
  `scripts/e22_queue.sh` refuses to train phi-4 without our phi-4 smoke result, which is not included, so its phi-4
  training does not run from this repository; it shows what we ran.
- **A retrain will not be byte-identical** (GPU nondeterminism), so compare dev F1 instead. Expected dev F1 for the
  same recipe and seeds:
  - Qwen3.5-9B, 5 seeds: 0.9823 / 0.9582 / 0.9854 / 0.9753 / 0.9373 (seeds 42–46). Mean 0.9677, SD 0.0200
    [r7, r8, r9, r10, r4].
  - granite-4.2-8b, 3 seeds: 0.9880 / 0.9998 / 0.9999 (seeds 42–44). Mean 0.9959, SD 0.0068 [r11, r12, r5, r13].
  - phi-4, 3 seeds: 0.9839 / 0.9840 / 0.9840 (seeds 42–44). Mean 0.9840, SD 0.00009 [r14, r6, r15, r16].
  - **The seed spread is real.** On Qwen, the low seeds lose whole held-out templates, not a little everywhere
    (per-template scores in the dev manifests above). Train more than one seed.
- **Expected bytes of our adapters:**
  - A-v1-f: per-file sha256 in `prereg/E19-g1-test-selection.yaml` (`adapter.sha256`). Example:
    `adapter_model.safetensors` `aa72fe01…4ace`, 232,818,064 bytes.
  - granite-stack-d: all seven sha256s in `CHECKSUMS-granite-stack-s44.txt`. Example: `adapter_model.safetensors`
    `5905959f…110d`, 395,912,984 bytes.
  - e22-phi4-stack-d: all seven sha256s in `CHECKSUMS-phi4-stack-s43.txt`. Example: `adapter_model.safetensors`
    `d8f12475…791a`, 445,688,440 bytes.
- **Why these seeds.** Each was picked on dev by a frozen rule, so each pick's dev score is optimistic. The seed mean is
  the fair dev estimate.
  - A-v1-f is the dev-best of 5 seeds, with ties going to the lower seed ([r4]; `prereg/E19-g1-test-selection.yaml`).
  - granite-stack-d is the stack_d seed named by the E21-D gate file `gate-e21d-granite.json` [r13].
  - e22-phi4-stack-d is seed 43, the stack_d seed named by the E22-D gate file `gate-E22-D-phi4.json` (s43 and s44 tie on
    every per-doc count; the frozen rule takes s43; [r16]).

## 5. Serve (GPU)
All three adapters use the same settings:
- vLLM 0.34.0 offline batch, greedy (temperature 0);
- max_model_len 4,096, max_new_tokens 1,024;
- bf16, gpu_memory_utilization 0.90, CUDA graphs on;
- prompt `fatura_prompt_v1` (`oi/train/prompt_fatura.py`), wrapped in the base model's chat template.

Get an adapter with `uv run hf download littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0 --exclude "merged/*" --local-dir <adapter_dir>` (granite-stack-d:
`…-8B-v1.0`, e22-phi4-stack-d: `…-14B-v1.0`). `hf` is the Hugging Face command-line tool; it comes with the
`huggingface_hub` package, which `uv sync` installs.

| adapter | runner | source |
|---|---|---|
| A-v1-f | `uv run python -m oi.train.infer_fatura <run_tag> <adapter_dir> 1.861 --split dev --max-lora-rank 32` | [r4] |
| granite-stack-d | `uv run python -m oi.e21.infer_x <run_tag> <adapter_dir> granite 1.861 --split dev` | [r5] |
| e22-phi4-stack-d | `uv run python -m oi.e22.infer <run_tag> <adapter_dir> phi4 fatura 1.861 --set dev` | [r6] |

`1.861` is the host's price in USD per hour. On AWS, `oi.e21.score` (section 7) and `oi.e44.score` (section 9)
accept only `1.861` on a g6e.xlarge and `2.242` on a g6e.2xlarge, and stop on any other price or AWS type.
In those cases, score with the third command of section 7, which doesn't check the price. Outside AWS any price
above 0 works.

- **On the GPU host.** `<adapter_dir>` is the `hf download` folder or a trained adapter at
  `$OI_CKPT_DIR/<run_tag>/adapter` (default `~/oi/ckpt/<run_tag>/adapter`). The runners read dev from
  `$OI_DATA_DIR/train-e19` on the host, so the step-4 export must be there, and they write `runs/outputs/<run_tag>/` in
  the clone on the host. Copy that folder back into `runs/outputs/<run_tag>` on the laptop before step 7. A run tag
  can be used once; the runners never overwrite an earlier output.

- **`--max-lora-rank` 32 for all three.**
  - A-v1-f: the E19 queue passes `--max-lora-rank` = max(rank, 16) = 32 (`scripts/e19_queue.sh`). infer.json does not
    yet record it.
  - granite-stack-d: `--max-lora-rank 32` on the command line, as run. Thinking is off:
    `enable_thinking=False` in `oi/e21/prompts.py`, because granite's chat template defaults to on.
  - e22-phi4-stack-d: `--max-lora-rank` defaults to 32 in `oi/e22/infer.py`. phi-4 has no thinking mode; generation ends
    at its eos `<|im_end|>`.
- **Dev check, no test needed.** Our dev passes scored A-v1-f (s44) 0.9854 [r4] and granite s44 0.9999
  [r5]. Greedy decoding is close to, but not exactly, bit-stable across hosts:
  - A-v1-f's dev rerun on the test host matched 1,397 of 1,400 raw outputs byte for byte, F1 0.985316 [r28].
  - granite s44's matched 1,400 of 1,400, F1 0.999921 [r29].
  - phi-4 s43's matched 1,393 of 1,400, F1 0.984046 = the s43 dev manifest [r30].

## 6. The one test pass (GPU, under 2 min each) — guarded
Our test split is touched **once per final model** (our rule). Every step that exports, runs on or scores test docs
needs a receipt from `ops/test_guard.py --task fatura`. The receipt is written only when all of these hold:
- a gate verdict says pass;
- a second agent's recheck line exists;
- the `test-fatura` lock is held;
- the prereg is committed and unmodified;
- no earlier test row exists;
- no earlier receipt exists for this task and model.

In order:
1. Abridged: `ops/test_guard.py --task fatura` writes `runs/test_guard/<tag>.json`.
2. `python -m oi.train.fatura_io export-test <tag>` writes a separate test folder, `$OI_DATA_DIR/train-e19-test/`. For
   granite's and phi-4's passes we pointed `OI_DATA_DIR` at a separate folder (`e21t-granite/`, `e22t-phi4/`), each with
   its own `train-e19-test/`, because export-test never overwrites an earlier test export; the code and the test file
   are the same (sha256 `c3ad4f89aa25a6224b32107b1b1a6c405d0d40375a47561e13d4dc96c80b1bfe`, all three test manifests)
   [r2, r3].
3. Abridged: `oi-aws.sh run --test <tag> ...` runs it once: one attempt, no retry (`ops/run_once.sh`).
4. On the host, the runner from step 5 with `--split test --test-guard-tag <tag>` (phi-4: `--set test`). granite also
   needs `--stack-d-seed 44`, phi-4 `--stack-d-seed 43`.

| adapter | docs/s | wall | USD per 1k docs | source |
|---|---|---|---|---|
| A-v1-f | 14.8 | 95 s | 0.035 | [r1] |
| granite-stack-d | 19.6 | 71 s | 0.0264 | [r2] |
| e22-phi4-stack-d | 12.2 | 115 s | 0.0424 | [r3] |

**What a stranger can and cannot run.** The test path is gated in code, not only by our process:
- the test export, test inference and test scoring all refuse to run without a receipt;
- `ops/test_guard.py` checks records that are kept in our private project folder, which is not part of this repository.

So **as shipped, the steps on this page do not let you run or score a test pass**: they need a receipt from our private
project. The check guards our own process; it is not a lock against others. Dev runs work as written; dev scoring
works with the commands in section 7.

## 7. Score (CPU, seconds)
Each command reads one model's output folder and the step-4 export, which must also be in `$OI_DATA_DIR/train-e19` on
the laptop. Before each one, set `OUT` to that model's `runs/outputs/<run_tag>` (for
example `export OUT=runs/outputs/my-a-v1f-dev`). The three commands score A-v1-f, granite-stack-d and e22-phi4-stack-d,
in that order, with the same scoring code (`score_fatura.score_dir`). The first two each write `$OUT/scores.json` and
no manifest; the third prints the F1 block.
```bash
uv run python -m oi.train.score_fatura "$OUT"
uv run python -m oi.e21.score "$OUT"
uv run python -c "from pathlib import Path; import json; from oi.train.fatura_io import export_dir, read_export; from oi.train.score_fatura import score_dir; g, _ = read_export(export_dir(), 'dev'); print(json.dumps(score_dir(Path('$OUT'), g)['official']['f1'], indent=1))"
```
`oi.e22.score` also checks our private training record, so it does not run outside our project. On our saved phi-4 s43
dev outputs the command above prints an F1 block whose `value` is 0.984046, the value section 5 cites.
- **Metric f1_fatura_v1** (`oi/eval/fatura_metrics.py`):
  - unit = a (field, normalised value) pair; per document, the set of pairs in prediction and in gold;
  - pooled micro F1 over documents;
  - any predicted field name that is not in the gold counts as a false positive;
  - unparseable output counts as an empty prediction;
  - parser `parse_e11_v1`: strip one leading think block, take a JSON fence if there is one, else the text from the
    first `{` to the last `}`.
- **Uncertainty.** Documents in one template share layout, seller and labels, so **the template is the
  unit**. With 7 test templates, the intervals are wide.
  - The **template t-interval** (`oi/eval/fatura_stats.py`: mean of 7 per-template F1s, df 6, t = 2.447) decides
    wherever a rule needs an interval.
  - The **template bootstrap** and the **document bootstrap** (10,000 resamples, seeded) are reported beside it.
  - The document bootstrap ignores template correlation and never decides.
- **Re-scoring the saved test predictions.** Re-scoring needs the guarded test export (step 6), so it cannot be run
  from this repository as it stands.
  - Saved predictions, sha256:
    - A-v1-f: `772512d3ef99e2601c0ac354ab70018e1bc266c8bd0fa91e7430d847dd6f5713` (1,400 lines);
    - granite-stack-d: `ac73b327d142babe1a171ac35de86a9861f8d7237bf3e9c874dda3456b1fe413` (1,400 lines; [r17]);
    - e22-phi4-stack-d: `cccbd3d457ea548a739c70ec2c50214a02e047937f1accdf4ebe825966772d76` ([r18], gate file `e22t-phi4.json`).
  - **The re-score was checked once, inside E21.** The E21-T gate re-scored A-v1-f's saved predictions and refuses to
    run unless the F1 and every per-doc count equal A-v1-f's manifest. It gave 0.9811, A-v1-f's test result [r1] ([r17],
    `oi/e21/gate.py`).
  - No separate re-score was run for this package (it would be a new test read).

## 8. The frontier arms (cited, not copied)
Two prompted, not fine-tuned, 3-shot frontier arms were run on FATURA2's test split (section 9 adds our base model,
prompted the same way). Gemini 4 Hydrogen is the best arm and the E19-G1 reference
[r19]; Claude Sonnet 5.5 is a comparator [r20]. Google's Service Terms (General Service Terms §7,
benchmarking) ask that published results carry what is needed to replicate them; the Hydrogen row and the notes below
give it.

| arm | model ID / provider | sampling | test F1 | template t | USD per 1k docs | source / manifest |
|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 3-shot | `claude-sonnet-5-5`, Claude API, run 2026-12-11 | API default sampling; prompt `e19_frontier_prompt_v1`; shots `e19_shots_v1` (3 train docs: Template20_Instance179, Template15_Instance167, Template36_Instance119) | 0.961 | [0.915, 1.009] | 5.93 standard (2 / 10 USD per 1M in/out tokens, read 2026-12-11); 2.96 at batch prices | [r20] · `runs/manifests/E19-baselines-claudesonnet55-3shot-test-20261211-1412.json` |
| Gemini 4 Hydrogen 3-shot | `gemini-4-hydrogen`, Vertex AI, location global, run 2026-12-13 | temperature 0 sent (Google's model page, read 24 Dec 2026, says Gemini 4 Hydrogen ignores custom sampling values and uses a fixed temperature of 1.0, so a rerun may differ); default thinking; no JSON mode; max output 16,384 tokens; prompt `e19_frontier_prompt_v1` as the system instruction; shots `e19_shots_v1` (the same 3 train docs) as 3 user/model turn pairs; SDK google-genai 3.6.1 | 0.965 | [0.931, 1.005] | 12.89 standard (1.5 / 7.5 USD per 1M in/out tokens, thinking billed as output, read 2026-12-13 from cloud.google.com/vertex-ai/generative-ai/pricing); 6.45 at batch prices | [r19] · `runs/manifests/E19-baselines-gemini4hydrogen-3shot-test-20261213-1446.json` |

- Sonnet was selected on dev from 0-shot vs 3-shot (0.928 vs 0.943; [r21, r22]; a near-tie), then used once on
  test. Hydrogen was selected on dev over Gemini 4 Argon 3-shot (0.968 vs 0.956; [r23, r24]; a near-tie;
  `prereg/E19-frontier-gemini-test-selection.yaml`), then used once on test; Argon was not run on test.
- Both arms: input = the rendered rows text of each test document (`oi.data.fatura.render_text`); scored with
  f1_fatura_v1 after the `parse_e11_v1` rule. Hydrogen ran as one process with 6 parallel workers and no resume
  [r19].
- Code: `oi/e19/run_api.py`, `oi/prompts/e19_prompt.py`, `oi/e19/score.py`.
  `oi/e19/run_api.py` reads a YAML settings file, named in `oi/e19/common.py`, that is not included (our spend limits are
  not published). To run it, write that file with one entry per arm. The entry's top-level key is
  the name you pass as `--arm`; its keys are provider (`anthropic` or `vertex`), model_id, key, meter, label, location
  (Vertex only), temperature, input_per_m, output_per_m, batch_input_per_m, batch_output_per_m, price_url,
  price_retrieved, bucket and spend_cap_usd (a hard limit in USD). Set `OI_SPEND_DIR` to a folder of your own. The other
  values we used are in the table above. Sign-in: the Claude API reads `ANTHROPIC_API_KEY`; Vertex AI reads
  `GOOGLE_APPLICATION_CREDENTIALS` and `OI_VERTEX_PROJECT`. Then run one arm on dev:
  ```bash
  uv run --extra api python -m oi.e19.run_api --arm <arm> --shots 3 --split dev
  ```
- **Prompts.** The two sides got different prompts, as our preregistration set out: the frontier arms got
  e19_frontier_prompt_v1 (a field list with short definitions, the copy-as-printed rule, one invented example and 3
  labelled train invoices), while the fine-tuned models got fatura_prompt_v1, a one-line instruction with no field
  list and no examples. As preregistered, the arms that went to test were chosen on dev: Sonnet 3-shot over 0-shot,
  and Gemini 4 Hydrogen over Argon. Apart from these choices, no prompt or setting was tuned on dev for any frontier arm.
- **E19-G1** compares A-v1-f with the best arm (Hydrogen): PASS. The verdict record is `verdict-E19-G1.json` in this
  folder; RESULTS-FATURA2.md states it. Sonnet is a comparator only.
- API models can change behind a fixed model ID, so a later rerun may differ.

## 9. Untuned Qwen3.5-9B (added comparison)
The rule is `prereg/E44-fatura2-qwen9b-untuned.yaml`. It was written on 25 December 2026, after A-v1-f's test score was
known, and the file says so. The model is `Qwen/Qwen3.5-9B` at the revision in the table at the top (A-v1-f's base),
with no adapter, prompted like the frontier arms: `e19_frontier_prompt_v1`, with 0 or 3 pinned train examples. Our launch
scripts for this run are not in this repository. Any GPU host set up as in section 1 runs it; we used one g6e.xlarge
(one L40S). Both hosts loaded FATURA2.zip from our own copy of the Zenodo file (same size and sha256 as section 2 gives),
because the Zenodo download failed on the dev host; the rule file's dated addition says so.
1. Dev, on the GPU host, with the step-4 export in `$OI_DATA_DIR/train-e19`:
   ```bash
   uv run python -m oi.e44.raw e44-qwen9b-raw-0shot-dev 0 1.861
   uv run python -m oi.e44.raw e44-qwen9b-raw-3shot-dev 3 1.861
   ```
   The program accepts only these two tags for dev, the ones the rule file sets, and stops on any other. The last
   argument is the host's price per hour. It sets the cost column, and on AWS it must fit the machine type
   (section 5). Copy both folders,
   `runs/outputs/e44-qwen9b-raw-0shot-dev` and `runs/outputs/e44-qwen9b-raw-3shot-dev`, back to the laptop [r32, r33].
2. Score each dev arm on the laptop, with the step-4 export in `$OI_DATA_DIR/train-e19` there too. It writes
   `$OUT/scores.json` and no manifest; `--ledger` is for our own records. Set `OUT` to one arm's folder first, for
   example `export OUT=runs/outputs/e44-qwen9b-raw-3shot-dev`, then repeat for the other.
   ```bash
   uv run python -m oi.e44.score score "$OUT"
   ```
3. The choice between the two arms, from our released dev manifests. The higher dev F1 goes to test, and a tie goes to
   3-shot [r34].
   ```bash
   uv run python -m oi.e44.score select <0-shot dev manifest> <3-shot dev manifest> --out <file>
   ```
4. The comparison with A-v1-f, from the saved per-template counts in two released manifests (no document is read):
   ```bash
   uv run python -m oi.e44.score paired runs/manifests/E19-train-e19-a-g1-s44-dev-20261211-1801.json <3-shot dev manifest> --split dev
   ```
   The test pass's manifest ships (`runs/manifests/E44-baselines-e44-qwen9b-raw-3shot-test-20261225-1727.json`) [r31].
   Step 4 with the two test manifests, A-v1-f's [r1] and this one, in place of the dev manifests and without
   `--split dev`, gives the test comparison. We ran this command in both forms: the dev form from a trial export, and
   the test form on the shipped test manifest, which gave the same result as our own record of the comparison.

The test pass is guarded like the others (section 6). It ran under a later version of `ops/test_guard.py` than the one
shipped here. The later version adds a seventh condition: `--task` and the pre-registration must name the same known
test set (`fatura` stands for FATURA2). It also knows one more test set (200 receipts held out of CORD's training split).
And it counts results-ledger rows of three early experiments that have no rule file (E01, E03, E05) as CORD rows, where
the shipped version counts them as unknown. For a FATURA2 pass of a model with no earlier test row, both versions check
the same six conditions, and the seventh passes.

## Sources
Records cited as [rN] in this file. Paths are in the Littlo FATURA2 code repository
(https://github.com/littleatomlabs/littlo): run manifests in
`runs/manifests/`, gate files in `release/fatura2/gates/` (see its README for how they were made public).

- [r1] A-v1-f, test pass: `runs/manifests/E19-train-e19-a-v1-f-test-20261211-1854.json`
- [r2] granite-stack-d, test pass: `runs/manifests/E21-loop-e21-granite-stack-d-test-20261213-0308.json`
- [r3] e22-phi4-stack-d, test pass: `runs/manifests/E22-loop-e22-phi4-stack-d-test-20261213-1657.json`
- [r4] A-v1-f (Qwen3.5-9B recipe, seed 44), dev: `runs/manifests/E19-train-e19-a-g1-s44-dev-20261211-1801.json`
- [r5] granite-stack-d (granite recipe, seed 44), dev: `runs/manifests/E21-loop-e21-granite-stack-s44-dev-20261212-1528.json`
- [r6] e22-phi4-stack-d (phi-4 recipe, seed 43), dev: `runs/manifests/E22-loop-e22-phi4-stack-s43-dev-20261213-1209.json`
- [r7] Qwen3.5-9B recipe, seed 42, dev: `runs/manifests/E19-train-e19-a-g1-s42-ep3-dev-20261211-1148.json`
- [r8] Qwen3.5-9B recipe, seed 43, dev: `runs/manifests/E19-train-e19-a-g1-s43-dev-20261211-1457.json`
- [r9] Qwen3.5-9B recipe, seed 46, dev: `runs/manifests/E19-train-e19-a-g1-s46-dev-20261211-1516.json`
- [r10] Qwen3.5-9B recipe, seed 45, dev: `runs/manifests/E19-train-e19-a-g1-s45-dev-20261211-1520.json`
- [r11] granite recipe, seed 42, dev: `runs/manifests/E21-loop-e21-granite-stack-s42-dev-20261212-1130.json`
- [r12] granite recipe, seed 43, dev: `runs/manifests/E21-loop-e21-granite-stack-s43-dev-20261212-1159.json`
- [r13] E21-D gate, granite (verdict; computation): `release/fatura2/gates/gate-e21d-granite.json`, `release/fatura2/gates/e21d-granite.json`
- [r14] phi-4 recipe, seed 42, dev: `runs/manifests/E22-loop-e22-phi4-stack-s42-dev-20261213-1207.json`
- [r15] phi-4 recipe, seed 44, dev: `runs/manifests/E22-loop-e22-phi4-stack-s44-dev-20261213-1210.json`
- [r16] E22-D gate, phi-4 (verdict; computation): `release/fatura2/gates/gate-E22-D-phi4.json`, `release/fatura2/gates/E22-D-phi4.json`
- [r17] E21-T gate, granite: `release/fatura2/gates/e21t-granite.json`
- [r18] E22-T gate, phi-4: `release/fatura2/gates/e22t-phi4.json`
- [r19] Gemini 4 Hydrogen, 3-shot, test pass: `runs/manifests/E19-baselines-gemini4hydrogen-3shot-test-20261213-1446.json`
- [r20] Claude Sonnet 5.5, 3-shot, test pass: `runs/manifests/E19-baselines-claudesonnet55-3shot-test-20261211-1412.json`
- [r21] Claude Sonnet 5.5, 0-shot, dev: `runs/manifests/E19-baselines-claudesonnet55-0shot-dev-20261211-1333.json`
- [r22] Claude Sonnet 5.5, 3-shot, dev: `runs/manifests/E19-baselines-claudesonnet55-3shot-dev-20261211-1333.json`
- [r23] Gemini 4 Hydrogen, 3-shot, dev: `runs/manifests/E19-baselines-gemini4hydrogen-3shot-dev-20261213-1323.json`
- [r24] Gemini 4 Argon, 3-shot, dev: `runs/manifests/E19-baselines-gemini4argon-3shot-dev-20261213-1421.json`
- [r25] A-v1-f training record: `release/fatura2/gates/a-v1-f-train_summary.json`
- [r26] granite-stack-d training record: `release/fatura2/gates/granite-stack-d-train_summary.json`
- [r27] e22-phi4-stack-d training record: `release/fatura2/gates/phi4-stack-d-train_summary.json`
- [r28] A-v1-f dev identity check on the test host: `release/fatura2/gates/a-v1-f-devcheck.json`
- [r29] granite-stack-d dev identity check on the test host: `release/fatura2/gates/e21t-granite-devcheck.json`
- [r30] e22-phi4-stack-d dev identity check on the test host: `release/fatura2/gates/e22t-phi4-devcheck.json`
- [r31] Qwen3.5-9B, not fine-tuned, 3-shot, test pass (E44): `runs/manifests/E44-baselines-e44-qwen9b-raw-3shot-test-20261225-1727.json`
- [r32] Qwen3.5-9B, not fine-tuned, 0-shot, dev (E44): `runs/manifests/E44-baselines-e44-qwen9b-raw-0shot-dev-20261225-1455.json`
- [r33] Qwen3.5-9B, not fine-tuned, 3-shot, dev (E44): `runs/manifests/E44-baselines-e44-qwen9b-raw-3shot-dev-20261225-1504.json`
- [r34] E44 selection on dev (3-shot): `release/fatura2/gates/gate-e44-select.json`
