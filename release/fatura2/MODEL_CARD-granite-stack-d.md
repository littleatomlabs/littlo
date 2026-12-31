---
# Model card for littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0, a LoRA adapter for ibm-granite/granite-4.2-8b trained on FATURA2 invoices.
# Published by Little Atom Labs. Licence: Apache-2.0 (LICENSE); third-party notices: NOTICE. The run manifests behind
# every number are in the code repository (runs/manifests/); REPRODUCE-FATURA2.md there gives the steps.
license: apache-2.0
base_model: ibm-granite/granite-4.2-8b
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
tags:
  - lora
  - qlora
  - document-understanding
  - information-extraction
  - invoices
  - fatura2
metrics:
  - f1_fatura_v1
---

# Littlo-Invoice-FATURA2-8B-v1.0

LoRA adapter for `ibm-granite/granite-4.2-8b` @`a7042144125ce5ae64f89610e8289647fc000b9a`.

> Repo `littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0`, published by Little Atom Labs as part of the Littlo
> family (display name "Littlo Invoice v1 (8B)"). Internal name: **granite-stack-d**, the name used in the results
> manifests and the rest of this card. Licence: Apache-2.0, for the weights and the code.
> Third-party notices: `NOTICE` (in the code repository: `release/fatura2/NOTICE.md`). The base's Apache-2.0 text ships as
> `LICENSE-base-granite-4.2-8b.txt`.
> Paths such as `runs/manifests/…` are files in the code repository, https://github.com/littleatomlabs/littlo.

It was trained
on the same data with the recipe used for A-v1-f (Qwen3.5-9B); the base and its LoRA target-module names are the
only changes (see the tuned-on-A disclosure below). It turns the text of an invoice into
JSON with up to 20 header fields. It extracts no line items.

**Why it exists.** It tests whether the recipe survives a change of base model (experiment E21). On FATURA2
it did for granite:
> [granite]-stack-d is within 3 points of A-v1-f on test, beats raw [granite] on dev, drops no S4 slice, at ≤ 1/10 of
> the frontier's [Sonnet 5.5's] cost.

This is the pre-registered claim (`prereg/E21-fatura2-base-swap.yaml`; [r1, r2]). S4 is the
pre-registered 15-slice guard against A.

**Tuned-on-A disclosure.** The training settings (learning rate 1e-4, LoRA rank 32 with α 64, 3 epochs) were chosen on
the base model Qwen3.5-9B (base A), in earlier experiments on CORD and on DocILE, a research-use-only invoice dataset,
and were not re-tuned for granite. No DocILE document, label or score is in this release, and none was used to train
these weights. Only the base and its LoRA target-module names changed, so the comparison with A may favour A.

**Adapter size.** The same recipe gives different adapter sizes on the two bases: granite-stack-d has
**98,959,360** trainable LoRA parameters (all seven projection kinds in all 40 layers), A-v1-f has **58,195,968** (the
MLP in all 32 layers, attention only in Qwen3.5-9B's 8 full-attention layers) (CPU meta-device count; `release/fatura2/meta-peft-report.json`, sha256
`bdee70c169afbc4716929590d36cb8e5e769ccd362a6793937112c9ebae17485`).

On FATURA2, two other bases trained with the same recipe did not pass (see `release/fatura2/RESULTS-FATURA2.md`).

## Result (one test pass)
On the 1,400 FATURA2 test documents from **7 templates not seen in training**:

| system | test f1_fatura_v1 | template t-interval (95%, df 6) | USD per 1k docs | source |
|---|---|---|---|---|
| **granite-stack-d** (this adapter) | **0.9739** | [0.8861, 1.0408] | **0.0264** | [r3] |
| A-v1-f (Qwen3.5-9B, same recipe) | 0.981 | [0.944, 1.023] | 0.035 | [r4] |
| Claude Sonnet 5.5, 3-shot prompt (comparator) | 0.961 | [0.915, 1.009] | 5.93 | [r5] |

Claude Sonnet 5.5 (3-shot) scored 0.961 with our frontier prompt and 3 labelled examples (this adapter got a one-line
instruction); its errors include 219 buyer values missed and 217 extra bill_to values, consistent with values filed
under the other of the two keys; the prompt did not state the rule that separates them. Claude Sonnet 5.5 is a
comparator only: we make no claim that this adapter beats it.

Per test template: **Template30 0.776**, Template49 0.969, and the other five ≥ 0.999 [r3].

- **E21-T gate (pre-registered, test): PASS** [r2].
  - S2-test: 0.9739 ≥ 0.951, the line set at A-v1-f's 0.981 − 0.03.
  - S3: 0.0264 USD per 1k docs ≤ 0.593, one tenth of Sonnet's 5.93, on serving_ref_v1.
- **Against A-v1-f directly** (paired template t, reported beside the gate): −0.0203, CI [−0.1082, +0.0676]. That is
  2 wins, 3 ties and 2 losses across the 7 templates, so no difference is shown either way.
  - Printed F1 is pooled over documents; intervals and paired differences use the mean of the per-template scores, so
    they need not equal the difference of two printed scores.
  - The largest gaps are Template30 −0.224 and Template49 +0.082.
  - Host types for this comparison: both test passes on g6e.xlarge; A's dev passes for seeds 42–44 on g6e.2xlarge
    and for seeds 45–46 on g6e.xlarge; this base's dev passes on g6e.2xlarge.
- **E19-G1 is about A-v1-f, not this adapter.** It passed against the best frontier arm, Gemini 4 Hydrogen 3-shot
  (`release/fatura2/RESULTS-FATURA2.md`). No gate compares granite-stack-d with Hydrogen, so no such comparison is claimed here.
- **Intervals.** Documents in one template share layout and labels, so the template is the unit. With 7 templates the
  interval is wide. It runs past 1.0 because it is symmetric and not clipped (prereg rule). The document bootstrap
  [0.9707, 0.9770] ignores template correlation and is not used for claims.

## Dev (E21-D gate: PASS, [r1])
| arm | dev f1_fatura_v1 | source |
|---|---|---|
| raw granite-4.2-8b, 3-shot prompt (no adapter) | 0.8738, template t [0.8235, 0.9353] | [r6] |
| granite + this recipe, seed 42 | 0.9880 | [r7] |
| granite + this recipe, seed 43 | 0.9998 | [r8] |
| granite + this recipe, **seed 44 = this adapter** | 0.9999 | [r9] |
| 3-seed mean (SD) | 0.9959 (0.0068) | [r1] |

- **S1, stack vs raw:** +0.1165, CI [+0.0644, +0.1686], 7 of 7 templates won.
- **S2, the mean is within 3 points of A's 5-seed mean** (0.9677): pass. Reported beside it: granite − A, +0.0271,
  CI [+0.0012, +0.0530].
- **S4, the pre-registered 15-slice guard against A:** none of the 15 slices blocked.
- **Two more seeds (E22-A1, dev only).** Two more seeds gave a five-seed mean dev F1 of 0.9874 (the gate's rule was committed
  after seeds 42 to 44 had been scored on dev and after granite's test pass); one of the five, s46,
  gave unparsable output on 97 of 200 Template39 documents. See `RESULTS-FATURA2.md`.
- **The pick.** This adapter is the stack_d seed named by the frozen rule in `gate-e21d-granite.json`. Seed 44's dev
  0.9999 is near the ceiling, and the pick's dev score is optimistic; the 3-seed mean is the fair dev estimate.
- **Seed check** [r8]. s43's near-perfect dev score was checked as a possible anomaly against s42: same export,
  same config except the seed. s44's predictions differ from s43's [r9].

## Metric
f1_fatura_v1, the same as for A-v1-f (`oi/eval/fatura_metrics.py`):
- the unit is a (field, normalised value) pair;
- scores are pooled micro F1 over documents;
- unknown field names count as false positives;
- unparseable output counts as empty.

Scored with the same code as A-v1-f (`oi.e21.score` calls `oi.train.score_fatura.score_dir`).

## Training
- **Data:** the same as A-v1-f. FATURA2 (CC BY 4.0), all 7,200 train docs from 36 templates; the split by layout encoded in the annotation file names. Text
  input; no frontier-model outputs used.
- **Recipe:** A-v1-f's recipe with the base model and the LoRA target-module names changed, and nothing re-tuned
  (`configs/e21_granite_stack_s44.yaml`; prereg `prereg/E21-fatura2-base-swap.yaml`; tuned-on-A disclosure above). That is:
  - QLoRA 4-bit nf4, bf16 compute;
  - LoRA r 32, α 64, dropout 0.05 on the q/k/v/o/gate/up/down projections in all 40 layers;
  - lr 1e-4 cosine, effective batch 16, 3 epochs (1,350 steps = 7,200 docs × 3 ÷ 16), max length 2,048, seed 44.
- **Adapter size:** A-v1-f's LoRA has **58,195,968** trainable parameters: the MLP (gate/up/down) in all 32 layers, but attention
  (q/k/v/o) only in the 8 full-attention layers. The 24 linear-attention layers name their projections differently,
  so the target regex does not reach them. granite-stack-d's LoRA has **98,959,360**: all seven projection kinds in all 40 layers. The same r32 recipe and target regex give different
  adapter sizes on different bases (CPU meta-device count; `release/fatura2/meta-peft-report.json`, sha256
  `bdee70c169afbc4716929590d36cb8e5e769ccd362a6793937112c9ebae17485`).
- **Compute:** 12,256 s (≈ 3.4 h) of training (`train_wall_s` [r12]) on one NVIDIA L40S (AWS g6e.2xlarge, the host type in [r9]).
  That is about 7.6 USD at the 2.242 USD/h list price, an estimate, not a bill.

## How to use
### Ollama (merged GGUF)
You need Ollama, `jq` for the API call, and the Hugging Face command-line tool `hf` (from the `huggingface_hub` Python package) to download files.

Always run with thinking off: `--think=false` on the command line, `"think": false` in the API. Without it, Ollama
opens a "thinking" block that this model was not trained for, and the output is not what the results above measured.
Put the page text in `invoice.txt`. The prompt is built from the file, so the shell never interprets the invoice text:
amounts such as `$45.10` stay as they are, and nothing in the text can run as a command.
```bash
printf '%s\n\n%s' 'Extract the header fields of this invoice (text of the page). Output only JSON: {"fields": {field: [values]}}.' "$(cat invoice.txt)" > prompt.txt
ollama run littleatomlabs/littlo-invoice-fatura2-8b --think=false < prompt.txt
```
API (`jq` escapes the text for JSON):
```bash
jq -Rs '{model: "littleatomlabs/littlo-invoice-fatura2-8b", prompt: ., think: false, stream: false}' prompt.txt | curl -s http://localhost:11434/api/generate -d @-
```
Tested with Ollama 0.40.24.
The reply is Ollama's whole JSON object; the model's answer is its `response` field. To print only the answer, add `| jq -r .response` at the end of the API line (our command check ran the line as shown, without it).

Keep each invoice short: the instruction, the text and the answer must fit in 4,096 tokens together. Ollama may cut
longer text without showing an error, and the answer can then look complete when it isn't. The results we report for this
model do not cover longer invoices.

If `ollama run` can't find the model, build it on your machine from the GGUF repo (same files, same Modelfile):
```bash
hf download littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0-GGUF Littlo-Invoice-FATURA2-8B-v1.0-Q4_K_M.gguf Modelfile-8B-Q4_K_M --local-dir littlo-8b
(cd littlo-8b && ollama create littleatomlabs/littlo-invoice-fatura2-8b -f Modelfile-8B-Q4_K_M)
```
The commands above then work unchanged.
The prompt is the instruction above, a blank line, then the page text, as one user message. Tags: `latest` (=
`q4_k_m`) and `q8_0`. The Ollama check ran on versions 0.40.22 and 0.40.24, with the same results on both. Other versions are untested: Ollama chooses the chat template itself, and another version
may choose differently. The Modelfile sets greedy decoding (temperature 0), a 4,096-token context and at most 1,024 new
tokens. If the model isn't on Ollama yet, build it from the GGUF repo as shown above.

### vLLM (LoRA adapter)
```python
# Illustrative; release/fatura2/REPRODUCE-FATURA2.md gives the serving setup behind the numbers above.
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

llm = LLM(
    "ibm-granite/granite-4.2-8b",
    revision="a7042144125ce5ae64f89610e8289647fc000b9a",
    enable_lora=True,
    max_lora_rank=32,
    max_model_len=4096,
)  # as served: --max-lora-rank 32
params = SamplingParams(temperature=0.0, max_tokens=1024)
tok = llm.get_tokenizer()
msgs = [
    {"role": "user", "content": INSTRUCTION + "\n\n" + page_text}
]  # INSTRUCTION = the instruction line above (fatura_prompt_v1)
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
out = llm.generate([prompt], params, lora_request=LoRARequest("granite-stack-d", 1, "<adapter_dir>"))
```
The numbers above come from vLLM 0.34.0 with greedy decoding (`oi/e21/infer_x.py`). They cover only this prompt and this rendering of FATURA2's text.

<!-- e25:begin (generated by oi/e25/hfcards.py; edit the generator, not this text) -->
## Merged and quantised versions
These are the base weights of `ibm-granite/granite-4.2-8b` @`a7042144125ce5ae64f89610e8289647fc000b9a` with the Littlo LoRA adapter `littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0` merged in. The `-GGUF` repo holds the same weights quantised with llama.cpp. Both are modified copies of the base weights; see `NOTICE`.

| version | where | dev f1_fatura_v1 | ΔF1 vs the adapter (dev) | gate (pre-registered) | source |
|---|---|---|---|---|---|
| merged bf16 | `merged/` in this repo | 0.9998 | -0.0002 | E25-M: \|ΔF1\| ≤ 0.005, PASS | `runs/manifests/E25-train-granite-stack-d-merged-bf16-dev-20261216-1629.json` |
| GGUF Q8_0 | `littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0-GGUF` | 0.9998 | -0.0001 | E25-Q8: \|ΔF1\| ≤ 0.01, PASS | `runs/manifests/E25-train-granite-stack-d-gguf-q8_0-dev-20261216-1638.json` |
| GGUF Q4_K_M | `littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0-GGUF` | 0.9999 | +0.0000 | E25-Q4: \|ΔF1\| ≤ 0.03, PASS | `runs/manifests/E25-train-granite-stack-d-gguf-q4_k_m-dev-20261216-1654.json` |

Dev split only (1,400 documents, 7 templates): the adapter's own dev F1 is 0.9999, and each version was scored once on dev against it with a pre-registered tolerance. The test split was not run on these versions; the test result in this card is the adapter's.

Ollama check (Ollama 0.40.22, thinking off, the 21 dev pages of the llama.cpp pre-check, both quantisations `q4_k_m` and `q8_0`): on every page the prompt Ollama built with the chat template built into the GGUF had the token IDs llama.cpp used, and the output equalled the output for our exact prompt sent raw, through both `/api/generate` and `/api/chat`. The outputs also equalled the llama.cpp run's on every page (recorded, not required). Manifests: `runs/manifests/E25-train-s7-ollama-granite-stack-d-q4_k_m-20261217-1333.json` (Q4_K_M), `runs/manifests/E25-train-s7-ollama-granite-stack-d-q8_0-20261217-1338.json` (Q8_0). The same check on Ollama 0.40.24 gave the same template and the same output on every page, for both quantisations and both endpoints: `release/fatura2/OLLAMA-S7-RERUN-0.40.24.json`.
<!-- e25:end -->

## Intended use
The same as A-v1-f:
- research on owned, specialised models built on open-weight bases, and on swapping that base;
- a starting point for FATURA2-style header-field extraction from invoice **text**, to be re-evaluated on your own
  documents.

## Limits (read before use)
The results we report for this model cover only clean text from computer-generated invoices, not scans, OCR output or text taken from PDFs.

- **What the input looked like.** Training and test input was FATURA2's annotation text in visual rows, with the
  blocks in a row separated by a tab and grouped as the annotation groups them. It held no line-item table text (the
  item table is not in the source text) and no colons (the source words carry none). Text from a PDF or an OCR engine
  looks different and is not covered by the results we report for this model. The model answers `{"fields": {name: [values]}}` with up to 20 names (on the test it also gave `seller_terms` 150 times and `seller_date` once, so allow for other names):
  document_id, date_issue, date_due, po_number, amount_subtotal, amount_discount, amount_tax, gst, amount_total,
  amount_due, buyer, bill_to, ship_to, seller_name, seller_address, seller_email, seller_site, gstin, gstin_seller,
  gstin_buyer.
- **Possible exposure in pretraining.** FATURA2 is public, so the base and frontier models may have seen it in pretraining; we did not test for this.
- **Template30 0.776 on test.** One whole held-out template is much worse than the rest; our 9B model (A-v1-f) scored 1.000 on it.
  - It is a **precision loss on every document of that template, not a missed template**: tp 800, fp 463, fn 0 over
    its 200 docs. Every gold field is found, but each doc gets 1–5 extra fields, mostly amount_total, seller_terms
    (not a gold field) and seller_name. Only 2 false positives on the whole test set fall outside Template30 (test
    manifest's per-template counts [r3]).
  - No per-field × template breakdown was made: it would re-read test gold (our rule: the test split is read once per model).
  - Test field counts over all templates (tp/fp/fn = right/extra/missed; [r3]):
    - bill_to 493/0/107;
    - amount_total 1,200/199/0;
    - seller_name 1,000/51/0;
    - seller_terms 0/150/0: this field is not in the gold and is emitted anyway.
- **Whole-template losses** are the recipe's typical failure on FATURA2 (see the A-v1-f card): seeds and bases differ
  in *which* held-out template they lose.
- **GSTIN naming** (dev): on Template2, seed 42 emitted `gstin_seller` where the gold says `gstin` on 139 of 200 docs.
  Seeds 43 and 44 matched the gold name [r1].
- **One synthetic, clean dataset with 7 test templates.** The same caveats as A-v1-f apply: no OCR noise, wide
  intervals, and the results say nothing about real scanned invoices.
- **Base swap shown for one dataset and two bases.** On FATURA2 the same recipe passed for granite and, later, for phi-4
  (`release/fatura2/RESULTS-FATURA2.md`); Gemma-4-12B-it failed the dev gate and Olmo-3-7B-Instruct failed the test
  gate [r10, r11]. This does not show that the recipe survives every base.
- **Not for decisions without review.** Extracted values can be wrong; keep a validation step in financial workflows.

## Cost basis
- **0.0264 USD per 1k docs** = 1.861 USD/h (AWS g6e.xlarge on-demand list price) ÷ (19.6 docs/s × 3,600) × 1,000, where
  19.6 docs/s is the measured throughput on the 1,400 test docs. vLLM 0.34.0 offline batch on one L40S, CUDA graphs on (serving_ref_v1; [r3]).
- These are list prices, not bills. The training cost is not included.

## Licence and terms
- **Base model:** ibm-granite/granite-4.2-8b is Apache-2.0 (card metadata; re-checked 2026-12-12 at the pinned revision: not
  gated, no remote code, safetensors).
  - The base repository has no LICENSE or NOTICE file at the pinned revision; its card links to the Apache-2.0 text.
    That canonical text ships as `LICENSE-base-granite-4.2-8b.txt` (source URL, date and sha256 in `NOTICE`).
  - "Granite" is used only to name the base model.
- **Data:** FATURA2, CC BY 4.0, modified (`NOTICE`). No FATURA2 files or predictions are included.
- **Licence of this adapter: Apache License 2.0** (`LICENSE` in this repo; the same licence as the code). Copyright
  2026 Aravind S (Little Atom Labs). Keep `LICENSE`, `NOTICE` and the base licence copy when you redistribute it.

## Citation
If you use this adapter, cite the FATURA dataset (Limam, Dhiaf and Kessentini; Zenodo, doi:10.5281/zenodo.10371464,
CC BY 4.0) and its paper (arXiv:2311.11856). The BibTeX entries, with their source URLs and fetch hashes, are in
`NOTICE` under "Citation".

## Provenance
- Adapter files and per-file sha256: `release/fatura2/CHECKSUMS-granite-stack-s44.txt` (the six files of the stored adapter folder plus `train_summary.json`,
  hashed from that folder; this repo publishes two of them, `adapter_model.safetensors` and `adapter_config.json`). Any export or upload re-hashes those two against their lines.
- Test manifest: `runs/manifests/E21-loop-e21-granite-stack-d-test-20261213-0308.json` (code `fda5a68`). The test pass ran once, behind
  the test-once guard (`ops/test_guard.py`); its receipt stays with our private records.
- Before the test pass, a dev identity check on the test host showed the adapter there was s44's: 1,400 of 1,400 dev
  outputs were byte-identical, F1 0.999921 [r13].
- Gate files: `release/fatura2/gates/gate-e21d-granite.json` and `e21d-granite.json` (dev), `e21t-granite.json` (test).

## Sources
Records cited as [rN] in this file. Paths are in the Littlo FATURA2 code repository
(https://github.com/littleatomlabs/littlo): run manifests in
`runs/manifests/`, gate files in `release/fatura2/gates/` (see its README for how they were made public).

- [r1] E21-D gate, granite (verdict; computation): `release/fatura2/gates/gate-e21d-granite.json`, `release/fatura2/gates/e21d-granite.json`
- [r2] E21-T gate, granite: `release/fatura2/gates/e21t-granite.json`
- [r3] granite-stack-d, test pass: `runs/manifests/E21-loop-e21-granite-stack-d-test-20261213-0308.json`
- [r4] A-v1-f, test pass: `runs/manifests/E19-train-e19-a-v1-f-test-20261211-1854.json`
- [r5] Claude Sonnet 5.5, 3-shot, test pass: `runs/manifests/E19-baselines-claudesonnet55-3shot-test-20261211-1412.json`
- [r6] raw granite-4.2-8b, 3-shot, dev: `runs/manifests/E21-loop-e21-granite-raw-3shot-dev-20261212-0753.json`
- [r7] granite recipe, seed 42, dev: `runs/manifests/E21-loop-e21-granite-stack-s42-dev-20261212-1130.json`
- [r8] granite recipe, seed 43, dev: `runs/manifests/E21-loop-e21-granite-stack-s43-dev-20261212-1159.json`
- [r9] granite-stack-d (granite recipe, seed 44), dev: `runs/manifests/E21-loop-e21-granite-stack-s44-dev-20261212-1528.json`
- [r10] E21-D gate, Gemma-4-12B-it (verdict; computation): `release/fatura2/gates/gate-e21d-b.json`, `release/fatura2/gates/e21d-b.json`
- [r11] E21-T gate, Olmo: `release/fatura2/gates/e21t-olmo.json`
- [r12] granite-stack-d training record: `release/fatura2/gates/granite-stack-d-train_summary.json`
- [r13] granite-stack-d dev identity check on the test host: `release/fatura2/gates/e21t-granite-devcheck.json`

---
Using Littlo at work? Tell us: hello@littleatomlabs.com
