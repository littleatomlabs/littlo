---
# Model card for littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0, a LoRA adapter for Qwen/Qwen3.5-9B trained on FATURA2 invoices.
# Published by Little Atom Labs. Licence: Apache-2.0 (LICENSE); third-party notices: NOTICE. The run manifests behind
# every number are in the code repository (runs/manifests/); REPRODUCE-FATURA2.md there gives the steps.
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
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

# Littlo-Invoice-FATURA2-9B-v1.0

LoRA adapter for `Qwen/Qwen3.5-9B` @`c202236235762e1c871ad0ccb60c8ee5ba337b9a`.

> Repo `littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0`, published by Little Atom Labs as part of the Littlo
> family (display name "Littlo Invoice v1 (9B)"). Internal name: **A-v1-f**, the name used in the run
> manifests and the rest of this card. Licence: Apache-2.0, for the weights and the code.
> Third-party notices: `NOTICE` (in the code repository: `release/fatura2/NOTICE.md`). Paths such as `runs/manifests/…` are files in the code repository,
> https://github.com/littleatomlabs/littlo.

It turns the text of an
invoice into JSON with up to 20 header fields: document number, dates, amounts, tax, buyer, bill-to and ship-to blocks,
and seller name, address, e-mail, site and GSTIN. FATURA2 has no line-item labels, so the adapter extracts no line items.

## Result (one test pass)
On FATURA2's synthetic invoices from 7 templates it never trained on, our fine-tuned 9B model met the bar we
preregistered against the best frontier arm we tested (Gemini 4 Hydrogen, 3-shot): no more than 3 F1 points below it,
at no more than a tenth of its cost. The cost works out at about 1/368 of Hydrogen's at its standard list price (about 1/184 at its
batch price). Hydrogen ran at its default thinking setting, and we tried no other; the ratio of 1/368 holds for this setting only. Our cost assumes a GPU that is busy the whole time, working in batches. A GPU that waits between jobs costs more per invoice.

The pass doesn't depend on Hydrogen's score: the accuracy half of the bar would hold even against a perfect score. We
have not run Hydrogen with a prompt that states the buyer and bill_to labelling rule.

On the 1,400 FATURA2 test documents from **7 templates (layouts) not seen in training**:

| system | test f1_fatura_v1 | template t-interval (95%, df 6) | template bootstrap | USD per 1k docs | source |
|---|---|---|---|---|---|
| **A-v1-f** (this adapter) | **0.981** | [0.944, 1.023] | [0.945, 1.000] | **0.035** | [r1] |
| Gemini 4 Hydrogen, 3-shot prompt (best frontier arm) | 0.965 | [0.931, 1.005] | [0.932, 0.988] | 12.89 | [r2] |
| Claude Sonnet 5.5, 3-shot prompt (comparator) | 0.961 | [0.915, 1.009] | [0.922, 0.991] | 5.93 | [r3] |

Beyond 200 amount_total and 200 amount_due errors, the same counts as A-v1-f, Hydrogen's test errors are all in buyer
and bill_to, two fields whose labelling rule its prompt did not state; it saw 3 labelled examples, none showing
bill_to, while the fine-tuned model was trained on 7,200.

Per test template, A-v1-f scored Template3 1.000, Template10 0.999, Template11 1.000, Template23 1.000, Template30 1.000,
**Template49 0.887** and Template50 1.000 [r1].

On the test, the 9B model missed 200 of the 1,200 invoice totals. It also added 200 "amount due" values that the
labels don't have. Nearly all of these are on one layout (Template49); the cause was not analysed.
Check the total before you use it.

- **One test pass each.** Each system was fixed on dev first, and the test split was then used once.
- **E19-G1: PASS** (pre-registered; `release/fatura2/verdict-E19-G1.json`). The gate compares A-v1-f with the *best* prompted frontier
  arm on test, Gemini 4 Hydrogen 3-shot: 0.981 ≥ 0.935 (its 0.965 − 0.03) and 0.035 ≤ 1.289 USD per 1k docs (its
  12.89 ÷ 10), on point estimates.
  The pass doesn't depend on Hydrogen's score: 0.981 is within 3 points of any score up to a perfect 1.0 (the bar
  would then be 1.000 - 0.03 = 0.970). We have not run Hydrogen with a prompt that states the buyer and bill_to
  labelling rule.
  The preregistered paired template t-interval, reported beside the verdict and not deciding it, is +0.016 [+0.001,
  +0.030] (5 of 7 templates higher, 2 tied, 0 lower). Outside buyer and bill_to the two systems make the same number
  of errors, so the whole difference in their test error counts is in those two fields (see the paragraph that
  follows).
  Hydrogen misses 200 amount_total values and adds 200 amount_due values, the same counts as A-v1-f. Every other
  Hydrogen error on test is in two fields: 96 buyer values missed and 84 extra, and 84 bill_to values missed and 96
  extra (A-v1-f: 2 and 2, 3 and 2). These counts are consistent with values filed under the other of the two keys.
  FATURA2 labels a block printed "Bill to" as buyer and one printed "BILL_TO" as bill_to. Hydrogen's prompt did not
  state this rule. It described buyer as "buyer block (name, address, contact as printed)" and bill_to as "bill-to
  block"; read literally, these descriptions point a "Bill to" block to bill_to, not buyer. That reading can account
  for only one direction, 192 of Hydrogen's 360 errors in these two fields (96 buyer missed, 96 bill_to added); the other 168 go the
  opposite way (84 and 84). One of its three labelled
  train examples shows "Bill to" as buyer, and none shows bill_to. The fine-tuned model learned the labels from 7,200
  train invoices.
  The same pattern was in the dev results before each frontier model's test pass. On dev, Sonnet missed 518 buyer values and added 520
  bill_to values (11 December, started 13:33 IST; its test pass started at 14:12 the same day). Hydrogen missed 165 buyer
  values and added 165 bill_to values, with 32 each the other way round, and Argon missed 178 bill_to values and added
  178 buyer values (13 December, before Hydrogen's test pass, started at 14:46). Sonnet's test pass, two days before Hydrogen's, scored 0.78 on buyer and 0.85 on
  bill_to. Our notes at the time recorded these only as low-scoring fields: none said the values were filed under the
  other key, and no record shows that a change to the prompt was raised. We had fixed one prompt and allowed no tuning
  of it on dev. The preregistration did allow a changed prompt as a new arm with its own file; we did not run one. We first
  wrote down the reading that the values sit under the other key on 23 December, ten days after Hydrogen's test pass
  [r11, r12, r13, r3].
  A-v1-f's own test score (12 December, 00:24 IST) and three others (Sonnet's, granite-stack-d's and olmo-stack-d's)
  already existed when the Gemini arm was chosen and tested on 13 December. The Gemini arms had been planned for January;
  that day we moved them to December so that the verdict would come about three weeks earlier. The prompt, examples,
  settings, bar and selection rule did not change, and Hydrogen was picked over Argon on dev scores only. With A-v1-f at 0.981, the accuracy half of the bar was already
  certain to hold, whatever Gemini scored. `RESULTS-FATURA2.md` gives the details [r1, r2, r3].
- **Sonnet 5.5 is a comparator only.** No preregistered paired comparison with Sonnet exists (a post-hoc one includes
  0), so we make no claim that A-v1-f beats Sonnet [r1, r3]. This is not a claim that
  A-v1-f beats frontier models: on FATURA2's test split, two prompted frontier arms, one frontier prompt, 7 test templates (`release/fatura2/RESULTS-FATURA2.md`).
  Claude Sonnet 5.5 (3-shot) scored 0.961 with the same prompt and examples as Hydrogen; its errors include 219 buyer values
  missed and 217 extra bill_to values, consistent with values filed under the other of the two keys; the prompt did
  not state the rule that separates them.
- **The same base, not fine-tuned.** Qwen3.5-9B without this adapter, given the frontier prompt (3-shot), scored 0.887
  [0.794, 1.010] overall on test; A-v1-f gets its one-line instruction. We planned this comparison on 25 December 2026,
  after every other FATURA2 test score in the report was known; its rule was fixed before the test run, and it is no
  part of the preregistered bar. A-v1-f minus its base, paired over the 7 templates, is +0.082 [+0.001, +0.163], above zero:
  on this test the fine-tuned model was more accurate than its own base, by about 8.2 points averaged over the
  templates. Part of that can come from the buyer and bill_to rule, which the frontier prompt did not state and the
  training labels show [r1, r14].
- **Prompts.** The two sides got different prompts, as our preregistration set out: the frontier arms got
  e19_frontier_prompt_v1 (a field list with short definitions, the copy-as-printed rule, one invented example and 3
  labelled train invoices), while the fine-tuned models got fatura_prompt_v1, a one-line instruction with no field
  list and no examples. As preregistered, the arms that went to test were chosen on dev: Sonnet 3-shot over 0-shot,
  and Gemini 4 Hydrogen over Argon. Apart from these choices, no prompt or setting was tuned on dev for any frontier arm.
- **Intervals.** Documents in one template share layout, seller and labels, so the template is the unit. With 7
  templates the intervals are wide. The t-interval runs past 1.0 because it is symmetric and not clipped (prereg rule).
  The template bootstrap is the bounded view. A document bootstrap ([0.979, 0.983]) ignores template correlation and
  is not used for claims.
- **Dev.** Seeds 42–46 of this recipe scored dev 0.9373–0.9854: mean 0.9677, SD 0.0200 [r4, r5, r6, r7, r8]. This adapter
  is the dev-best seed (s44, 0.9854), so its dev score is optimistic. The 5-seed mean is the fair dev estimate.

## Metric
f1_fatura_v1 (`oi/eval/fatura_metrics.py`):
- the unit is a (field, normalised value) pair, and each document has a set of these pairs;
- scores are pooled micro F1 over documents;
- a predicted field name that is not in the gold counts as a false positive;
- output that does not parse counts as an empty prediction.

It is an exact-match metric after light normalisation: a correct value under another field name counts as wrong (see
Limits). The split holds out whole layouts (templates) and is the one encoded in the file names of FATURA2's own annotation
files (`oi/data/splits/fatura_official_v1.json`); the dataset's description gives two other splits
(`REPRODUCE-FATURA2.md`, section 3).

## Training
- **Data:** FATURA2 (Zenodo 10371464, CC BY 4.0; arXiv:2311.11856).
  - All 7,200 train docs from 36 templates were used.
  - Dev: 1,400 docs from 7 templates; test: 1,400 docs from 7 other templates. No template is in two splits.
  - Input: the annotation word stream rendered as visual rows (text only; no images).
  - Targets: the dataset's own field annotations with printed labels stripped by fixed rules. No frontier-model outputs
    were used.
- **Recipe** (pre-registered before training; config `configs/e19_a_g1_s44.yaml`):
  - QLoRA: 4-bit nf4, double quantisation, bf16 compute;
  - LoRA r 32, α 64, dropout 0.05, targeting the q/k/v/o/gate/up/down projections (see Adapter size);
  - lr 1e-4, cosine schedule, 5% warmup;
  - 3 epochs, effective batch 16, max length 2,048 tokens, loss on target tokens only;
  - seed 44.
- **Where the settings come from:** The training settings (learning rate, LoRA rank, epochs) were chosen in earlier
  experiments on CORD and on DocILE, a research-use-only invoice dataset. No DocILE document, label or score is in
  this release, and none was used to train these weights, which were trained on FATURA2 only. The epoch count was
  checked again on FATURA2's dev set, and 3 was kept.
- **Adapter size:** A-v1-f's LoRA has **58,195,968** trainable parameters: the MLP (gate/up/down) in all 32 layers, but attention
  (q/k/v/o) only in the 8 full-attention layers. The 24 linear-attention layers name their projections differently,
  so the target regex does not reach them. granite-stack-d's LoRA has **98,959,360**: all seven projection kinds in all 40 layers. The same r32 recipe and target regex give different
  adapter sizes on different bases (CPU meta-device count; `release/fatura2/meta-peft-report.json`, sha256
  `bdee70c169afbc4716929590d36cb8e5e769ccd362a6793937112c9ebae17485`).
- **Compute:** 3.0 h of training (`train_wall_s` 10,815 s) [r9] on one NVIDIA L40S (AWS g6e.2xlarge, the host type in [r8]).
- **Selection:**
  - A grid over epochs 1–3 kept the pre-registered 3 epochs. No epoch had a paired template-t lower bound above 0 [r4].
    The grid ran on seed 42, one of the five seeds; it kept the pre-registered 3 epochs, so the bias is small.
  - This adapter is the dev-best of 5 seeds under a frozen rule (`prereg/E19-g1-test-selection.yaml`).

## How to use
### Ollama (merged GGUF)
You need Ollama, `jq` for the API call, and the Hugging Face command-line tool `hf` (from the `huggingface_hub` Python package) to download files.

Always run with thinking off: `--think=false` on the command line, `"think": false` in the API. Without it, Ollama
opens a "thinking" block that this model was not trained for, and the output is not what the results above measured.
Put the page text in `invoice.txt`. The prompt is built from the file, so the shell never interprets the invoice text:
amounts such as `$45.10` stay as they are, and nothing in the text can run as a command.
```bash
printf '%s\n\n%s' 'Extract the header fields of this invoice (text of the page). Output only JSON: {"fields": {field: [values]}}.' "$(cat invoice.txt)" > prompt.txt
ollama run littleatomlabs/littlo-invoice-fatura2-9b --think=false < prompt.txt
```
API (`jq` escapes the text for JSON):
```bash
jq -Rs '{model: "littleatomlabs/littlo-invoice-fatura2-9b", prompt: ., think: false, stream: false}' prompt.txt | curl -s http://localhost:11434/api/generate -d @-
```
Tested with Ollama 0.40.24.
The reply is Ollama's whole JSON object; the model's answer is its `response` field. To print only the answer, add `| jq -r .response` at the end of the API line (our command check ran the line as shown, without it).

Keep each invoice short: the instruction, the text and the answer must fit in 4,096 tokens together. Ollama may cut
longer text without showing an error, and the answer can then look complete when it isn't. The results we report for this
model do not cover longer invoices.

If `ollama run` can't find the model, build it on your machine from the GGUF repo (same files, same Modelfile):
```bash
hf download littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0-GGUF Littlo-Invoice-FATURA2-9B-v1.0-Q4_K_M.gguf Modelfile-9B-Q4_K_M --local-dir littlo-9b
(cd littlo-9b && ollama create littleatomlabs/littlo-invoice-fatura2-9b -f Modelfile-9B-Q4_K_M)
```
The commands above then work unchanged.
The prompt is the instruction above, a blank line, then the page text, as one user message. Tags: `latest` (=
`q4_k_m`) and `q8_0`. The Ollama check ran on versions 0.40.22 and 0.40.24, with the same results on both. Other versions are untested: Ollama chooses the chat template itself, and another version
may choose differently. The Modelfile sets greedy decoding (temperature 0), a 4,096-token context and at most 1,024 new
tokens. If the model isn't on Ollama yet, build it from the GGUF repo as shown above.

### vLLM (LoRA adapter)
```python
# Illustrative; release/fatura2/REPRODUCE-FATURA2.md gives the exact serving setup behind the numbers above.
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

llm = LLM(
    "Qwen/Qwen3.5-9B",
    revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    enable_lora=True,
    max_lora_rank=32,
    max_model_len=4096,
)
params = SamplingParams(temperature=0.0, max_tokens=1024)
tok = llm.get_tokenizer()
msgs = [
    {"role": "user", "content": INSTRUCTION + "\n\n" + page_text}
]  # INSTRUCTION = the instruction line above (fatura_prompt_v1)
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
out = llm.generate([prompt], params, lora_request=LoRARequest("a-v1-f", 1, "<adapter_dir>"))
```
The numbers above come from vLLM 0.34.0 with greedy decoding. They cover only this prompt and this rendering of FATURA2's text.

<!-- e25:begin (generated by oi/e25/hfcards.py; edit the generator, not this text) -->
## Merged and quantised versions
These are the base weights of `Qwen/Qwen3.5-9B` @`c202236235762e1c871ad0ccb60c8ee5ba337b9a` with the Littlo LoRA adapter `littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0` merged in. The `-GGUF` repo holds the same weights quantised with llama.cpp. Both are modified copies of the base weights; see `NOTICE`.

**Text only.** The base checkpoint also holds a vision tower and a multi-token-prediction (MTP) head. The merge loads the base as a causal language model, which has neither, so these files include neither: they read text and predict one token at a time. The GGUF metadata still declares one nextn (MTP) layer, with no tensors for it; llama.cpp loads and serves it.

| version | where | dev f1_fatura_v1 | ΔF1 vs the adapter (dev) | gate (pre-registered) | source |
|---|---|---|---|---|---|
| merged bf16 | `merged/` in this repo | 0.9854 | +0.0000 | E25-M: \|ΔF1\| ≤ 0.005, PASS | `runs/manifests/E25-train-a-v1-f-merged-bf16-dev-20261216-1537.json` |
| GGUF Q8_0 | `littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0-GGUF` | 0.9864 | +0.0010 | E25-Q8: \|ΔF1\| ≤ 0.01, PASS | `runs/manifests/E25-train-a-v1-f-gguf-q8_0-dev-20261216-1548.json` |
| GGUF Q4_K_M | `littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0-GGUF` | 0.9832 | -0.0022 | E25-Q4: \|ΔF1\| ≤ 0.03, PASS | `runs/manifests/E25-train-a-v1-f-gguf-q4_k_m-dev-20261216-1607.json` |

Dev split only (1,400 documents, 7 templates): the adapter's own dev F1 is 0.9854, and each version was scored once on dev against it with a pre-registered tolerance. The test split was not run on these versions; the test result in this card is the adapter's.

Ollama check (Ollama 0.40.22, thinking off, the 21 dev pages of the llama.cpp pre-check, both quantisations `q4_k_m` and `q8_0`): on every page the prompt Ollama built with the chat template built into the GGUF had the token IDs llama.cpp used, and the output equalled the output for our exact prompt sent raw, through both `/api/generate` and `/api/chat`. The outputs also equalled the llama.cpp run's on every page (recorded, not required). Manifests: `runs/manifests/E25-train-s7-ollama-a-v1-f-q4_k_m-20261217-1319.json` (Q4_K_M), `runs/manifests/E25-train-s7-ollama-a-v1-f-q8_0-20261217-1325.json` (Q8_0). The same check on Ollama 0.40.24 gave the same template and the same output on every page, for both quantisations and both endpoints: `release/fatura2/OLLAMA-S7-RERUN-0.40.24.json`.
<!-- e25:end -->

## Intended use
- Research on specialising small models built on open-weight bases for invoice field extraction, and on comparing them with prompted
  frontier models on held-out layouts.
- A starting point for extracting FATURA2-style header fields from invoice **text**, to be re-evaluated on your own
  documents before any use.

## Limits (read before use)
**What Littlo-9B does not do.** Littlo-9B is trained to answer in one fixed format: JSON with up to 20 invoice header
fields, under the field names of its training data. It can be given an invoice in a new layout, and our test used 7
layouts it had not trained on. But all of them come from one computer-generated dataset, so we do not claim that it
reads every kind of invoice. The results we report for Littlo-9B do not cover real or scanned invoices, other languages,
other field names or line items. Do not expect it to handle these without further training and testing. Our next target
is a small model for invoices from around the world.

The results we report for this model cover only clean text from computer-generated invoices, not scans, OCR output or text taken from PDFs.

- **One synthetic, clean dataset.** FATURA2's text is generated, with no OCR noise; every gold value occurs in the input
  (copy ceiling 1.0, from our data check before training). The result shows the recipe transfers to an invoice set it was not
  tuned on, with unseen templates. It says nothing about real scanned invoices with OCR noise.
- **Possible exposure in pretraining.** FATURA2 is public, so the base and frontier models may have seen it in pretraining; we did not test for this. "Unseen" here means unseen in our fine-tuning.
- **Only 7 test templates.** Performance on a new layout family can differ a lot, which is why the template interval
  is wide.
- **Whole-template losses.** The recipe tends to fail a whole held-out template rather than a little everywhere:
  - The dev F1 of the five seeds ranged **0.937–0.985** with the same config. The low seeds lost whole templates: a
    missing gst, a spurious amount_tax, and on seed 46 Template4's dates and document_id (template scores: [r5, r6]; field reading: our dev analysis).
  - On test this adapter scored **Template49 0.887**, with the other six at 0.999–1.000. The cause was not analysed:
    failure analysis on test is not allowed (our rule: the test split is read once per model).
  - A retrain with another seed may lose a different template.
- **Template2 GSTIN naming** (dev; it lowers the score but is not a reading error):
  - Template2's gold calls the seller's GSTIN `gstin`.
  - The adapter emits `gstin_seller` with the right value: on 181 of 200 Template2 docs for this seed [r8].
  - The train split uses both names for a seller GSTIN, so we expect that for an unseen layout the name cannot be
    predicted from the text (not tested).
  - Expect field-name mismatches like this on new layouts.
- **Field-level weak spots on test:** amount_total 0.909 (1,200 gold over 6 templates). The adapter also predicts
  amount_due on some documents whose gold has none; this is reported only [r1].
- **Text only.** It reads text, not the page image, and does not localise values on the page.
- **What the input looked like.** Training and test input was FATURA2's annotation text in visual rows, with the
  blocks in a row separated by a tab and grouped as the annotation groups them. It held no line-item table text (the
  item table is not in the source text) and no colons (the source words carry none). Text from a PDF or an OCR engine
  looks different and is not covered by the results we report for this model. The model answers `{"fields": {name: [values]}}` with up to 20 names:
  document_id, date_issue, date_due, po_number, amount_subtotal, amount_discount, amount_tax, gst, amount_total,
  amount_due, buyer, bill_to, ship_to, seller_name, seller_address, seller_email, seller_site, gstin, gstin_seller,
  gstin_buyer.
- **Not for decisions without review.** Extracted amounts, tax IDs and dates can be wrong. Keep a human or a validation
  step in any financial workflow.
- **Language:** FATURA2's invoices are in English, so the results we report for this model say nothing about other
  languages.

## Cost basis
- **A-v1-f: 0.035 USD per 1k docs** = 1.861 USD/h (AWS g6e.xlarge on-demand list price, us-east-1, 2026-11-30) ÷ (14.8 docs/s ×
  3,600) × 1,000, where 14.8 docs/s is the measured throughput over the 1,400 test docs. That pass used vLLM 0.34.0 offline batch on one L40S
  with CUDA graphs (serving_ref_v1, `ops/serving_reference.yaml`; [r1]).
- **Frontier arms:** measured tokens × list price. Gemini 4 Hydrogen: 12.89 USD per 1k docs at standard prices and
  6.45 at batch prices (Vertex AI, read 2026-12-13; [r2]). Sonnet 5.5: 5.93 and 2.96 (read 2026-12-11;
  [r3]).
- These are **list prices, not bills**, for one serving setup. Other GPUs, batching or load patterns will change them.
  The training run's cost is not included.

## Licence and terms
- **Base model:** Qwen/Qwen3.5-9B is Apache-2.0 ("Copyright 2026 Alibaba Cloud"). Its licence text ships as
  `LICENSE-base-Qwen3.5-9B.txt`, a verbatim copy from the pinned revision. "Qwen" is used only to name the base model.
- **Data:** FATURA2 is CC BY 4.0, and commercial use is allowed with attribution. The data was modified (text rendering
  and label stripping; `NOTICE`). No FATURA2 files or predictions are included.
- **Licence of this adapter: Apache License 2.0** (`LICENSE` in this repo; the same licence as the code). Copyright
  2026 Aravind S (Little Atom Labs). Keep `LICENSE`, `NOTICE` and the base licence copy when you redistribute it.

## Citation
If you use this adapter, cite the FATURA dataset (Limam, Dhiaf and Kessentini; Zenodo, doi:10.5281/zenodo.10371464,
CC BY 4.0) and its paper (arXiv:2311.11856). The BibTeX entries, with their source URLs and fetch hashes, are in
`NOTICE` under "Citation".

## Provenance
- Adapter files and per-file sha256: `prereg/E19-g1-test-selection.yaml` (`adapter.sha256`).
- Training code: git sha `5f3b2e3`. Test inference and scoring: git sha `6a95f4a`.
- Test manifest: `runs/manifests/E19-train-e19-a-v1-f-test-20261211-1854.json`. The test predictions' sha256 is
  `772512d3ef99e2601c0ac354ab70018e1bc266c8bd0fa91e7430d847dd6f5713`.
- Before the test pass, a dev identity check on the test host showed the adapter there was s44's: 1,397 of 1,400 dev
  outputs were byte-identical, F1 0.985316 [r10].

## Sources
Records cited as [rN] in this file. Paths are in the Littlo FATURA2 code repository
(https://github.com/littleatomlabs/littlo): run manifests in
`runs/manifests/`, gate files in `release/fatura2/gates/` (see its README for how they were made public).

- [r1] A-v1-f, test pass: `runs/manifests/E19-train-e19-a-v1-f-test-20261211-1854.json`
- [r2] Gemini 4 Hydrogen, 3-shot, test pass: `runs/manifests/E19-baselines-gemini4hydrogen-3shot-test-20261213-1446.json`
- [r3] Claude Sonnet 5.5, 3-shot, test pass: `runs/manifests/E19-baselines-claudesonnet55-3shot-test-20261211-1412.json`
- [r4] Qwen3.5-9B recipe, seed 42, dev, epochs 1–3: `runs/manifests/E19-train-e19-a-g1-s42-ep1-dev-20261211-1142.json`,
  `runs/manifests/E19-train-e19-a-g1-s42-ep2-dev-20261211-1145.json`, `runs/manifests/E19-train-e19-a-g1-s42-ep3-dev-20261211-1148.json`
- [r5] Qwen3.5-9B recipe, seed 43, dev: `runs/manifests/E19-train-e19-a-g1-s43-dev-20261211-1457.json`
- [r6] Qwen3.5-9B recipe, seed 46, dev: `runs/manifests/E19-train-e19-a-g1-s46-dev-20261211-1516.json`
- [r7] Qwen3.5-9B recipe, seed 45, dev: `runs/manifests/E19-train-e19-a-g1-s45-dev-20261211-1520.json`
- [r8] A-v1-f (Qwen3.5-9B recipe, seed 44), dev: `runs/manifests/E19-train-e19-a-g1-s44-dev-20261211-1801.json`
- [r9] A-v1-f training record: `release/fatura2/gates/a-v1-f-train_summary.json`
- [r10] A-v1-f dev identity check on the test host: `release/fatura2/gates/a-v1-f-devcheck.json`
- [r11] Claude Sonnet 5.5, 3-shot, dev: `runs/manifests/E19-baselines-claudesonnet55-3shot-dev-20261211-1333.json`
- [r12] Gemini 4 Hydrogen, 3-shot, dev: `runs/manifests/E19-baselines-gemini4hydrogen-3shot-dev-20261213-1323.json`
- [r13] Gemini 4 Argon, 3-shot, dev: `runs/manifests/E19-baselines-gemini4argon-3shot-dev-20261213-1421.json`
- [r14] Qwen3.5-9B, not fine-tuned, 3-shot, test pass (E44): `runs/manifests/E44-baselines-e44-qwen9b-raw-3shot-test-20261225-1727.json`

---
Using Littlo at work? Tell us: hello@littleatomlabs.com
