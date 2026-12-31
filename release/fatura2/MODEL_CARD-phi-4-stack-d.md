---
# Model card for littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0, a LoRA adapter for microsoft/phi-4 trained on FATURA2 invoices.
# Published by Little Atom Labs. Licence: Apache-2.0 for our adapter and code (LICENSE); the merged weights also hold
# Microsoft's phi-4 part, which stays under MIT; third-party notices: NOTICE. The run manifests behind
# every number are in the code repository (runs/manifests/); REPRODUCE-FATURA2.md there gives the steps.
license: apache-2.0
base_model: microsoft/phi-4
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

# Littlo-Invoice-FATURA2-14B-v1.0

LoRA adapter for `microsoft/phi-4` @`2db69c1c3e91a05d2c64a3185acfbaf36f744e25`.

> Repo `littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0`, published by Little Atom Labs as
> part of the Littlo family (display name "Littlo Invoice v1 (14B)"). Internal name: **e22-phi4-stack-d** (= seed 43),
> the name used in the run manifests and the rest of this card. Licence: our adapter and code are Apache-2.0. The merged
> weights in `merged/` also contain Microsoft's phi-4 weights, which our adapter changed, and its tokenizer: our changes
> there are Apache-2.0, and Microsoft's part stays under the MIT License. Third-party notices: `NOTICE` (in the code repository: `release/fatura2/NOTICE.md`). The base's MIT licence ships as `LICENSE-base-phi-4.txt`.
> Paths such as `runs/manifests/…` are files in the code repository, https://github.com/littleatomlabs/littlo.

It was trained on the same data with the recipe used for A-v1-f (Qwen3.5-9B); the base and its LoRA target-module
names are the only changes. It turns the text of an invoice into JSON with up to 20 header fields. It extracts no line
items.

**Why it exists.** It tests whether the recipe survives a change of base model (experiment E22). On FATURA2
it did for phi-4, the fourth new base we trained on that dataset. phi-4 was added later, when the granite and Olmo test scores were known and 1 of the first 3 bases on FATURA2 had passed. Its rules were set before its own test, and the check on single fields was revised. The gate's claim, verbatim [r1]:
> "the owned recipe survives a swap to x on FATURA2: x-stack-d is within 3 points of A-v1-f on test, beats raw x on
> dev, passes the S4 guard, at <= 1/10 of the frontier's cost"

with, beside it, verbatim: "gst is not guarded against whole-template losses: A itself loses every gst template on some
seed". The paired template interval includes 0: the test can't tell them apart, but it doesn't show that they
are equal, so we claim only "within 3 points".

## Result (one test pass)
On the 1,400 computer-generated FATURA2 test documents from **7 templates not seen in training**:

| system | test f1_fatura_v1 | template t-interval (95%, df 6) | USD per 1k docs (serving_ref_v1) | source |
|---|---|---|---|---|
| **e22-phi4-stack-d** (this adapter) | **0.9600** | [0.9127, 1.0062] | **0.0424** | [r2] |
| A-v1-f (Qwen3.5-9B, same recipe) | 0.981 | [0.944, 1.023] | 0.035 | [r3] |

- **E22-T gate: PASS** [r1]: S2-test 0.9600 ≥ 0.951 (A-v1-f's 0.981 − 0.03; margin +0.0090); S3 0.0424 ≤ 0.593
  USD per 1k docs (1/10 of Sonnet 5.5's 5.93).
- **Against A-v1-f** (paired template t, beside): −0.0243, CI [−0.0631, +0.0145]; 2 of 7 templates higher, 1 tied.
  phi-4 is 2.1 points below A-v1-f and 0.9 above the gate line; its worst template is −0.096 against A-v1-f
  (Template30), then Template50 −0.075 [r1].
  Printed F1 is pooled over documents; intervals and paired differences use the mean of the per-template scores, so
  they need not equal the difference of two printed scores.
  - Host types for this comparison: both test passes on g6e.xlarge; A's dev passes for seeds 42–44 on g6e.2xlarge
    and for seeds 45–46 on g6e.xlarge; this base's dev passes on g6e.2xlarge.
- Per test template: Template30 0.904, Template49 0.890, Template50 0.925, the other 4 ≥ 0.997 [r2].
- **Dev (E22-D, [r4]):** 3-seed mean 0.9840 (s42 0.9839, s43 0.9840, s44 0.9840; SD 0.00009); stack − raw phi-4
  3-shot (0.9365, [r5]) paired template t +0.0514, CI [+0.0020, +0.1009] [r4].
- **One test pass.** The test split was used once for this adapter. There were three attempts: attempts 1 and 2 were
  refused before any test row was read, and only attempt 3 read test rows [r7].

**Also beside the claim**, from the E22-T gate file (`release/fatura2/gates/e22t-phi4.json`), the same
items as in `RESULTS-FATURA2.md`:
- **Adapter size:** A 58,195,968, granite 98,959,360, phi-4 111,411,200 trainable LoRA parameters at r32 (CPU
  meta-device check): the adapters differ in size by base. phi-4 has fused qkv / gate_up projections, and LoRA r32 sits on
  the fused modules.
- **gst on dev, per seed (s42, s43, s44) vs A's 5-seed range:** Template2 0.997, 1.000, 1.000 vs 0.792–1.000;
  Template48 1.000, 1.000, 1.000 vs 0.020–1.000; Template7 0.997, 0.997, 0.997 vs 0.438–0.997.
- **Guard power,** measured at 3-vs-5 with E21 granite / B dev seeds as carriers, cells detected out of 61, first
  with the granite carrier, then with the B carrier: wrong value: whole template 58 and 58, half 58 and 58, quarter 47
  and 54; omission: whole template 58 and 58, half 48 and 54, quarter 25 and 25 (slice drops ≤ 2 points are not blocked, by design). gst 0/3 at every size and kind.
- **P1:** P1 ignores X's own seed variance (its "every X seed" clause partly covers it).
- **Tuned on A:** the training settings (learning rate, LoRA rank, epochs) were chosen on the base model Qwen3.5-9B (A), in earlier
  experiments on CORD and on DocILE, a research-use-only invoice dataset, and were not re-tuned for phi-4; only the base
  and its LoRA target-module names change. No DocILE document, label or score is in this release, and none was used to train these weights.
- **E22-D's S2 is a point estimate;** E21's false-pass band: the lead accepted S2's false-pass band knowingly (P(pass)
  about 74% at a true mean of 0.945, 50% at 0.938, 6% at 0.920, normal model, SD 0.020). [normal model for the 3-seed mean, per-seed SD 0.020]

## Training
- **Data and metric:** as for A-v1-f (FATURA2, all 7,200 train docs; f1_fatura_v1; the split by layout encoded in the annotation file names).
- **Recipe:** A-v1-f's QLoRA recipe (r 32, α 64, dropout 0.05; lr 1e-4; 3 epochs, effective batch 16; max length
  2,048), seed 43 (`configs/e22_phi4_stack_s43.yaml`), with phi-4's projection names as targets: the fused `qkv_proj`
  and `gate_up_proj`, plus `o_proj` and `down_proj`, in all 40 layers. **111,411,200** trainable LoRA parameters
  [r6]. The recipe was tuned on A-v1-f's base (lr, rank, epochs), not on phi-4.
- **Selection:** stack_d = s43 by the frozen rule (s43 and s44 tie on every per-doc count; separate runs; [r4]).
- **Compute:** 2.73 h of training (9,834 s) on one NVIDIA L40S, 1,350 steps (`train_wall_s` [r8];
  steps = 7,200 docs × 3 epochs ÷ effective batch 16).
- **Adapter files and per-file sha256:** `release/fatura2/CHECKSUMS-phi4-stack-s43.txt` (the six files of the stored adapter folder plus `train_summary.json`; this repo publishes two of them, `adapter_model.safetensors` and `adapter_config.json`).
  `adapter_model.safetensors` is 445,688,440 bytes, sha256
  `d8f124753156c3e497b97da6345b66e6220025dbbc841fac774b30f52e4e791a`. Any download or export is re-hashed against that list.

## How to use
### Ollama (merged GGUF)
You need Ollama, `jq` for the API call, and the Hugging Face command-line tool `hf` (from the `huggingface_hub` Python package) to download files.

Always run with thinking off: `--think=false` on the command line, `"think": false` in the API. Ollama renders this
model with the Modelfile's own template, which has no "thinking" block; we tested it only with thinking off, so keep
the flag.
Put the page text in `invoice.txt`. The prompt is built from the file, so the shell never interprets the invoice text:
amounts such as `$45.10` stay as they are, and nothing in the text can run as a command.
```bash
printf '%s\n\n%s' 'Extract the header fields of this invoice (text of the page). Output only JSON: {"fields": {field: [values]}}.' "$(cat invoice.txt)" > prompt.txt
ollama run littleatomlabs/littlo-invoice-fatura2-14b --think=false < prompt.txt
```
API (`jq` escapes the text for JSON):
```bash
jq -Rs '{model: "littleatomlabs/littlo-invoice-fatura2-14b", prompt: ., think: false, stream: false}' prompt.txt | curl -s http://localhost:11434/api/generate -d @-
```
Tested with Ollama 0.40.24.
The reply is Ollama's whole JSON object; the model's answer is its `response` field. To print only the answer, add `| jq -r .response` at the end of the API line (our command check ran the line as shown, without it).

Keep each invoice short: the instruction, the text and the answer must fit in 4,096 tokens together. Ollama may cut
longer text without showing an error, and the answer can then look complete when it isn't. The results we report for this
model do not cover longer invoices.

If `ollama run` can't find the model, build it on your machine from the GGUF repo (same files, same Modelfile):
```bash
hf download littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0-GGUF Littlo-Invoice-FATURA2-14B-v1.0-Q4_K_M.gguf Modelfile-14B-Q4_K_M --local-dir littlo-14b
(cd littlo-14b && ollama create littleatomlabs/littlo-invoice-fatura2-14b -f Modelfile-14B-Q4_K_M)
```
The commands above then work unchanged.
The prompt is the instruction above, a blank line, then the page text, as one user message. Tags: `latest` (=
`q4_k_m`) and `q8_0`. The Ollama check ran on our laptop, on versions 0.40.22 and 0.40.24, with the same results on both. On the two cloud machines we tried (g6e.xlarge, c7i.4xlarge), the 14B `q8_0` file (15.6 GB) did not load within Ollama 0.40.24's default 5-minute load limit. We suggest starting with `latest` (= `q4_k_m`). Other versions are untested: Ollama chooses the chat template itself, and another version
may choose differently. The Modelfile sets greedy decoding (temperature 0), a 4,096-token context and at most 1,024 new
tokens. If the model isn't on Ollama yet, build it from the GGUF repo as shown above.

### vLLM (LoRA adapter)
```python
# Illustrative; release/fatura2/REPRODUCE-FATURA2.md gives the exact serving setup behind the numbers above.
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

llm = LLM(
    "microsoft/phi-4",
    revision="2db69c1c3e91a05d2c64a3185acfbaf36f744e25",
    enable_lora=True,
    max_lora_rank=32,
    max_model_len=4096,
)
params = SamplingParams(temperature=0.0, max_tokens=1024)  # generation ends at phi-4's own eos, <|im_end|>
tok = llm.get_tokenizer()
msgs = [
    {"role": "user", "content": INSTRUCTION + "\n\n" + page_text}
]  # INSTRUCTION = the instruction line above (fatura_prompt_v1)
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
out = llm.generate([prompt], params, lora_request=LoRARequest("e22-phi4-stack-d", 1, "<adapter_dir>"))
```
The numbers above come from vLLM 0.34.0, offline batch, greedy decoding, on one L40S (12.2 docs/s on the test set).

<!-- e25:begin (generated by oi/e25/hfcards.py; edit the generator, not this text) -->
## Merged and quantised versions
These are the base weights of `microsoft/phi-4` @`2db69c1c3e91a05d2c64a3185acfbaf36f744e25` with the Littlo LoRA adapter `littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0` merged in. The `-GGUF` repo holds the same weights quantised with llama.cpp. Both are modified copies of the base weights; see `NOTICE`.

| version | where | dev f1_fatura_v1 | ΔF1 vs the adapter (dev) | gate (pre-registered) | source |
|---|---|---|---|---|---|
| merged bf16 | `merged/` in this repo | 0.9838 | -0.0003 | E25-M: \|ΔF1\| ≤ 0.005, PASS | `runs/manifests/E25-train-e22-phi4-stack-d-merged-bf16-dev-20261217-0250.json` |
| GGUF Q8_0 | `littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0-GGUF` | 0.9833 | -0.0008 | E25-Q8: \|ΔF1\| ≤ 0.01, PASS | `runs/manifests/E25-train-e22-phi4-stack-d-gguf-q8_0-dev-20261217-0310.json` |
| GGUF Q4_K_M | `littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0-GGUF` | 0.9797 | -0.0044 | E25-Q4: \|ΔF1\| ≤ 0.03, PASS | `runs/manifests/E25-train-e22-phi4-stack-d-gguf-q4_k_m-dev-20261217-0332.json` |

Dev split only (1,400 documents, 7 templates): the adapter's own dev F1 is 0.9840, and each version was scored once on dev against it with a pre-registered tolerance. The test split was not run on these versions; the test result in this card is the adapter's.

Ollama check (Ollama 0.40.22, thinking off, the 21 dev pages of the llama.cpp pre-check, both quantisations `q4_k_m` and `q8_0`): on every page the prompt Ollama built with the template in our Modelfile had the token IDs llama.cpp used, and the output equalled the output for our exact prompt sent raw, through both `/api/generate` and `/api/chat`. The outputs also equalled the llama.cpp run's on every page (recorded, not required). Manifests: `runs/manifests/E25-train-s7-ollama-e22-phi4-stack-d-q4_k_m-20261217-1345.json` (Q4_K_M), `runs/manifests/E25-train-s7-ollama-e22-phi4-stack-d-q8_0-20261217-1353.json` (Q8_0). The same check on Ollama 0.40.24 gave the same template and the same output on every page, for both quantisations and both endpoints: `release/fatura2/OLLAMA-S7-RERUN-0.40.24.json`.
<!-- e25:end -->

## Intended use
The same as A-v1-f: research on specialising models built on open-weight bases for invoice field extraction, and a
starting point to re-evaluate on your own documents before any use.

## Limits
The results we report for this model cover only clean text from computer-generated invoices, not scans, OCR output or text taken from PDFs.

- **What the input looked like.** Training and test input was FATURA2's annotation text in visual rows, with the
  blocks in a row separated by a tab and grouped as the annotation groups them. It held no line-item table text (the
  item table is not in the source text) and no colons (the source words carry none). Text from a PDF or an OCR engine
  looks different and is not covered by the results we report for this model. The model answers `{"fields": {name: [values]}}` with up to 20 names (on the test it also gave `seller_gstin` twice, so allow for other names):
  document_id, date_issue, date_due, po_number, amount_subtotal, amount_discount, amount_tax, gst, amount_total,
  amount_due, buyer, bill_to, ship_to, seller_name, seller_address, seller_email, seller_site, gstin, gstin_seller,
  gstin_buyer.
- **Possible exposure in pretraining.** FATURA2 is public, so the base and frontier models may have seen it in pretraining; we did not test for this.

The same as A-v1-f and granite-stack-d: one synthetic, clean dataset with 7 test templates; text only; whole-template
losses (here Template30, Template49 and Template50 are the weak ones); not for decisions without review.

On the test, this model found 405 of 600 bill_to values and 105 of 200 gstin values. It also gave 174 amount_total,
119 buyer and 99 document_id values that don't match the labels. Check these fields before you use them.

## Cost basis
- **0.0424 USD per 1k docs** = 1.861 USD/h (AWS g6e.xlarge on-demand list price, us-east-1, 2026-11-30) ÷ (12.2 docs/s × 3,600) × 1,000, where 12.2 docs/s is the measured throughput on the 1,400 test docs (serving_ref_v1; [r2]).
- **Sonnet 5.5's 5.93 USD per 1k docs** is measured tokens × list price, read 2026-12-11.
- These are list prices, not bills. The training cost is not included.

## Licence and terms
- **Base model:** microsoft/phi-4 is MIT ("Copyright (c) Microsoft Corporation."). Its licence text ships as
  `LICENSE-base-phi-4.txt`, a byte-for-byte copy from the pinned revision (source, date and sha256 in `NOTICE`).
  The base repository has no NOTICE file. "Phi" is used only to name the base model; Microsoft does not endorse this
  work.
- **Data:** FATURA2, CC BY 4.0, modified (see `NOTICE`).
- **Licence of this adapter: Apache License 2.0** (`LICENSE` in this repo; the same licence as the code). Copyright
  2026 Aravind S (Little Atom Labs). Keep `LICENSE`, `NOTICE` and the base licence copy when you redistribute it.

## Citation
If you use this adapter, cite the FATURA dataset (Limam, Dhiaf and Kessentini; Zenodo, doi:10.5281/zenodo.10371464,
CC BY 4.0) and its paper (arXiv:2311.11856). The BibTeX entries, with their source URLs and fetch hashes, are in
`NOTICE` under "Citation".

## Provenance
- Test manifest: `runs/manifests/E22-loop-e22-phi4-stack-d-test-20261213-1657.json`. The test pass
  ran once, behind the test-once guard (`ops/test_guard.py`); its receipt stays with our private records.
- Dev manifests: `runs/manifests/E22-loop-e22-phi4-stack-s4{2,3,4}-dev-20261213-*.json`; gate files
  `release/fatura2/gates/gate-E22-D-phi4.json`, `E22-D-phi4.json` (dev) and `e22t-phi4.json` (test).
- Training record: `release/fatura2/gates/phi4-stack-d-train_summary.json` [r8] (seed 43, base revision 2db69c1c, `train_wall_s` 9,833.6).

## Sources
Records cited as [rN] in this file. Paths are in the Littlo FATURA2 code repository
(https://github.com/littleatomlabs/littlo): run manifests in
`runs/manifests/`, gate files in `release/fatura2/gates/` (see its README for how they were made public).

- [r1] E22-T gate, phi-4: `release/fatura2/gates/e22t-phi4.json`
- [r2] e22-phi4-stack-d, test pass: `runs/manifests/E22-loop-e22-phi4-stack-d-test-20261213-1657.json`
- [r3] A-v1-f, test pass: `runs/manifests/E19-train-e19-a-v1-f-test-20261211-1854.json`
- [r4] E22-D gate, phi-4 (verdict; computation): `release/fatura2/gates/gate-E22-D-phi4.json`, `release/fatura2/gates/E22-D-phi4.json`
- [r5] raw phi-4, 3-shot, dev: `runs/manifests/E22-loop-e22-phi4-raw-3shot-dev-20261213-0850.json`
- [r6] phi-4 recipe, seed 42, dev: `runs/manifests/E22-loop-e22-phi4-stack-s42-dev-20261213-1207.json`
- [r7] e22-phi4-stack-d test attempts: `release/fatura2/gates/e22t-phi4-attempts.json`
- [r8] e22-phi4-stack-d training record: `release/fatura2/gates/phi4-stack-d-train_summary.json`

---
Using Littlo at work? Tell us: hello@littleatomlabs.com
