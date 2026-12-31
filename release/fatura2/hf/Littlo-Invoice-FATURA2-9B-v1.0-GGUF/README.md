---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - llama.cpp
  - ollama
  - document-understanding
  - information-extraction
  - invoices
  - fatura2
---

# Littlo-Invoice-FATURA2-9B-v1.0-GGUF

> Paths such as `runs/manifests/…` are files in the code repository, https://github.com/littleatomlabs/littlo.

These are the base weights of `Qwen/Qwen3.5-9B` @`c202236235762e1c871ad0ccb60c8ee5ba337b9a` with the Littlo LoRA adapter `littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0` merged in, then quantised to Q8_0 and Q4_K_M with llama.cpp `v1.2.0` (commit `7b923e60a`, b13368).

**Text only.** The base checkpoint also holds a vision tower and a multi-token-prediction (MTP) head. The merge loads the base as a causal language model, which has neither, so these files include neither: they read text and predict one token at a time. The GGUF metadata still declares one nextn (MTP) layer, with no tensors for it; llama.cpp loads and serves it.

It turns the text of an invoice into JSON with up to 20 header fields (FATURA2). The model card, with the test result, the training recipe and the limits, is `littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0`.

**Before you use it:** the results we report for this model cover only clean text from computer-generated invoices, not scans, OCR output or text taken from PDFs. It doesn't extract line items. Values can be wrong, so have a person or a check in place before any payment or tax step.

**What Littlo-9B does not do.** Littlo-9B is trained to answer in one fixed format: JSON with up to 20 invoice header fields, under the field names of its training data. It can be given an invoice in a new layout, and our test used 7 layouts it had not trained on. But all of them come from one computer-generated dataset, so we do not claim that it reads every kind of invoice. The results we report for Littlo-9B do not cover real or scanned invoices, other languages, other field names or line items. Do not expect it to handle these without further training and testing. Our next target is a small model for invoices from around the world.

**Known weak spots of the adapter on test** (copied from the model card; these GGUF files were checked on dev only):
On test this adapter scored **Template49 0.887**, with the other six at 0.999–1.000. On the test, the 9B model missed 200 of the 1,200 invoice totals. It also added 200 "amount due" values that the labels don't have. Nearly all of these are on one layout (Template49); the cause was not analysed. Check the total before you use it.

## Run with Ollama
You need Ollama, `jq` for the API call, and the Hugging Face command-line tool `hf` (from the `huggingface_hub` Python package) to download files.

Always run with thinking off: `--think=false` on the command line, `"think": false` in the API. Without it, Ollama opens a "thinking" block that this model was not trained for, and the output is not what the numbers below measured.

Put the page text in `invoice.txt`. The prompt is built from the file, so the shell never interprets the invoice text: amounts such as `$45.10` stay as they are, and nothing in the text can run as a command.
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

Keep each invoice short: the instruction, the text and the answer must fit in 4,096 tokens together. Ollama may cut longer text without showing an error, and the answer can then look complete when it isn't. The results we report for this model do not cover longer invoices.

If `ollama run` can't find the model, build it on your machine from this repo (same files, same Modelfile):
```bash
hf download littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0-GGUF Littlo-Invoice-FATURA2-9B-v1.0-Q4_K_M.gguf Modelfile-9B-Q4_K_M --local-dir littlo-9b
(cd littlo-9b && ollama create littleatomlabs/littlo-invoice-fatura2-9b -f Modelfile-9B-Q4_K_M)
```
The commands above then work unchanged.

Tags: `latest` (= `q4_k_m`) and `q8_0`. The Ollama check below ran on versions 0.40.22 and 0.40.24, with the same results on both. Other versions are untested: Ollama chooses the chat template itself, and another version may choose differently.

Ollama check (Ollama 0.40.22, thinking off, the 21 dev pages of the llama.cpp pre-check, both quantisations `q4_k_m` and `q8_0`): on every page the prompt Ollama built with the chat template built into the GGUF had the token IDs llama.cpp used, and the output equalled the output for our exact prompt sent raw, through both `/api/generate` and `/api/chat`. The outputs also equalled the llama.cpp run's on every page (recorded, not required). Manifests: `runs/manifests/E25-train-s7-ollama-a-v1-f-q4_k_m-20261217-1319.json` (Q4_K_M), `runs/manifests/E25-train-s7-ollama-a-v1-f-q8_0-20261217-1325.json` (Q8_0). The same check on Ollama 0.40.24 gave the same template and the same output on every page, for both quantisations and both endpoints: `release/fatura2/OLLAMA-S7-RERUN-0.40.24.json`.

## Files and dev gates
| version | where | dev f1_fatura_v1 | ΔF1 vs the adapter (dev) | gate (pre-registered) | source |
|---|---|---|---|---|---|
| GGUF Q8_0 | this repo | 0.9864 | +0.0010 | E25-Q8: \|ΔF1\| ≤ 0.01, PASS | `runs/manifests/E25-train-a-v1-f-gguf-q8_0-dev-20261216-1548.json` |
| GGUF Q4_K_M | this repo | 0.9832 | -0.0022 | E25-Q4: \|ΔF1\| ≤ 0.03, PASS | `runs/manifests/E25-train-a-v1-f-gguf-q4_k_m-dev-20261216-1607.json` |

Dev split only (1,400 documents, 7 templates): the adapter's own dev F1 is 0.9854, and each version was scored once on dev against it with a pre-registered tolerance. The test split was not run on these versions; the test result in the model card is the adapter's.
The gated runs served each file with llama.cpp `llama-server` v1.2.0 (temperature 0.0, seed 0, 4,096-token context per slot, at most 1,024 new tokens).

| file | bytes | sha256 |
|---|---|---|
| `Littlo-Invoice-FATURA2-9B-v1.0-Q8_0.gguf` | 9,527,505,984 | `cfe0ca5ddfd120dc02e717e10d2aebd551d4de14d5150660a73005a2f5312a01` |
| `Littlo-Invoice-FATURA2-9B-v1.0-Q4_K_M.gguf` | 5,681,017,920 | `94a7853ce999c2c52ffc0ae7fee734581ec0b581c778dd3109e7bd936ebd4992` |
| `Modelfile-9B-Q4_K_M` | 33,532 | `8367de77a20f54e97f5e33343d377e3c64d6ec5e851bc09c5bc63758cb74533d` |
| `Modelfile-9B-Q8_0` | 33,520 | `e279f0722685729dbd584a8fb4f22e2f1f15661c22f72764b8377e92d0eb17af` |

The gates and the Ollama check above, on both versions, ran on these files under the working name Atomlet. Each GGUF here differs from the tested one only in its `general.name` field, with every tensor byte the same, and each Modelfile only in the name (proof, per file: `release/fatura2/RENAME-FAMILY.json` in the code repository, https://github.com/littleatomlabs/littlo).

## Licence
- **These files: Apache License 2.0** (`LICENSE`). Copyright 2026 Aravind S (Little Atom Labs) for the changes.
- **Base model:** `Qwen/Qwen3.5-9B` is Apache-2.0; its licence text is `LICENSE-base-Qwen3.5-9B.txt`, a verbatim copy from the pinned revision. Keep it with the files.
- Third-party notices, including the FATURA2 dataset (CC BY 4.0) and what we changed: `NOTICE`.

---
Using Littlo at work? Tell us: hello@littleatomlabs.com
