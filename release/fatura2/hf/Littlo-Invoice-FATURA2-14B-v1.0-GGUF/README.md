---
license: apache-2.0
base_model: microsoft/phi-4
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

# Littlo-Invoice-FATURA2-14B-v1.0-GGUF

> Paths such as `runs/manifests/…` are files in the code repository, https://github.com/littleatomlabs/littlo.

These are the base weights of `microsoft/phi-4` @`2db69c1c3e91a05d2c64a3185acfbaf36f744e25` with the Littlo LoRA adapter `littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0` merged in, then quantised to Q8_0 and Q4_K_M with llama.cpp `v1.2.0` (commit `7b923e60a`, b13368).

It turns the text of an invoice into JSON with up to 20 header fields (FATURA2). The model card, with the test result, the training recipe and the limits, is `littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0`.

**Before you use it:** the results we report for this model cover only clean text from computer-generated invoices, not scans, OCR output or text taken from PDFs. It doesn't extract line items. Values can be wrong, so have a person or a check in place before any payment or tax step.

**Known weak spots of the adapter on test** (copied from the model card; these GGUF files were checked on dev only):
Whole-template losses (here Template30, Template49 and Template50 are the weak ones). On the test, this model found 405 of 600 bill_to values and 105 of 200 gstin values. It also gave 174 amount_total, 119 buyer and 99 document_id values that don't match the labels. Check these fields before you use them.

## Run with Ollama
You need Ollama, `jq` for the API call, and the Hugging Face command-line tool `hf` (from the `huggingface_hub` Python package) to download files.

Always run with thinking off: `--think=false` on the command line, `"think": false` in the API. Ollama renders this model with the Modelfile's own template, which has no thinking block; we tested it only with thinking off, so keep the flag.

Put the page text in `invoice.txt`. The prompt is built from the file, so the shell never interprets the invoice text: amounts such as `$45.10` stay as they are, and nothing in the text can run as a command.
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

Keep each invoice short: the instruction, the text and the answer must fit in 4,096 tokens together. Ollama may cut longer text without showing an error, and the answer can then look complete when it isn't. The results we report for this model do not cover longer invoices.

If `ollama run` can't find the model, build it on your machine from this repo (same files, same Modelfile):
```bash
hf download littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0-GGUF Littlo-Invoice-FATURA2-14B-v1.0-Q4_K_M.gguf Modelfile-14B-Q4_K_M --local-dir littlo-14b
(cd littlo-14b && ollama create littleatomlabs/littlo-invoice-fatura2-14b -f Modelfile-14B-Q4_K_M)
```
The commands above then work unchanged.

Tags: `latest` (= `q4_k_m`) and `q8_0`. The Ollama check below ran on our laptop, on versions 0.40.22 and 0.40.24, with the same results on both. On the two cloud machines we tried (g6e.xlarge, c7i.4xlarge), the 14B `q8_0` file (15.6 GB) did not load within Ollama 0.40.24's default 5-minute load limit. We suggest starting with `latest` (= `q4_k_m`). Other versions are untested: Ollama chooses the chat template itself, and another version may choose differently.

Ollama check (Ollama 0.40.22, thinking off, the 21 dev pages of the llama.cpp pre-check, both quantisations `q4_k_m` and `q8_0`): on every page the prompt Ollama built with the template in our Modelfile had the token IDs llama.cpp used, and the output equalled the output for our exact prompt sent raw, through both `/api/generate` and `/api/chat`. The outputs also equalled the llama.cpp run's on every page (recorded, not required). Manifests: `runs/manifests/E25-train-s7-ollama-e22-phi4-stack-d-q4_k_m-20261217-1345.json` (Q4_K_M), `runs/manifests/E25-train-s7-ollama-e22-phi4-stack-d-q8_0-20261217-1353.json` (Q8_0). The same check on Ollama 0.40.24 gave the same template and the same output on every page, for both quantisations and both endpoints: `release/fatura2/OLLAMA-S7-RERUN-0.40.24.json`.

## Files and dev gates
| version | where | dev f1_fatura_v1 | ΔF1 vs the adapter (dev) | gate (pre-registered) | source |
|---|---|---|---|---|---|
| GGUF Q8_0 | this repo | 0.9833 | -0.0008 | E25-Q8: \|ΔF1\| ≤ 0.01, PASS | `runs/manifests/E25-train-e22-phi4-stack-d-gguf-q8_0-dev-20261217-0310.json` |
| GGUF Q4_K_M | this repo | 0.9797 | -0.0044 | E25-Q4: \|ΔF1\| ≤ 0.03, PASS | `runs/manifests/E25-train-e22-phi4-stack-d-gguf-q4_k_m-dev-20261217-0332.json` |

Dev split only (1,400 documents, 7 templates): the adapter's own dev F1 is 0.9840, and each version was scored once on dev against it with a pre-registered tolerance. The test split was not run on these versions; the test result in the model card is the adapter's.
The gated runs served each file with llama.cpp `llama-server` v1.2.0 (temperature 0.0, seed 0, 4,096-token context per slot, at most 1,024 new tokens).

| file | bytes | sha256 |
|---|---|---|
| `Littlo-Invoice-FATURA2-14B-v1.0-Q8_0.gguf` | 15,580,504,320 | `9b4059a8e35ccea56b79ae3473a7c71b68bc1491f8bbe2cebbca6f8b6c29cbf0` |
| `Littlo-Invoice-FATURA2-14B-v1.0-Q4_K_M.gguf` | 9,059,262,720 | `c0ff6f4b05a82ed53ee387a411cf461738a6c912c06de992945d17abbd9227ff` |
| `Modelfile-14B-Q4_K_M` | 23,332 | `683ce087a1bf87372d521849831865bdd2df0413e397bd01270fa3757ec4bc00` |
| `Modelfile-14B-Q8_0` | 23,320 | `0c32489e20edae1121740e08a17a8258bc5b85d065e7c5718536775cf71cf6ef` |

The gates and the Ollama check above, on both versions, ran on these files under the working name Atomlet. Each GGUF here differs from the tested one only in its `general.name` field, with every tensor byte the same, and each Modelfile only in the name (proof, per file: `release/fatura2/RENAME-FAMILY.json` in the code repository, https://github.com/littleatomlabs/littlo).

## Licence
- **Our changes in these files: Apache License 2.0** (`LICENSE`). Copyright 2026 Aravind S (Little Atom Labs). The files also contain Microsoft's phi-4 weights, which our adapter changed, and its tokenizer. Microsoft's part stays under the MIT License.
- **Base model:** `microsoft/phi-4` is MIT; its licence text is `LICENSE-base-phi-4.txt`, a verbatim copy from the pinned revision. Keep it with the files.
- Third-party notices, including the FATURA2 dataset (CC BY 4.0) and what we changed: `NOTICE`.

---
Using Littlo at work? Tell us: hello@littleatomlabs.com
