---
license: apache-2.0
base_model: ibm-granite/granite-4.2-8b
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

# Littlo-Invoice-FATURA2-8B-v1.0-GGUF

> Paths such as `runs/manifests/…` are files in the code repository, https://github.com/littleatomlabs/littlo.

These are the base weights of `ibm-granite/granite-4.2-8b` @`a7042144125ce5ae64f89610e8289647fc000b9a` with the Littlo LoRA adapter `littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0` merged in, then quantised to Q8_0 and Q4_K_M with llama.cpp `v1.2.0` (commit `7b923e60a`, b13368).

It turns the text of an invoice into JSON with up to 20 header fields (FATURA2). The model card, with the test result, the training recipe and the limits, is `littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0`.

**Before you use it:** the results we report for this model cover only clean text from computer-generated invoices, not scans, OCR output or text taken from PDFs. It doesn't extract line items. Values can be wrong, so have a person or a check in place before any payment or tax step.

**Known weak spots of the adapter on test** (copied from the model card; these GGUF files were checked on dev only):
**Template30 0.776 on test.** One whole held-out template is much worse than the rest; our 9B model (A-v1-f) scored 1.000 on it. Every gold field is found, but each doc gets 1–5 extra fields, mostly amount_total, seller_terms (not a gold field) and seller_name. Test field counts over all templates (tp/fp/fn = right/extra/missed): bill_to 493/0/107; amount_total 1,200/199/0; seller_name 1,000/51/0; seller_terms 0/150/0: this field is not in the gold and is emitted anyway.

## Run with Ollama
You need Ollama, `jq` for the API call, and the Hugging Face command-line tool `hf` (from the `huggingface_hub` Python package) to download files.

Always run with thinking off: `--think=false` on the command line, `"think": false` in the API. Without it, Ollama opens a "thinking" block that this model was not trained for, and the output is not what the numbers below measured.

Put the page text in `invoice.txt`. The prompt is built from the file, so the shell never interprets the invoice text: amounts such as `$45.10` stay as they are, and nothing in the text can run as a command.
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

Keep each invoice short: the instruction, the text and the answer must fit in 4,096 tokens together. Ollama may cut longer text without showing an error, and the answer can then look complete when it isn't. The results we report for this model do not cover longer invoices.

If `ollama run` can't find the model, build it on your machine from this repo (same files, same Modelfile):
```bash
hf download littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0-GGUF Littlo-Invoice-FATURA2-8B-v1.0-Q4_K_M.gguf Modelfile-8B-Q4_K_M --local-dir littlo-8b
(cd littlo-8b && ollama create littleatomlabs/littlo-invoice-fatura2-8b -f Modelfile-8B-Q4_K_M)
```
The commands above then work unchanged.

Tags: `latest` (= `q4_k_m`) and `q8_0`. The Ollama check below ran on versions 0.40.22 and 0.40.24, with the same results on both. Other versions are untested: Ollama chooses the chat template itself, and another version may choose differently.

Ollama check (Ollama 0.40.22, thinking off, the 21 dev pages of the llama.cpp pre-check, both quantisations `q4_k_m` and `q8_0`): on every page the prompt Ollama built with the chat template built into the GGUF had the token IDs llama.cpp used, and the output equalled the output for our exact prompt sent raw, through both `/api/generate` and `/api/chat`. The outputs also equalled the llama.cpp run's on every page (recorded, not required). Manifests: `runs/manifests/E25-train-s7-ollama-granite-stack-d-q4_k_m-20261217-1333.json` (Q4_K_M), `runs/manifests/E25-train-s7-ollama-granite-stack-d-q8_0-20261217-1338.json` (Q8_0). The same check on Ollama 0.40.24 gave the same template and the same output on every page, for both quantisations and both endpoints: `release/fatura2/OLLAMA-S7-RERUN-0.40.24.json`.

## Files and dev gates
| version | where | dev f1_fatura_v1 | ΔF1 vs the adapter (dev) | gate (pre-registered) | source |
|---|---|---|---|---|---|
| GGUF Q8_0 | this repo | 0.9998 | -0.0001 | E25-Q8: \|ΔF1\| ≤ 0.01, PASS | `runs/manifests/E25-train-granite-stack-d-gguf-q8_0-dev-20261216-1638.json` |
| GGUF Q4_K_M | this repo | 0.9999 | +0.0000 | E25-Q4: \|ΔF1\| ≤ 0.03, PASS | `runs/manifests/E25-train-granite-stack-d-gguf-q4_k_m-dev-20261216-1654.json` |

Dev split only (1,400 documents, 7 templates): the adapter's own dev F1 is 0.9999, and each version was scored once on dev against it with a pre-registered tolerance. The test split was not run on these versions; the test result in the model card is the adapter's.
The gated runs served each file with llama.cpp `llama-server` v1.2.0 (temperature 0.0, seed 0, 4,096-token context per slot, at most 1,024 new tokens).

| file | bytes | sha256 |
|---|---|---|
| `Littlo-Invoice-FATURA2-8B-v1.0-Q8_0.gguf` | 9,345,619,776 | `fd362a5dab314408fb1a4dddf6582800be330a8e2ce0dac4d9316b564554a9bf` |
| `Littlo-Invoice-FATURA2-8B-v1.0-Q4_K_M.gguf` | 5,347,923,776 | `7b867e18ed7b78143b875fd48a4c30da618522f80b11ba31f87f538950476f4a` |
| `Modelfile-8B-Q4_K_M` | 33,627 | `40a18e07d8d77f7998e0bea3969703bfdc4956b81614c9945c318e5bfde2ed1f` |
| `Modelfile-8B-Q8_0` | 33,615 | `f3d3834ec5e1fefed1fbef2841643efb6b3bc53ddd1dbd79dcd4cfba0acfc69a` |

The gates and the Ollama check above, on both versions, ran on these files under the working name Atomlet. Each GGUF here differs from the tested one only in its `general.name` field, with every tensor byte the same, and each Modelfile only in the name (proof, per file: `release/fatura2/RENAME-FAMILY.json` in the code repository, https://github.com/littleatomlabs/littlo).

## Licence
- **These files: Apache License 2.0** (`LICENSE`). Copyright 2026 Aravind S (Little Atom Labs) for the changes.
- **Base model:** `ibm-granite/granite-4.2-8b` is Apache-2.0; its licence text is `LICENSE-base-granite-4.2-8b.txt`, the canonical Apache-2.0 text from apache.org, because the pinned revision has no LICENSE file. Keep it with the files.
- Third-party notices, including the FATURA2 dataset (CC BY 4.0) and what we changed: `NOTICE`.

---
Using Littlo at work? Tell us: hello@littleatomlabs.com
