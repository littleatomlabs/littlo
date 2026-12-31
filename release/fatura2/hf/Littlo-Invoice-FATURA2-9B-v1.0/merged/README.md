---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
base_model_relation: merge
library_name: transformers
pipeline_tag: text-generation
tags:
  - merge
  - lora
  - document-understanding
  - information-extraction
  - invoices
  - fatura2
---

# Littlo-Invoice-FATURA2-9B-v1.0: merged bf16 weights (`merged/`)

> Paths such as `runs/manifests/…` are files in the code repository, https://github.com/littleatomlabs/littlo.

These are the base weights of `Qwen/Qwen3.5-9B` @`c202236235762e1c871ad0ccb60c8ee5ba337b9a` with the Littlo LoRA adapter `littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0` merged in.

**Text only.** The base checkpoint also holds a vision tower and a multi-token-prediction (MTP) head. The merge loads the base as a causal language model, which has neither, so these files include neither: they read text and predict one token at a time.

The model card (what it extracts, the test result, limits) is this repo's README, one folder up.

**Before you use it:** the results we report for this model cover only clean text from computer-generated invoices, not scans, OCR output or text taken from PDFs. It doesn't extract line items. Values can be wrong, so have a person or a check in place before any payment or tax step.

**What Littlo-9B does not do.** Littlo-9B is trained to answer in one fixed format: JSON with up to 20 invoice header fields, under the field names of its training data. It can be given an invoice in a new layout, and our test used 7 layouts it had not trained on. But all of them come from one computer-generated dataset, so we do not claim that it reads every kind of invoice. The results we report for Littlo-9B do not cover real or scanned invoices, other languages, other field names or line items. Do not expect it to handle these without further training and testing. Our next target is a small model for invoices from around the world.

## Dev gate
| version | where | dev f1_fatura_v1 | ΔF1 vs the adapter (dev) | gate (pre-registered) | source |
|---|---|---|---|---|---|
| merged bf16 | this folder | 0.9854 | +0.0000 | E25-M: \|ΔF1\| ≤ 0.005, PASS | `runs/manifests/E25-train-a-v1-f-merged-bf16-dev-20261216-1537.json` |

Dev split only (1,400 documents, 7 templates): the adapter's own dev F1 is 0.9854, and each version was scored once on dev against it with a pre-registered tolerance. The test split was not run on these versions; the test result in the model card is the adapter's.
The gated run served these files with vLLM 0.34.0 (temperature 0.0, 4,096-token context, at most 1,024 new tokens).

## Load
```python
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

local = snapshot_download(
    "littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0", allow_patterns=["merged/*", "LICENSE*", "NOTICE"]
)
path = local + "/merged"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype="bfloat16")
```
Load `merged/` by its local path, as above. Don't use `from_pretrained(..., subfolder="merged")`: with peft installed, transformers finds this repository's `adapter_config.json` first, looks for the weights in the base model's repository instead, and stops with an error. We have not run this loading code on this model; the numbers above come from vLLM 0.34.0.

The prompt is one user message (the instruction, a blank line, the page text), rendered with thinking off:
```python
INSTRUCTION = 'Extract the header fields of this invoice (text of the page). Output only JSON: {"fields": {field: [values]}}.'
msgs = [{"role": "user", "content": INSTRUCTION + "\n\n" + page_text}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
```
We checked with transformers 5.22.2, on this folder's tokenizer, that this call gives exactly the prompt the model was trained and scored on (text and token IDs). Without `enable_thinking=False` the template opens a thinking block this model was not trained for.

## Files (sha256 from the gated run's manifest)
| file | bytes | sha256 |
|---|---|---|
| `chat_template.jinja` | 7,756 | `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715` |
| `config.json` | 1,948 | `eb5ee713e01cc2792a241d695d22a65c03045b5b3c10620ddeb322e460ee69df` |
| `merges.txt` | 3,353,259 | `a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d` |
| `model-00001-of-00004.safetensors` | 4,942,706,120 | `6f84f07b10e30c2d548c5cee4af54c08b06877b9b7257ebcf66926d2f9d02476` |
| `model-00002-of-00004.safetensors` | 4,987,757,928 | `52cfede729ea337b2c40413d5b42d7ae050bbc077b0ce5767d25d9181b9a1055` |
| `model-00003-of-00004.safetensors` | 4,954,810,240 | `f7bc7648b8ba4b0e5198480b2ef454faba91ab1052c5a7750ae3b54a5d20bc44` |
| `model-00004-of-00004.safetensors` | 3,022,388,120 | `665d887cff877f63e888150ed721fa48ef2f3bc9d487a6cd34e6917952e81d0f` |
| `model.safetensors.index.json` | 42,052 | `e8ef36c3e0c658f657e282fb6d68609770f039ef2886b89f8ca6a1a293422408` |
| `tokenizer.json` | 12,807,982 | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| `tokenizer_config.json` | 16,710 | `316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8` |
| `vocab.json` | 6,722,759 | `ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003` |

## Licence
- **These files: Apache License 2.0** (`LICENSE`). Copyright 2026 Aravind S (Little Atom Labs) for the changes.
- **Base model:** `Qwen/Qwen3.5-9B` is Apache-2.0; its licence text is `LICENSE-base-Qwen3.5-9B.txt`, a verbatim copy from the pinned revision. Keep it with the files.
- Third-party notices, including the FATURA2 dataset (CC BY 4.0) and what we changed: `NOTICE`.

---
Using Littlo at work? Tell us: hello@littleatomlabs.com
