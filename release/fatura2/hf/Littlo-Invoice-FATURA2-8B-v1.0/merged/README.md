---
license: apache-2.0
base_model: ibm-granite/granite-4.2-8b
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

# Littlo-Invoice-FATURA2-8B-v1.0: merged bf16 weights (`merged/`)

> Paths such as `runs/manifests/…` are files in the code repository, https://github.com/littleatomlabs/littlo.

These are the base weights of `ibm-granite/granite-4.2-8b` @`a7042144125ce5ae64f89610e8289647fc000b9a` with the Littlo LoRA adapter `littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0` merged in.

The model card (what it extracts, the test result, limits) is this repo's README, one folder up.

**Before you use it:** the results we report for this model cover only clean text from computer-generated invoices, not scans, OCR output or text taken from PDFs. It doesn't extract line items. Values can be wrong, so have a person or a check in place before any payment or tax step.

## Dev gate
| version | where | dev f1_fatura_v1 | ΔF1 vs the adapter (dev) | gate (pre-registered) | source |
|---|---|---|---|---|---|
| merged bf16 | this folder | 0.9998 | -0.0002 | E25-M: \|ΔF1\| ≤ 0.005, PASS | `runs/manifests/E25-train-granite-stack-d-merged-bf16-dev-20261216-1629.json` |

Dev split only (1,400 documents, 7 templates): the adapter's own dev F1 is 0.9999, and each version was scored once on dev against it with a pre-registered tolerance. The test split was not run on these versions; the test result in the model card is the adapter's.
The gated run served these files with vLLM 0.34.0 (temperature 0.0, 4,096-token context, at most 1,024 new tokens).

## Load
```python
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

local = snapshot_download(
    "littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0", allow_patterns=["merged/*", "LICENSE*", "NOTICE"]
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
| `chat_template.jinja` | 9,013 | `f0ba43f79b3cabca5e5a7584c77aec92f49feae45cdf7779c87d9fc54cd90258` |
| `config.json` | 828 | `2ca1ee89c82d829f232fe8acfa9b7262b01bef568be544b8d8716213c174e9c5` |
| `generation_config.json` | 207 | `1b9baf0a7959d31d7fb58ff6b506c27d09a73d395cadccc7e6dd1d4b7e43fd9d` |
| `merges.txt` | 916,646 | `b6fe424e334903f7fb84d3a106d9730455f4744b9fe3c21ee136d97a00e72502` |
| `model-00001-of-00004.safetensors` | 4,936,843,864 | `ad22a6e6abc3f214fff324eab641df9b9cf60ad3b38d67c1e2f11eb05f03c967` |
| `model-00002-of-00004.safetensors` | 4,999,828,216 | `28ec34c6171836850cfdc3513ee553db424810a7b9c218b8940be84c4f76531e` |
| `model-00003-of-00004.safetensors` | 4,962,079,608 | `163d41d41c9bb0a980e2e21c0a254aeae1193abdcebff8e6e7441632afa9083b` |
| `model-00004-of-00004.safetensors` | 2,684,476,464 | `bff32ebd3e5e802aa2be6d1052abeff8379c51e35be51ab3afe651398d97a062` |
| `model.safetensors.index.json` | 29,930 | `a44069a16bf444d96a5c1e952c7d436f928c68dc0351ba345c1118740f47a300` |
| `special_tokens_map.json` | 563 | `e9435fefd6d838fd9fcbbc44b97a8e3ff322be7f6dfb7e4fd2468586574bb52b` |
| `tokenizer.json` | 7,153,414 | `883975314d58743726347caaf2c32ac89afd5ad57222cffbc4f052f2ab27b2d7` |
| `tokenizer_config.json` | 17,677 | `2007f26df166ed10a2d6fa881c1c8f3cdd151e451469f59b274897f14449835f` |
| `vocab.json` | 1,612,694 | `a1be0c1e0a89b5bacda6af6f8b63df09668cb8d1f656229ee9123140c9507810` |

## Licence
- **These files: Apache License 2.0** (`LICENSE`). Copyright 2026 Aravind S (Little Atom Labs) for the changes.
- **Base model:** `ibm-granite/granite-4.2-8b` is Apache-2.0; its licence text is `LICENSE-base-granite-4.2-8b.txt`, the canonical Apache-2.0 text from apache.org, because the pinned revision has no LICENSE file. Keep it with the files.
- Third-party notices, including the FATURA2 dataset (CC BY 4.0) and what we changed: `NOTICE`.

---
Using Littlo at work? Tell us: hello@littleatomlabs.com
