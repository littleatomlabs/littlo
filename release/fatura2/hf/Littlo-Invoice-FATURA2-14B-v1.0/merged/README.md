---
license: apache-2.0
base_model: microsoft/phi-4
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

# Littlo-Invoice-FATURA2-14B-v1.0: merged bf16 weights (`merged/`)

> Paths such as `runs/manifests/…` are files in the code repository, https://github.com/littleatomlabs/littlo.

These are the base weights of `microsoft/phi-4` @`2db69c1c3e91a05d2c64a3185acfbaf36f744e25` with the Littlo LoRA adapter `littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0` merged in.

The model card (what it extracts, the test result, limits) is this repo's README, one folder up.

**Before you use it:** the results we report for this model cover only clean text from computer-generated invoices, not scans, OCR output or text taken from PDFs. It doesn't extract line items. Values can be wrong, so have a person or a check in place before any payment or tax step.

## Dev gate
| version | where | dev f1_fatura_v1 | ΔF1 vs the adapter (dev) | gate (pre-registered) | source |
|---|---|---|---|---|---|
| merged bf16 | this folder | 0.9838 | -0.0003 | E25-M: \|ΔF1\| ≤ 0.005, PASS | `runs/manifests/E25-train-e22-phi4-stack-d-merged-bf16-dev-20261217-0250.json` |

Dev split only (1,400 documents, 7 templates): the adapter's own dev F1 is 0.9840, and each version was scored once on dev against it with a pre-registered tolerance. The test split was not run on these versions; the test result in the model card is the adapter's.
The gated run served these files with vLLM 0.34.0 (temperature 0.0, 4,096-token context, at most 1,024 new tokens).

## Load
```python
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

local = snapshot_download(
    "littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0", allow_patterns=["merged/*", "LICENSE*", "NOTICE"]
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
We checked with transformers 5.22.2, on this folder's tokenizer, that this call gives exactly the prompt the model was trained and scored on (text and token IDs).

## Files (sha256 from the gated run's manifest)
| file | bytes | sha256 |
|---|---|---|
| `added_tokens.json` | 2,495 | `e2c8dff553db16508eb2bbaf1de51c13256727ddde88b5c65e1e75c224e277f0` |
| `config.json` | 825 | `9c7e9cc9c8d119b8f200395cfcfee04b44d22aa4f561ebbf5be94a9785ab56dd` |
| `generation_config.json` | 184 | `6acf48d95f0a1deb97acf54d946636243e299bf315b068efd719708ceea5741d` |
| `merges.txt` | 916,646 | `b6fe424e334903f7fb84d3a106d9730455f4744b9fe3c21ee136d97a00e72502` |
| `model-00001-of-00007.safetensors` | 4,965,102,784 | `926de1ef27ebe3b12d457e766af8a618b84ea4de1f61403d72d71ef67fde14ce` |
| `model-00002-of-00007.safetensors` | 4,771,169,080 | `d28637a3e8c7ce28a98350258320cdaff318ae2950dd6f967cabf1534eca91b1` |
| `model-00003-of-00007.safetensors` | 4,771,169,128 | `196685dc9a37c95436543e5dea39e5c5c317b8144197cf4b54e305ddf2f702f4` |
| `model-00004-of-00007.safetensors` | 4,771,169,128 | `4305ac08b409922c698af1f0884e215431ce4228b55015417620c6fc23366d52` |
| `model-00005-of-00007.safetensors` | 4,771,169,128 | `c2acbc9318b787662a0f7b53015c8a96be769c5ff440bbb4a26de5803a5440fb` |
| `model-00006-of-00007.safetensors` | 4,771,169,128 | `7d38aef5b245d7106947075642be51a899623d3763d512178be826d41d2a8f53` |
| `model-00007-of-00007.safetensors` | 498,094,672 | `821944358b0b7d639ccdd935175fb66a26a784247d34a6a93d686b207b1f2216` |
| `model.safetensors.index.json` | 20,401 | `4dcec47b5275aba57b0f0d51ae2666510ce28aa4f7384aaadd9d15a3f1d119fd` |
| `special_tokens_map.json` | 95 | `b0e1617caf68ebcd6af7426d6afdbe62a3fb8fbe56ea84782a88fc8cbd464b1d` |
| `tokenizer.json` | 4,253,055 | `9f38d05d9d25756bb2f181ab5a0cebcd59e638df10336fc7ed1010f7296d0298` |
| `tokenizer_config.json` | 17,737 | `2b707658c7c2b41580155a45503d7d3b42dc2f530bef678f67a39bf5d10b0510` |
| `vocab.json` | 1,612,637 | `741943243bd0035a8082ef0ccc09ef62e7ce7ec2f2f053aeedd808dba1c2ffc5` |

## Licence
- **Our changes in these files: Apache License 2.0** (`LICENSE`). Copyright 2026 Aravind S (Little Atom Labs). The files also contain Microsoft's phi-4 weights, which our adapter changed, and its tokenizer. Microsoft's part stays under the MIT License.
- **Base model:** `microsoft/phi-4` is MIT; its licence text is `LICENSE-base-phi-4.txt`, a verbatim copy from the pinned revision. Keep it with the files.
- Third-party notices, including the FATURA2 dataset (CC BY 4.0) and what we changed: `NOTICE`.

---
Using Littlo at work? Tell us: hello@littleatomlabs.com
