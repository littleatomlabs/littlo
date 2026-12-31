<!-- CHANGELOG.md for the Littlo FATURA2 code repository (Keep a Changelog style, https://keepachangelog.com/en/1.1.0/).
It sits at the repository root. Every number below is
from a run manifest in runs/manifests/ (named beside it), restated from the model cards and RESULTS-FATURA2.md. -->

# Changelog

## [1.0.0] — 2027-01-05
First public release.

### Added
- **Three LoRA adapters** for invoice header extraction on FATURA2 (text of the page in, JSON with up to 20 header
  fields out), Apache-2.0 weights:
  - `littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0` on `Qwen/Qwen3.5-9B`: test f1_fatura_v1 0.981
    (`runs/manifests/E19-train-e19-a-v1-f-test-20261211-1854.json`);
  - `littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0` on `ibm-granite/granite-4.2-8b`: test 0.9739
    (`runs/manifests/E21-loop-e21-granite-stack-d-test-20261213-0308.json`);
  - `littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0` on `microsoft/phi-4`: test 0.9600
    (`runs/manifests/E22-loop-e22-phi4-stack-d-test-20261213-1657.json`).
  - Test: the 7 held-out templates (1,400 documents) of the split by layout encoded in the annotation file names, read
    once per model.
- **Merged bf16 weights** (`merged/` in each adapter repo) and **GGUF Q8_0 and Q4_K_M** files
  (`littleatomlabs/Littlo-Invoice-FATURA2-<size>-v1.0-GGUF`), each within its pre-registered dev tolerance of its
  adapter (`prereg/E25-fatura2-release-build.yaml`; nine dev-check manifests,
  `runs/manifests/E25-train-*-dev-*.json`, and twelve Ollama checks, `runs/manifests/E25-train-s7-ollama-*.json`).
- **Ollama models** `littleatomlabs/littlo-invoice-fatura2-9b`, `-8b` and `-14b` (tags `latest` = `q4_k_m`, and `q8_0`),
  with Modelfiles in `release/fatura2/ollama/`. Run them with `--think=false`.
- **Code** (Apache-2.0): data preparation, training, evaluation (`oi/eval/fatura_metrics.py`), the release build
  (`oi/e25/`), configs, pre-registrations and run manifests. Steps to reproduce: `release/fatura2/REPRODUCE-FATURA2.md`.
- **An added comparison** (E44, 25 December 2026): `Qwen/Qwen3.5-9B` without an adapter, prompted like the frontier
  arms, one test pass (`prereg/E44-fatura2-qwen9b-untuned.yaml`,
  `runs/manifests/E44-baselines-e44-qwen9b-raw-3shot-test-20261225-1727.json`); results in `release/fatura2/RESULTS-FATURA2.md`.

### Known limits
- One synthetic, clean dataset (no OCR noise) and only 7 test templates; text only, no page images.
- Merged and GGUF versions were checked on dev only; the test results are the adapters'.
- Ollama: tested with versions 0.40.22 and 0.40.24 only, and only with thinking off.
- Read the "Limits" section of each model card before use.
