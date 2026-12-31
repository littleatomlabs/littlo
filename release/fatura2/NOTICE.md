# Notices — Littlo FATURA2 adapters (Little Atom Labs)

This package has three LoRA adapters and the merged and GGUF files made from them. The adapter files hold trained
low-rank weight deltas only, with no base-model weights. The merged and GGUF files hold modified base-model weights:
the base weights with an adapter merged in (see (b) below); in the 14B model's merged and GGUF files, Microsoft's part
stays under the MIT License. The adapters:
- `littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0` (internal name **A-v1-f**), base **Qwen/Qwen3.5-9B**.
- `littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0` (internal name **granite-stack-d**), base **ibm-granite/granite-4.2-8b**.
- `littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0` (internal name **e22-phi4-stack-d**), base **microsoft/phi-4**.

**Licence: Apache License 2.0, for the code, the adapter weights and our changes in the merged and GGUF files.** The full text is in `LICENSE`, next to this
file: the stock text from https://www.apache.org/licenses/LICENSE-2.0.txt, sha256
`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`. The same `LICENSE` is in the code repository and in
each Hugging Face model repo. Copyright 2026 Aravind S (Little Atom Labs). The bases' licences (Apache-2.0 and MIT) and FATURA2's
(CC BY 4.0) allow this, provided the notices below are kept.

## Apache-2.0 §4, how this release meets it
- **(a) a copy of the licence:** `LICENSE` (Apache-2.0) in the code export and in every model repo. The base licence
  copies ship beside it: `LICENSE-base-Qwen3.5-9B.txt`, `LICENSE-base-granite-4.2-8b.txt` and `LICENSE-base-phi-4.txt`.
- **(b) modified files say so:** the adapter files are new weights trained on top of a base and hold none of its weights;
  each card and this file state the change ("Our change" below). The merged weights (`merged/` in each adapter repo) and the
  `-GGUF` repos are modified copies of the base weights: their READMEs say so ("These are the base weights of … with
  the Littlo LoRA adapter … merged in").
- **(c) the bases' notices are kept:** Qwen's "Copyright 2026 Alibaba Cloud" (in its licence copy and below); granite
  states no copyright line; phi-4's "Copyright (c) Microsoft Corporation." and MIT permission notice (its licence copy).
- **(d) NOTICE files:** none of the three bases ships a NOTICE file at its pinned revision (checked below), so there is
  none to carry over. This file is our NOTICE.

## Base model 1: Qwen/Qwen3.5-9B (Apache License 2.0), used by A-v1-f
- Revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
- Licence: Apache License, Version 2.0. Copyright 2026 Alibaba Cloud.
- The full text is `LICENSE-base-Qwen3.5-9B.txt` in this folder (sha256
  `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a`). It is a byte-for-byte copy of the LICENSE file
  at the pinned revision, fetched 2026-12-05 for the E18 package; same revision, same bytes.
- The base repository has no NOTICE file at this revision.
- **Our change:** a LoRA adapter trained on FATURA2 (see the model card).

## Base model 2: ibm-granite/granite-4.2-8b (Apache License 2.0), used by granite-stack-d
- Revision `a7042144125ce5ae64f89610e8289647fc000b9a`.
- Licence: Apache License, Version 2.0. The model card at the pinned revision declares `license: apache-2.0` in its
  metadata and links to https://www.apache.org/licenses/LICENSE-2.0. That README.md was fetched read-only on
  2026-12-13 07:46 UTC from https://huggingface.co/ibm-granite/granite-4.2-8b/raw/a7042144125ce5ae64f89610e8289647fc000b9a/README.md
  (sha256 `01396b1a8596586986fea22cfaa86d0255d19113d71fe09e0b69cc2bfa4307da`).
- **The repository has no LICENSE file and no NOTICE file at this revision.** The file list from the Hugging Face tree
  API for `a7042144` (fetched the same minute) has neither, and `raw/<rev>/LICENSE` returns 404. The README has no
  copyright line.
- Since the base ships no licence file, `LICENSE-base-granite-4.2-8b.txt` in this folder is the canonical Apache-2.0
  text the card links to, fetched read-only on 2026-12-13 07:46 UTC from https://www.apache.org/licenses/LICENSE-2.0.txt
  (sha256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`, 11,358 bytes).
  - Its terms match `LICENSE-base-Qwen3.5-9B.txt` word for word (whitespace normalised, up to "END OF TERMS AND
    CONDITIONS").
  - No IBM copyright line is added, because the base repository states none in the files we read.
- **Our change:** a LoRA adapter trained on FATURA2 (see the model card).

## Base model 3: microsoft/phi-4 (MIT License), used by e22-phi4-stack-d
- Revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`.
- Licence: MIT. "Copyright (c) Microsoft Corporation."
- The full text is `LICENSE-base-phi-4.txt` in this folder: a byte-for-byte copy of the LICENSE file at the pinned
  revision, fetched read-only on 2026-12-16 08:18 UTC from
  https://huggingface.co/microsoft/phi-4/raw/2db69c1c3e91a05d2c64a3185acfbaf36f744e25/LICENSE (1,105 bytes, CRLF line
  ends kept, sha256 `c49419617a6070bcb197cfe272f7007fdec3e790dbb529cb995473bd69c0bd51`).
- The repository has no NOTICE file at this revision: the Hugging Face tree API for `2db69c1c` (fetched the same
  minute) lists LICENSE, README.md, CODE_OF_CONDUCT.md, SECURITY.md, data_summary_card.md and the model and tokenizer
  files, and no NOTICE. Its card metadata declares `license: mit`.
- MIT requires the copyright and permission notice in all copies or substantial portions; `LICENSE-base-phi-4.txt` ships
  in both 14B repos and in the code export.
- **Our change:** a LoRA adapter trained on FATURA2 (see the model card).

## Trademarks
Apache-2.0 §6 grants no trademark rights, and the MIT licence grants none either. "Qwen", "Granite" and "Phi" are used
only to name the base models. Nothing here suggests that Alibaba Cloud, IBM, Microsoft or the FATURA2 authors endorse
this work. Littlo and Little Atom Labs are not
affiliated with them. The repo IDs carry no base-model name. Each card names its base in its first line, in
its `base_model` metadata and in factual references in the text.

## Training data: FATURA2 (CC BY 4.0)
- **Source:** the official FATURA2 release, Zenodo record 10371464 (`FATURA2.zip`, 690,717,658 bytes). The Hugging Face
  copy `mathieu1256/FATURA2-invoices` at revision `bcbb2fbb3c4701b87f5659ecbfbc55ad695aac21` carries the same licence.
  Paper: arXiv:2311.11856.
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/legalcode.en. Checked on the HF card and the Zenodo API, 2026-11-30 and
  2026-12-11.
- **Attribution:** the adapters were trained on the FATURA dataset (FATURA2 release) by **Mahmoud Limam, Marwa Dhiaf
  and Yousri Kessentini**, Zenodo, 2023, doi:10.5281/zenodo.10371464, licensed CC BY 4.0. The citations are under
  "Citation" below.
- **Changes made:** we did not use the images. We built text inputs from the annotation word stream (blocks rendered as
  visual rows) and targets of 20 fields, with printed labels stripped by fixed rules made from the train templates
  (`oi/data/fatura.py`). The adapters are trained on that transformed text.
- **Not included:** no FATURA2 files, documents, predictions or example outputs. Use the authors' release.
- **The paper is licensed separately** (CC BY-NC-SA 4.0 on arXiv). It covers the paper text, not the data, so no paper
  text or figures are reused here.
- **Layouts.** The paper says the layouts were built from real invoice images. Our models read only the
  generated text, never images or logos. No text we read settles whether those layouts carry rights that reach a
  text-only model.

## Frontier arms
The RESULTS file quotes Gemini 4 Hydrogen (Google, Vertex AI) as the best prompted frontier arm and Claude Sonnet 5.5
(Anthropic, Claude API) as a prompted comparator. None of their outputs were used to train any adapter: frontier
models are baselines only. Google's Service Terms (General Service Terms §7) allow publishing benchmark results with the information
needed to replicate them; REPRODUCE-FATURA2.md §8 gives it. We found no benchmarking or publication clause in Anthropic's
commercial terms (effective 17 Jun 2025) or its AUP (effective 12 Nov 2026).

## Citation (FATURA2)
Fetched read-only on 2026-12-13 07:46 UTC. The entries are verbatim except for whitespace.
- Dataset, from https://zenodo.org/records/10371464/export/bibtex (sha256
  `0517e6c5dc1d525815b5ac522f6ef8c3336fcd9ddf2911e71469c58beb68f7a6`). The record API https://zenodo.org/api/records/10371464
  (sha256 `6946752a32d5ade826dc49b895df1d233ed06e6ba8d8211006c8dd9a78825a41`) gives the same three creators,
  publication date 2023-12-13 and licence cc-by-4.0:
```bibtex
@dataset{limam_2023_10371464,
  author    = {Limam, Mahmoud and Dhiaf, Marwa and Kessentini, Yousri},
  title     = {FATURA Dataset},
  month     = dec,
  year      = 2023,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.10371464},
  url       = {https://doi.org/10.5281/zenodo.10371464},
}
```
- Paper, from https://arxiv.org/bibtex/2311.11856 (sha256 `2a80232c6a66f7c46f943227f85d0ef48d3f0568c8df84adbe3d46721c9bb832`):
```bibtex
@misc{limam2023faturamultilayoutinvoiceimage,
  title         = {FATURA: A Multi-Layout Invoice Image Dataset for Document Analysis and Understanding},
  author        = {Mahmoud Limam and Marwa Dhiaf and Yousri Kessentini},
  year          = {2023},
  eprint        = {2311.11856},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2311.11856},
}
```

## Ollama Modelfiles

The Ollama Modelfiles carry an earlier text of this notice in their licence block. Where the two differ, this file
applies.
