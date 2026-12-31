<!-- README.md for the Littlo FATURA2 code repository. LICENSE is the stock Apache-2.0 text from
https://www.apache.org/licenses/LICENSE-2.0.txt (fetched 2026-12-14 13:52 UTC, 11,358 bytes, sha256
cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30, unmodified). Each Hugging Face model repo carries the same
LICENSE and the notices in release/fatura2/NOTICE.md. -->

# Littlo FATURA2: code and results

Code, configs, pre-registrations and run manifests behind the Littlo invoice adapters on the FATURA2 dataset: LoRA
adapters that turn the text of an invoice into JSON with up to 20 header fields.

On FATURA2's synthetic invoices from 7 templates it never trained on, our fine-tuned 9B model met the bar we preregistered
against the best frontier arm we tested (Gemini 4 Hydrogen, 3-shot): no more than 3 F1 points below it, at no more than a
tenth of its cost. The cost works out at about 1/368 of Hydrogen's at its standard list price (about 1/184 at its
batch price). Hydrogen ran at its default thinking setting, and we tried no other; the ratio of 1/368 holds for this setting only. Our cost assumes a GPU that is busy the whole time, working in batches. A GPU that waits between jobs costs more per invoice. Scores, intervals and the
error breakdown: `release/fatura2/RESULTS-FATURA2.md`.

The results we report for these models cover only clean text from computer-generated invoices, not scans, OCR output or text taken from PDFs.

- **Results:** `release/fatura2/RESULTS-FATURA2.md`.
- **Reproduce:** `release/fatura2/REPRODUCE-FATURA2.md`, from a clean clone (dev runs and scoring; the test pass is guarded, as its section 6 explains).
- **Model cards:** `release/fatura2/MODEL_CARD-*.md`.

Records here (manifests, gate files, the E19 verdict) sometimes name files that stay private: pre-registrations that
also cover work outside this release, internal decision records (ADR-…), experiment folders. Every number they support
is restated in the results and cards, with the public record it comes from. Run IDs, S3 prefixes and instance tags
carry a short worker label (`train`, `loop`, `baselines`, `infra` …): it names the job stream that produced the record.
A run ID ends in the start time on the clock of the machine that ran it (`oi/eval/manifest.py`): the `train` and `loop`
runs, on cloud GPU hosts, are in UTC, and so are those of the untuned base's run (`E44-baselines-*`); the other
`baselines` runs (the frontier arms) and the Ollama checks (`E25-train-s7-ollama-*`) are in IST
(UTC+5:30). So `E19-train-e19-a-g1-s42-ep1-dev-20261211-1142` started at 17:12 IST, after the 13:05 IST freeze of its
rule file.
Littlo was called Atomlet before release, so run manifests and gate records written before the rename still
use the old name; we leave those records as they were written.
The frozen pre-registrations also use internal terms from our workflow: "the lead" is the project's owner, who approves
runs and spending. They also name other internal roles and point to our internal review records, which are not
released. We leave those files as they were frozen.

## Which model to pick
| model | test F1 (adapter, vLLM) | template t-interval | adapter file | merged/ (bf16) | GGUF Q4_K_M (`latest`) | GGUF Q8_0 |
|---|---|---|---|---|---|---|
| 9B (Qwen3.5-9B) | 0.981 | [0.944, 1.023] | 0.23 GB | 17.9 GB | 5.7 GB | 9.5 GB |
| 8B (granite-4.2-8b) | 0.974 | [0.886, 1.041] | 0.40 GB | 17.6 GB | 5.3 GB | 9.3 GB |
| 14B (phi-4) | 0.960 | [0.913, 1.006] | 0.45 GB | 29.3 GB | 9.1 GB | 15.6 GB |

GB = 10^9 bytes. The test F1 is each adapter's, served in vLLM; the merged and GGUF versions were checked on dev only
(each model card lists their figures). Compared template by template, the 8B's and the 14B's differences from the 9B
have intervals that include 0: the test can't tell them apart, but it doesn't show that they are equal. We did not
measure memory use.

## Run a model with Ollama
You need Ollama, `jq` for the API call, and the Hugging Face command-line tool `hf` (from the `huggingface_hub` Python package) to download files.

The test scores are for the adapters served in vLLM, not for the Ollama builds. `latest` is the Q4_K_M GGUF, which we
checked on dev only (for the 9B: dev F1 0.9832, against the adapter's 0.9854). Each model card lists the figures for its
own versions.

Always run with thinking off: `--think=false` on the command line, `"think": false` in the API. Without it, Ollama
opens a "thinking" block for the 9B and 8B models, which they were not trained for, and the output is not what the
results measured. (It renders the 14B with our own template, which has none; we tested all three with thinking off.) The 14B Modelfiles'
header comment repeats the 9B and 8B wording about a thinking block in the GGUF's template; phi-4's has none. We left
the comment as it is, because editing it would change the published Modelfiles.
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
longer text without showing an error, and the answer can then look complete when it isn't. The results we report for these
models do not cover longer invoices.

If `ollama run` can't find the model, build it on your machine from the GGUF repo (same files, same Modelfile):
```bash
hf download littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0-GGUF Littlo-Invoice-FATURA2-9B-v1.0-Q4_K_M.gguf Modelfile-9B-Q4_K_M --local-dir littlo-9b
(cd littlo-9b && ollama create littleatomlabs/littlo-invoice-fatura2-9b -f Modelfile-9B-Q4_K_M)
```
The commands above then work unchanged.

The other models are `littleatomlabs/littlo-invoice-fatura2-8b` and `littleatomlabs/littlo-invoice-fatura2-14b`; each
has the tags `latest` (= `q4_k_m`) and `q8_0`. If one isn't on Ollama yet, build it from its GGUF repo as shown above
for the 9B. Our Ollama check ran on
our laptop, on versions 0.40.22 and 0.40.24, with the same results on both. On the two cloud machines we tried
(g6e.xlarge, c7i.4xlarge), the 14B `q8_0` file (15.6 GB) did not load within Ollama 0.40.24's default 5-minute load
limit; for the 14B we suggest starting with `latest` (= `q4_k_m`). Other versions are untested: Ollama chooses the chat
template itself, and another version may choose differently. Their Modelfiles are in
`release/fatura2/ollama/`.

## Support
This is a research release. We don't promise support or fixes. To report an error or a security problem, write to
hello@littleatomlabs.com. The models run on your own machine or cloud, and we receive none of the text you give them.

## Licences
Code and weights are open source. Our part is under the Apache License 2.0.
- **Code (this repository): Apache License 2.0.** See `LICENSE` and `NOTICE`.
- **Model weights: Apache License 2.0 for our part, published separately on Hugging Face** (not in this repository):
  - `littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0` (LoRA adapter for Qwen/Qwen3.5-9B);
  - `littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0` (LoRA adapter for ibm-granite/granite-4.2-8b);
  - `littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0` (LoRA adapter for microsoft/phi-4). In the 14B model's merged and GGUF
    files, our changes are under Apache-2.0 and Microsoft's part stays under the MIT License.
- **Data: not included.** FATURA2 is by Limam, Dhiaf and Kessentini (Zenodo, doi:10.5281/zenodo.10371464) under CC BY 4.0.
  Download it from the authors' release. This repository holds only the split file and document identifiers; see `NOTICE`.
- **Base models:** used under their own licences (Apache-2.0 for Qwen3.5-9B and granite-4.2-8b, MIT for phi-4); see
  `release/fatura2/NOTICE.md`. No base weights are included.

Using Littlo at work? Tell us: hello@littleatomlabs.com
