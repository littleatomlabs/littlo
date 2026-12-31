<!-- prereg/README.md — pre-registrations in git (added 2026-12-02). Read before any experiment from E11 on. -->
# Pre-registrations

**Rule.** Every Phase 2 experiment (E11 and later) commits its rule here, as `prereg/E<nn>-<slug>.yaml`, **before its
first dev result**: gates with thresholds, the metric and its version, the split file, the seeds, the test condition, and
**every slice by name** with the size rule. Git commit times in our private repository make the order provable; this
public copy's single commit holds the rules and the results together. Run IDs mix two clocks: `train` and `loop` IDs are
UTC, and so are E44's; the other `baselines` IDs and the Ollama checks are IST (the repository's `README.md` says more); the times written in
these files are IST where marked. Public copies of frozen files show removals as [removed: …], and cloud project, bucket and
instance names as <…> placeholders. One kind of edit has no mark: where a line named our private pre-download checking
tool, a description replaces the name ("pre-download safety check", in E21's and E22's files followed by what it
checks): 1 line in the redacted E19-G1 copy, 3 in E21's file and 2 in E22's. provenance/sources.json gives the sha256
of each shipped file's private source. For the redacted E19-G1 copy that source is our private redacted file, and the
entry also names the original rule file and its sha256, which the copy's header states too. E22's file still says
"DRAFT" and "To be frozen" in its header: it was frozen as written, in the commit that froze E22 on 13 December 2026,
before E22's first result. The private file has not changed since; this public copy differs only by the edits
described above.

In two released selection files, `E19-g1-test-selection.yaml` and `E19-frontier-gemini-test-selection.yaml`, the words
"with no test number seen" hold only for the seeds or arms each one chooses between. `release/fatura2/RESULTS-FATURA2.md`
("Order of the test passes") says which test scores were on record when each was written. The files are left as they
were frozen.

**Why.** In Phase 1 the rules lived in experiment notes outside git. One gate was first judged on document slices only,
although the pre-registration also named field-type slices, and a test pass ran before its condition was met. Nobody
could prove which version of a rule came first.

**Mechanics** (checked in our private repository by `ops/prereg_check.py`; the check compares commit times, so it
cannot run in this public copy; `TEMPLATE.yaml` is not included):
- Each file must have the keys in `TEMPLATE.yaml`, and `slices` must name each slice (no "all slices"). One released
  file doesn't follow the template: `E44-fatura2-qwen9b-untuned.yaml` was written in its own form and lacks some of
  these keys, so the check reports it. Its rule was committed before its first run all the same.
- A manifest `runs/manifests/E<nn>-*.json` with nn ≥ 11 must have a matching `prereg/E<nn>-*.yaml`, committed in an
  **earlier** commit than the first commit that added any of that experiment's manifests.
- Changing a committed pre-registration after results exist is not done. Write `E<nn>-<slug>-v2.yaml` with a `supersedes:`
  line and a `reason:` line, and record why. Results are then reported under both versions. One file has a dated
  addition instead: `E44-fatura2-qwen9b-untuned.yaml`. Its rule was committed before any E44 run. The addition at its
  end (`amendment_2026_12_25`) was written after both dev runs and before the test pass, and it changes only where
  the hosts get the dataset file.
- The test guard (`ops/test_guard.py`) refuses a test pass unless the `--prereg` file is committed and unmodified.

## Gate verdict file (read by the test guard) — `gate_verdict_v1`
The agent that judges a gate writes a JSON file with the experiment's records (the guard's `--gate`):
```json
{"schema": "gate_verdict_v1", "experiment": "E12", "gate": "P2-G2", "model": "a-v2-d-s42",
 "verdict": "pass", "rule": "prereg/E13-loop.yaml#gates.P2-G2", "evidence": ["<results row>", "<gate file>"]}
```
`model` is the exact model key used in the test run and in the results-ledger row. `verdict` is `pass` or `fail`.

## Reviewer recheck line (read by the test guard)
The reviewer's recheck file (the guard's `--recheck`) must contain, on its own line:
```
RECHECK <gate> <model-key> PASS
```
for example `RECHECK P2-G2 a-v2-d-s42 PASS`. Without that line the guard refuses, so a second agent has always checked
the test condition before any test run.
