<!-- RESULTS-FATURA2.md: the FATURA2 results of the three Littlo adapters (E19: specialise on Qwen3.5-9B; E21/E22: swap the
base). Every number names its source in the Sources list at the end: a run manifest in runs/manifests/, a gate file in
release/fatura2/gates/, or verdict-E19-G1.json. Release names: A-v1-f = littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0,
granite-stack-d = littleatomlabs/Littlo-Invoice-FATURA2-8B-v1.0, e22-phi4-stack-d = littleatomlabs/Littlo-Invoice-FATURA2-14B-v1.0;
the internal run names are kept because the records use them. -->

# Results: owned models on open-weight bases, FATURA2 invoices

**Task.** Extract up to 20 header fields (document number, dates, amounts, tax, buyer and seller blocks, GSTIN) from the
text of FATURA2 invoices. The test set is the **7 held-out templates** (1,400 docs) of the split by layout encoded in the file names of the
dataset's own annotations; the dataset's description gives two other splits (`REPRODUCE-FATURA2.md`, section 3). No test template is seen
in training.

**Metric.** f1_fatura_v1: exact-match micro F1 over (field, value) pairs after light normalisation (`oi/eval/fatura_metrics.py`).

**Intervals.**
- The **template t-interval** (7 templates, df 6) is the interval that counts, because documents in one template share
  layout and labels.
- The template bootstrap is the bounded view. The document bootstrap ignores template correlation; it is shown only
  where noted and never decides.
- t-intervals run past 1.0 when several templates score 1.000. They are reported as computed, not clipped.

## E19-G1 verdict: **PASS**
On FATURA2's synthetic invoices from 7 templates it never trained on, our fine-tuned 9B model met the bar we
preregistered against the best frontier arm we tested (Gemini 4 Hydrogen, 3-shot): no more than 3 F1 points below it,
at no more than a tenth of its cost. The cost works out at about 1/368 of Hydrogen's at its standard list price (about 1/184 at its
batch price). Hydrogen ran at its default thinking setting, and we tried no other; the ratio of 1/368 holds for this setting only.

E19-G1 asks whether the fine-tuned A-v1-f is within 0.03 F1 of the **best** prompted frontier arm on test, at no more than
1/10 of its cost per 1k docs, on point estimates (pre-registered before any test pass). The best frontier arm on test is
Gemini 4 Hydrogen, 3-shot [r1], the higher of the two arms run on FATURA2's test split (the other is Sonnet 5.5, [r2]; its score is in the
table below).
- F1: A-v1-f 0.981 ≥ 0.935, which is Hydrogen's 0.965 − 0.03.
- Cost: A-v1-f 0.035 ≤ 1.289 USD per 1k docs, which is Hydrogen's 12.89 (standard prices) ÷ 10.
- The pass doesn't depend on Hydrogen's score: 0.981 is within 3 points of any score up to a perfect 1.0 (the bar
  would then be 1.000 - 0.03 = 0.970). We have not run Hydrogen with a prompt that states the buyer and bill_to
  labelling rule.
- The preregistered paired template t-interval, reported beside the verdict and not deciding it, is +0.016 [+0.001,
  +0.030] (5 of 7 templates higher, 2 tied, 0 lower). Outside buyer and bill_to the two systems make the same number
  of errors, so the whole difference in their test error counts is in those two fields (see the paragraph that
  follows). Printed F1 is pooled over documents; intervals and paired differences use the mean of the per-template scores, so
  they need not equal the difference of two printed scores.
- Hydrogen misses 200 amount_total values and adds 200 amount_due values, the same counts as A-v1-f. Every other
  Hydrogen error on test is in two fields: 96 buyer values missed and 84 extra, and 84 bill_to values missed and 96
  extra (A-v1-f: 2 and 2, 3 and 2). These counts are consistent with values filed under the other of the two keys.
  FATURA2 labels a block printed "Bill to" as buyer and one printed "BILL_TO" as bill_to. Hydrogen's prompt did not
  state this rule. It described buyer as "buyer block (name, address, contact as printed)" and bill_to as "bill-to
  block"; read literally, these descriptions point a "Bill to" block to bill_to, not buyer. That reading can account
  for only one direction, 192 of Hydrogen's 360 errors in these two fields (96 buyer missed, 96 bill_to added); the other 168 go the
  opposite way (84 and 84). One of its three labelled
  train examples shows "Bill to" as buyer, and none shows bill_to. The fine-tuned model learned the labels from 7,200
  train invoices.
  The same pattern was in the dev results before each frontier model's test pass. On dev, Sonnet missed 518 buyer values and added 520
  bill_to values (11 December, started 13:33 IST; its test pass started at 14:12 the same day). Hydrogen missed 165 buyer
  values and added 165 bill_to values, with 32 each the other way round, and Argon missed 178 bill_to values and added
  178 buyer values (13 December, before Hydrogen's test pass, started at 14:46). Sonnet's test pass, two days before Hydrogen's, scored 0.78 on buyer and 0.85 on
  bill_to. Our notes at the time recorded these only as low-scoring fields: none said the values were filed under the
  other key, and no record shows that a change to the prompt was raised. We had fixed one prompt and allowed no tuning
  of it on dev. The preregistration did allow a changed prompt as a new arm with its own file; we did not run one. We first
  wrote down the reading that the values sit under the other key on 23 December, ten days after Hydrogen's test pass
  [r31, r32, r33, r2].
- **Order of the test passes.** Sonnet's test pass ran on 11 December (started 14:12 IST) and A-v1-f's on 12 December
  (started 00:24 IST; its run ID, …20261211-1854, is in UTC). The test passes of granite-stack-d and olmo-stack-d ran on
  13 December, at 08:38 and 08:51 IST. The preregistration planned the Gemini arms for January and allowed the test passes
  in either order. On 13 December, with those four FATURA2 test scores on record, we moved the Gemini arms to December so
  that the verdict would come about three weeks earlier. The frontier prompt, examples, model settings, the bar and the
  selection rule stayed as frozen on 11 December. Hydrogen was then picked over Argon by the
  frozen rule, on dev scores only, and given the one Gemini test pass. With A-v1-f at 0.981, the accuracy half of the bar
  was already certain to hold, whatever Gemini scored, as said above. The cost half could not fail either: Hydrogen's
  input tokens alone cost 2.23 USD per 1,000 invoices (2,078,702 input tokens for 1,400 invoices at 1.5 USD per
  million [r1]), and a tenth of that is above A-v1-f's 0.035 USD; had Sonnet stayed the best arm, the limit would have
  been 0.593 USD (one tenth of Sonnet's 5.93 [r2]). So Hydrogen's test pass set the size of the gaps, not the verdict.
  In two released selection files, the words "with no test number seen" hold only for the seeds or arms each one
  chooses between. When `prereg/E19-g1-test-selection.yaml` was written
  (11 December), no A-v1-f seed had a test score, but Sonnet did. When `prereg/E19-frontier-gemini-test-selection.yaml`
  was written (13 December), no Gemini arm had a FATURA2 test score, but the four systems above did [r1, r2, r3, r4,
  r6].
  On 25 December, after every other FATURA2 test score here was known, one more test pass was planned, as an added
  comparison: A-v1-f's base without the adapter (after the test table). Its rule, `prereg/E44-fatura2-qwen9b-untuned.yaml`,
  was committed at 20:14 IST; a dated addition to it at 20:52 changed only where the test host gets the dataset file;
  its one test pass started at 22:57 IST (its run ID, …20261225-1727, is in UTC) [r34].
- A-v1-f's own template t-interval [0.944, 1.023] and Hydrogen's [0.931, 1.005] overlap.
- Record: `verdict-E19-G1.json` in this folder (sha256
  `06132fb835cc888d112e7daf296834d3e2b66ddf461b6327d53098f362c61199`); sources [r3, r2, r1]. The gate's rule file, with 7
  of its 234 lines marked as removed: `prereg/E19-fatura2-g1-redacted.yaml`.

Sonnet 5.5 is a comparator only. No preregistered paired comparison with Sonnet exists (a post-hoc one includes 0), so
we make no claim that A-v1-f beats Sonnet [r2, r3].

## Test (one pass per system)
| system | test F1 | template t-interval | template bootstrap | USD per 1k docs | source |
|---|---|---|---|---|---|
| **A-v1-f**: Qwen3.5-9B + LoRA (E19) | **0.981** | [0.944, 1.023] | [0.945, 1.000] | 0.035 | [r3] |
| **granite-stack-d**: granite-4.2-8b + the same recipe (E21) | **0.9739** | [0.8861, 1.0408] | — | 0.0264 | [r4] |
| **e22-phi4-stack-d**: phi-4 + the same recipe (E22) | **0.9600** | [0.9127, 1.0062] | — | 0.0424 | [r5] |
| olmo-stack-d: Olmo-3-7B-Instruct + the same recipe (E21) | 0.9331 | [0.8804, 0.9907] | — | 0.0276 | [r6] |
| Claude Sonnet 5.5, 3-shot prompt (comparator) | 0.961 | [0.915, 1.009] | [0.922, 0.991] | 5.93 standard / 2.96 batch | [r2] |
| Gemini 4 Hydrogen, 3-shot prompt (best frontier arm; E19-G1 reference) | 0.965 | [0.931, 1.005] | [0.932, 0.988] | 12.89 standard / 6.45 batch | [r1] |
| Qwen3.5-9B, not fine-tuned (A-v1-f's base), 3-shot prompt (added comparison; E44) | 0.887 | [0.794, 1.010] | — | 0.035 | [r34] |

**The same base, not fine-tuned (E44, an added comparison).** To show the same model before our fine-tuning, we also ran
Qwen3.5-9B without the adapter once on test. It got the frontier prompt, 3-shot as chosen on dev (0.900 against 0.861
for 0-shot) [r35, r36, r37]; A-v1-f gets its one-line instruction. We planned this comparison on 25 December, after
every other FATURA2 test score in this file was known; its rule, `prereg/E44-fatura2-qwen9b-untuned.yaml`, was committed
on 25 December, 20:14 IST, before its own runs (an addition after the dev runs changed only where the test host gets
the dataset file). It is no part of the preregistered bar, and we had decided to report it whatever it showed. Not
fine-tuned, it scored 0.887 [0.794, 1.010]; A-v1-f minus its base, paired over the 7 templates, is +0.082 [+0.001,
+0.163], above zero: on this test the fine-tuned model was more accurate than its own base, by about 8.2 points
averaged over the templates [r3, r34]. Part of that can come from the buyer and bill_to rule, which the frontier prompt
did not state and the training labels show (E19-G1 section above). A-v1-f and its base served batched on one L40S.
Its cost is counted the same way as A-v1-f's: the GPU's price per hour (1.861 USD) over the warm batch rate on the test invoices
(14.8 per second) [r34].

The verdict file gives A-v1-f's template bootstrap as [0.944, 1.000]. It is a second computation on the same
predictions, done for the verdict. The table's [0.945, 1.000] comes from the test pass's own scoring [r3]. Both use the
same per-document counts, function and random seed; the templates were read in a different order, which changes the
random draws.

Beyond 200 amount_total and 200 amount_due errors, the same counts as A-v1-f, Hydrogen's test errors are all in buyer
and bill_to, two fields whose labelling rule its prompt did not state; it saw 3 labelled examples, none showing
bill_to, while the fine-tuned model was trained on 7,200.

Claude Sonnet 5.5 (3-shot) scored 0.961 with the same prompt and examples as Hydrogen; its errors include 219 buyer values missed
and 217 extra bill_to values, consistent with values filed under the other of the two keys; the prompt did not state
the rule that separates them.

- **Per template:**
  - A-v1-f: Template49 0.887, the other six 0.999–1.000 [r3].
  - granite-stack-d: Template30 0.776, Template49 0.969, the other five ≥ 0.999 [r4].
  - e22-phi4-stack-d: Template30 0.904, Template49 0.890, Template50 0.925, the other four ≥ 0.997 [r5].
  - olmo-stack-d: Template23 1.0, Template10 0.999, Template3 0.959, Template50 0.950, Template30 0.914, Template11
    0.889, Template49 0.837 [r6].
  - Sonnet: Template3, 11, 30 and 50 1.000; Template10 0.943, Template23 0.913, Template49 0.879 [r2].
  - Hydrogen: Template11 and 30 1.000; Template10 0.981, Template3 0.980, Template50 0.974, Template23 0.958, Template49
    0.883 [r1].
- **One test pass each.** Each system was fixed on dev first and then used once on test, through a guarded, run-once
  path. For phi-4 there were three attempts: the first two were refused before any test row was read, and only
  one read test rows [r27].
- **Two early looks at test data.** While first exploring the data, we printed some test content twice. On 30 November
  2026, while surveying datasets, we printed part of one test document and lists of the most common values per field
  group from the test split of the dataset's copy on Hugging Face; which templates they came from is not recorded. On
  11 December 2026, between 12:17 and 12:20 IST, we printed the first 40 words and the named fields of at least one invoice of
  test Template 10, combined lists of labels and texts from files of all splits, and label forms from test Templates 3,
  10 and 11; the last of these came at or just after the moment we found the
  authors' split. Roughly 20 to 40 printed values can be tied to a test template; the combined lists may hold more; not
  counted. These were looks at the data, not test passes. No model had been trained or run on FATURA2 by then, and each
  model still had one guarded test pass.
  We drafted the first label rules while looking at all files (12:18) and then rewrote them from the training templates
  (12:21). A review the same day found four label spellings that no training document uses for the field we had
  listed them under. The records could not rule out that they came from test data, so we removed them (12:39), before
  the first training run. Every field and every remaining label rule
  has a source in the training templates. We did not check whether any test answer still carries one of the four
  spellings; the answer key is the same for every model. The rule for reporting fields by slice also used counts from the test split: how often each field
  occurs and in how many templates, not the values. The field list, the normaliser and the metric were settled after
  the looks and, on FATURA2, are the same for every model we compare; the code for the normaliser and
  the metric was committed within minutes of the second look (12:27).
  Some examples in our code comments and in one rule file come from a Template 10 invoice.
  Four rule files in this repository (E19-fatura2-g1-redacted, E19-fatura2-frontier, E21 and E22) say that test documents or test
  content are never read before the guarded test pass. For these two looks, that is not correct. We leave the files as
  they were committed.
- **Cost.**
  - The fine-tuned models' cost per 1k docs is the on-demand list price of one AWS g6e.xlarge (1× L40S, 1.861 USD/h)
    divided by the documents processed per hour, times 1,000: for A-v1-f, 1.861 USD/h ÷ (14.8 docs/s × 3,600) × 1,000 =
    0.035 (measured throughput; vLLM 0.34.0 offline batch, greedy; serving_ref_v1).
  - Sonnet's cost is measured tokens × list price (2 / 10 USD per 1M in/out tokens, read 2026-12-11).
  - Hydrogen's cost is measured tokens × list price (1.5 / 7.5 USD per 1M in/out tokens on Vertex AI, read 2026-12-13;
    thinking tokens are billed as output): 12.89 standard, 6.45 at batch prices. The cost condition also holds against
    the batch column (0.035 ≤ 0.645).
  - These are list prices, not bills. Training cost is not included.
- **Sonnet setup:** `claude-sonnet-5-5` on the Claude API, with default sampling. It was chosen on dev between 0-shot
  (0.928) and 3-shot (0.943), a near-tie [r7, r8]. 2 of its 1,400 outputs did not parse.
- **Hydrogen setup:** `gemini-4-hydrogen` on Vertex AI (location global), temperature 0 sent (Google's model page, read 24 Dec 2026, says Gemini 4 Hydrogen ignores custom sampling values and uses a fixed temperature of 1.0, so a rerun may differ),
  default thinking, no JSON mode,
  max output 16,384 tokens, 3-shot, the same prompt and shots as Sonnet. It was chosen on dev over Gemini 4 Argon, 3-shot
  (0.968 vs 0.956, a near-tie; [r9, r10]); Argon was not run on test. All 1,400 outputs parsed. Replication
  details: REPRODUCE-FATURA2.md §8.
- **Prompts:** The two sides got different prompts, as our preregistration set out: the frontier arms got
  e19_frontier_prompt_v1 (a field list with short definitions, the copy-as-printed rule, one invented example and 3
  labelled train invoices), while the fine-tuned models got fatura_prompt_v1, a one-line instruction with no field
  list and no examples. As preregistered, the arms that went to test were chosen on dev: Sonnet 3-shot over 0-shot,
  and Gemini 4 Hydrogen over Argon. Apart from these choices, no prompt or setting was tuned on dev for any frontier arm.

## E19: the recipe on Qwen3.5-9B (dev, five seeds)
The recipe was carried over from our earlier work with its settings as they were (QLoRA r32/α64, lr 1e-4, 3 epochs; tuned
in sweeps on Qwen3.5-9B), with max length 2,048, on all 7,200 train docs
(fixed in the pre-registration before training). The training settings (learning rate, LoRA rank, epochs) were chosen in earlier experiments on CORD and on DocILE, a research-use-only invoice dataset. No DocILE document, label or score is in this release, and none was used to train these weights, which were trained on FATURA2 only. The epoch count was checked again on FATURA2's dev set, and 3 was kept. On Qwen3.5-9B this LoRA has 58,195,968 trainable parameters: the MLP in all 32 layers,
attention only in the 8 full-attention layers (CPU meta-device count; `meta-peft-report.json` in this folder, sha256
`bdee70c169afbc4716929590d36cb8e5e769ccd362a6793937112c9ebae17485`).

Five seeds of the same recipe gave a mean dev F1 of 0.9677 (SD 0.0200); each seed's score is below.

| seed | dev F1 | template t | source |
|---|---|---|---|
| 42 | 0.9823 | [0.9433, 1.0205] | [r11] |
| 43 | 0.9582 | [0.9190, 1.0053] | [r12] |
| 44 (A-v1-f) | 0.9854 | [0.9501, 1.0207] | [r13] |
| 45 | 0.9753 | [0.9549, 0.9969] | [r14] |
| 46 | 0.9373 | [0.8802, 0.9977] | [r15] |
| **mean (SD)** | **0.9677 (0.0200)** | | |

Each seed's F1 on the 7 dev templates (200 documents each; from each seed's manifest [r11]–[r15], `metrics.slices`,
keys `layout:Template…`):

| dev template | s42 | s43 | s44 (A-v1-f) | s45 | s46 |
|---|---|---|---|---|---|
| Template2 | 0.8878 | 0.9011 | 0.8989 | 0.9467 | 0.8500 |
| Template4 | 1.0000 | 0.9960 | 1.0000 | 0.9676 | 0.8676 |
| Template7 | 0.9995 | 0.9280 | 0.9990 | 0.9960 | 0.9440 |
| Template12 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Template24 | 0.9872 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Template39 | 0.9988 | 1.0000 | 1.0000 | 0.9688 | 0.9956 |
| Template48 | 1.0000 | 0.9100 | 1.0000 | 0.9523 | 0.9155 |

Seed 42 was also the run that checked the epoch count; it kept the preregistered 3 epochs, so the bias is small.

- The seed range, 0.937–0.985, is as large as one run's template interval. Low seeds lose whole held-out templates.
- Template2 is low for every seed (0.850–0.947): the gold calls the seller GSTIN `gstin`, and the model emits
  `gstin_seller` with the right value (our analysis of the dev outputs).
- A-v1-f is the dev-best seed, so its dev score is optimistic. On test it scored 0.981, above the 5-seed dev mean.

## E21 and E22: does the recipe survive a new base?
For each base X, the same recipe was trained with seeds 42–44 and compared with raw X prompted 3-shot and with A (Qwen).
The pre-registered gates:
- **E21-D (dev):**
  - S1: the stack beats raw X (template-t lower bound > 0);
  - S2: the 3-seed mean is within 3 points of A's 5-seed mean;
  - S4: the pre-registered 15-slice guard against A: a slice blocks only on a demonstrated drop of more than 2 points
    (its one-sided upper bound below −0.02).
- **E21-T (test):** one pass of the dev-picked seed.
  - S2-test: F1 ≥ 0.951, which is A-v1-f − 0.03;
  - S3: ≤ 0.593 USD per 1k docs, one tenth of Sonnet's cost.

| base X | raw X 3-shot (dev) | X + recipe, 3-seed dev mean | E21-D | E21-T (test) | claim |
|---|---|---|---|---|---|
| granite-4.2-8b | 0.8738 [r16] | 0.9959; S1 +0.1165 [+0.0644, +0.1686] | **PASS** [r17] | **PASS**: 0.9739 ≥ 0.951; 0.0264 ≤ 0.593 [r18] | **holds**, with the tuned-on-A disclosure |
| phi-4 (MIT, 14B; E22) | 0.9365 [r19] | 0.9840; S1 +0.0514 [+0.0020, +0.1009] | **PASS** [r20] | **PASS**: 0.9600 ≥ 0.951; 0.0424 ≤ 0.593 [r21] | **holds**, with the disclosures below |
| Olmo-3-7B-Instruct | 0.8493 [r22] | 0.9756; S1 +0.1240 [+0.0551, +0.1930] | PASS [r23] | **FAIL**: 0.9331 < 0.951 [r24] | not shown |
| Gemma-4-12B-it | 0.9378 [r25] | 0.9652; S1 +0.0266 [−0.0268, +0.0801] | **FAIL** (S1; [r26]) | not run | not shown |

Host types for every comparison with A: every test pass of our models on g6e.xlarge; A's dev passes for seeds 42–44 on g6e.2xlarge and
for seeds 45–46 on g6e.xlarge; each new base's dev passes on g6e.2xlarge.

- **granite (the pre-registered claim):**
  > [granite]-stack-d is within 3 points of A-v1-f on test, beats raw [granite] on dev, drops no S4 slice, at ≤ 1/10 of
  > the frontier's [Sonnet 5.5's] cost.

  **Tuned-on-A disclosure:** the recipe's settings (lr 1e-4, LoRA r32/α64, 3 epochs) were chosen in sweeps on base A,
  Qwen3.5-9B (our earlier experiments E02 on CORD and E12 on DocILE), and were not re-tuned for any new base. Only the base and its LoRA target-module names changed,
  so every comparison with A may favour A. This applies to every new base, phi-4 included.

  **Adapter size:** under the same recipe and target regex, granite-stack-d has 98,959,360 trainable LoRA parameters
  (all seven projection kinds in all 40 layers) and A-v1-f has 58,195,968 (attention only in Qwen3.5-9B's 8
  full-attention layers) (CPU meta-device count; `meta-peft-report.json` in this folder, sha256
  `bdee70c169afbc4716929590d36cb8e5e769ccd362a6793937112c9ebae17485`).

  Beside it: on test, Template30 scored 0.776 (−0.224 vs A-v1-f). Against A-v1-f directly, the paired template t is
  −0.0203 [−0.1082, +0.0676], so no difference is shown either way [r18].

  **Two more granite seeds (E22-A1, dev only).** E22 added two more granite seeds (45 and 46) and a five-seed
  dev gate, E22-A1. The gate's rule was committed on 13 December, after seeds 42 to 44 had been scored on dev and after
  granite's test pass; it decides no test verdict. It ran and passed: the five-seed mean dev F1 was 0.9874 against a bar of 0.9377 (A's
  five-seed mean 0.9677 minus 0.03), on point estimates, and the slice guard blocked no slice. This is a dev statement
  only: granite is within 3 points of A's five-seed mean on dev; we do not claim it is as good as A, and the paired
  template interval against A, +0.018 [−0.016, +0.052], includes 0. One of the five seeds (s46) gave unparsable output
  on 97 of 200 Template39 dev documents (F1 0.666 there). By design the guard cannot block one seed's loss on one
  template, and five against five is a setting we have not calibrated it for. No granite test result exists beyond
  E21-T's one pass of seed 44 [r28, r29, r30]. The gate file's rule text says "3-seed mean"; the mean it reports,
  0.9874, is over the five seeds it lists.
- **phi-4 (the pre-registered claim; `prereg/E22-fatura2-swap-replication.yaml`, E22-T gate file `release/fatura2/gates/e22t-phi4.json`):**
  > the owned recipe survives a swap to [phi-4] on FATURA2: [phi-4]-stack-d is within 3 points of A-v1-f on test, beats
  > raw [phi-4] on dev, passes the S4 guard, at ≤ 1/10 of the frontier's cost.

  phi-4 was added later, when the granite and Olmo test scores were known and 1 of the first 3 bases on FATURA2 had passed. Its rules were set before its own test, and the check on single fields was revised.

  With the gate's gst line, verbatim: "gst is not guarded against whole-template losses: A itself loses every gst
  template on some seed".

  Beside it: 0.960 vs 0.981, 2.1 points below A-v1-f, with a 0.9 margin over the point line (0.951); worst
  template −0.096 (Template30; Template50 −0.075). The paired template t against A-v1-f is −0.0243 [−0.0631, +0.0145]
  (2 of 7 templates higher, 1 tied). The interval includes 0: the test can't tell them apart, but it doesn't show that
  they are equal, so we claim only "within 3 points" [r21].

  Also beside, from the gate file (`release/fatura2/gates/e22t-phi4.json`):
  - **Adapter size:** A 58,195,968, granite 98,959,360, phi-4 111,411,200 trainable LoRA parameters at r32 (CPU
    meta-device check): the adapters differ in size by base. phi-4 has fused qkv / gate_up projections, and LoRA r32 sits
    on the fused modules.
  - **gst on dev, per seed (s42, s43, s44) vs A's 5-seed range:** Template2 0.997, 1.000, 1.000 vs 0.792–1.000;
    Template48 1.000, 1.000, 1.000 vs 0.020–1.000; Template7 0.997, 0.997, 0.997 vs 0.438–0.997.
  - **Guard power,** measured at 3-vs-5 with E21 granite / B dev seeds as carriers, cells detected out of 61, first
    with the granite carrier, then with the B carrier: wrong value: whole template 58 and 58, half 58 and 58, quarter 47
    and 54; omission: whole template 58 and 58, half 48 and 54, quarter 25 and 25 (slice drops ≤ 2 points are not blocked, by design). gst 0/3 at every size and kind.
  - **P1:** P1 ignores X's own seed variance (its "every X seed" clause partly covers it).
  - **Tuned on A:** the recipe was tuned on A (lr, rank, epochs: E02/E12); only the base changes.
  - **E22-D's S2 is a point estimate;** E21's false-pass band: the lead accepted S2's false-pass band knowingly (P(pass)
    about 74% at a true mean of 0.945, 50% at 0.938, 6% at 0.920, normal model, SD 0.020). [normal model for the 3-seed mean, per-seed SD 0.020]
  - **Attempts:** three test attempts; only one read test rows [r27].
- **olmo (claim not shown, because E21-T failed):** olmo-stack-d passes the pre-registered S4 slice
  guard. On dev it loses 12.2 points on seller_name (−0.1216 in the gate's field slice; all 3 seeds lose), plus seller_site −6.8,
  seller_email −3.1 and seller_address −2.0. The guard cannot block these whole-template losses. On test its F1 is
  0.9331, 1.79 points below the S2-test line [r23, r6, r24].
- **Gemma-4-12B-it:** on dev the stack beats raw Gemma only within noise (S1 lower bound < 0), so there was no test
  pass, per the prereg [r26].
- **Summary:** on FATURA2, the claim holds for 2 of 4 bases (granite E21, phi-4 E22).

## What the E19 preregistration asked us to report, and where it is
- **Named slices.** The E19 rule file promised every named slice with its n, for A-v1-f and the best frontier arm on test
  and for every seed on dev. This page does not print those tables; the numbers are in the manifests named here:
  - A-v1-f on test: [r3], key `metrics.slices` (field types, layouts and the two field groups, each with n);
  - each seed on dev: [r11]–[r15], key `metrics.slices`;
  - Hydrogen on test: [r1], keys `metrics.slices_field` (field slices, each with n) and `metrics.per_template_f1`. Its
    two field-group slices were not computed at the time. On 23 December we summed them from those field counts:
    per-document fields 0.954 (n 8,200) and template-constant fields (seller_* and gstin*) 1.000 (n 2,600) [r1].
- **Document bootstraps** (they ignore template correlation): A-v1-f [0.979, 0.983] ([r3], `metrics.official.f1.ci95_doc`);
  Hydrogen [0.962, 0.968] ([r1], `metrics.f1.ci95_doc`).
- **Deviation, in name only:** the admission gate before A-v1-f's test pass is called E19-FINAL-ARM in its files, not
  E19-G1 as the frozen rule file calls it.

## Not claimed
- **No claim that A-v1-f beats frontier models.** E19-G1 passed: on FATURA2's 7 test templates, A-v1-f is within 0.03
  F1 of the best frontier arm we tested, at no more than 1/10 of its cost. Two prompted frontier arms were run on test, 3-shot,
  with one frontier prompt; our untuned base got the same prompt (after the test table). On dev we also tried Claude Sonnet 5.5 0-shot and Gemini 4 Argon 3-shot. A different prompt,
  another model or a newer model version could score differently, and API models can change behind a fixed ID. The
  frontier arms got a field list, definitions and 3 labelled examples; the fine-tuned models got a one-line
  instruction.
- **No paired claim against Sonnet 5.5.** No preregistered paired comparison with Sonnet exists (a post-hoc one includes
  0), so we make no claim that A-v1-f beats Sonnet.
- **No claim beyond FATURA2.** FATURA2's text is synthetic and clean, and the test has only 7 templates. These results say
  nothing about real scanned invoices.
- **No claim that the test templates were unseen by the base or frontier models.** FATURA2 is public, so the base and frontier models may have seen it in pretraining; we did not test for this. "Held out"
  here means held out of our own fine-tuning.
- **No claim that the recipe survives every base.** On FATURA2 it held for granite and phi-4 and failed for Gemma and Olmo.
- **No claim that granite-stack-d or phi-4-stack-d is as good as A-v1-f.** Both paired template intervals against
  A-v1-f include 0: the test can't tell them apart, but it doesn't show that they are equal, so the claim is only
  "within 3 points".
- **No claim that the model keeps improving.** No learning-loop result is part of this package.

Reproduction: `REPRODUCE-FATURA2.md`. Model cards: `MODEL_CARD-a-v1-f.md`, `MODEL_CARD-granite-stack-d.md`,
`MODEL_CARD-phi-4-stack-d.md`. Notices:
`NOTICE.md`.

## Sources
Records cited as [rN] in this file. Paths are in the Littlo FATURA2 code repository
(https://github.com/littleatomlabs/littlo): run manifests in
`runs/manifests/`, gate files in `release/fatura2/gates/` (see its README for how they were made public).

- [r1] Gemini 4 Hydrogen, 3-shot, test pass: `runs/manifests/E19-baselines-gemini4hydrogen-3shot-test-20261213-1446.json`
- [r2] Claude Sonnet 5.5, 3-shot, test pass: `runs/manifests/E19-baselines-claudesonnet55-3shot-test-20261211-1412.json`
- [r3] A-v1-f, test pass: `runs/manifests/E19-train-e19-a-v1-f-test-20261211-1854.json`
- [r4] granite-stack-d, test pass: `runs/manifests/E21-loop-e21-granite-stack-d-test-20261213-0308.json`
- [r5] e22-phi4-stack-d, test pass: `runs/manifests/E22-loop-e22-phi4-stack-d-test-20261213-1657.json`
- [r6] olmo-stack-d, test pass: `runs/manifests/E21-loop-e21-olmo-stack-d-test-20261213-0321.json`
- [r7] Claude Sonnet 5.5, 0-shot, dev: `runs/manifests/E19-baselines-claudesonnet55-0shot-dev-20261211-1333.json`
- [r8] Claude Sonnet 5.5, 3-shot, dev: `runs/manifests/E19-baselines-claudesonnet55-3shot-dev-20261211-1333.json`
- [r9] Gemini 4 Hydrogen, 3-shot, dev: `runs/manifests/E19-baselines-gemini4hydrogen-3shot-dev-20261213-1323.json`
- [r10] Gemini 4 Argon, 3-shot, dev: `runs/manifests/E19-baselines-gemini4argon-3shot-dev-20261213-1421.json`
- [r11] Qwen3.5-9B recipe, seed 42, dev: `runs/manifests/E19-train-e19-a-g1-s42-ep3-dev-20261211-1148.json`
- [r12] Qwen3.5-9B recipe, seed 43, dev: `runs/manifests/E19-train-e19-a-g1-s43-dev-20261211-1457.json`
- [r13] A-v1-f (Qwen3.5-9B recipe, seed 44), dev: `runs/manifests/E19-train-e19-a-g1-s44-dev-20261211-1801.json`
- [r14] Qwen3.5-9B recipe, seed 45, dev: `runs/manifests/E19-train-e19-a-g1-s45-dev-20261211-1520.json`
- [r15] Qwen3.5-9B recipe, seed 46, dev: `runs/manifests/E19-train-e19-a-g1-s46-dev-20261211-1516.json`
- [r16] raw granite-4.2-8b, 3-shot, dev: `runs/manifests/E21-loop-e21-granite-raw-3shot-dev-20261212-0753.json`
- [r17] E21-D gate, granite (verdict; computation): `release/fatura2/gates/gate-e21d-granite.json`, `release/fatura2/gates/e21d-granite.json`
- [r18] E21-T gate, granite: `release/fatura2/gates/e21t-granite.json`
- [r19] raw phi-4, 3-shot, dev: `runs/manifests/E22-loop-e22-phi4-raw-3shot-dev-20261213-0850.json`
- [r20] E22-D gate, phi-4 (verdict; computation): `release/fatura2/gates/gate-E22-D-phi4.json`, `release/fatura2/gates/E22-D-phi4.json`
- [r21] E22-T gate, phi-4: `release/fatura2/gates/e22t-phi4.json`
- [r22] raw Olmo-3-7B-Instruct, 3-shot, dev: `runs/manifests/E21-loop-e21-olmo-raw-3shot-dev-20261212-0741.json`
- [r23] E21-D gate, Olmo (verdict; computation): `release/fatura2/gates/gate-e21d-olmo.json`, `release/fatura2/gates/e21d-olmo.json`
- [r24] E21-T gate, Olmo: `release/fatura2/gates/e21t-olmo.json`
- [r25] raw Gemma-4-12B-it, 3-shot, dev: `runs/manifests/E21-loop-e21-b-raw-3shot-dev-20261212-0744.json`
- [r26] E21-D gate, Gemma-4-12B-it (verdict; computation): `release/fatura2/gates/gate-e21d-b.json`, `release/fatura2/gates/e21d-b.json`
- [r27] e22-phi4-stack-d test attempts: `release/fatura2/gates/e22t-phi4-attempts.json`
- [r28] granite seed 45, dev (E22): `runs/manifests/E22-loop-e22-granite-stack-s45-dev-20261213-1243.json`
- [r29] granite seed 46, dev (E22): `runs/manifests/E22-loop-e22-granite-stack-s46-dev-20261213-1622.json`
- [r30] E22-A1 gate, granite 5 seeds, dev: `release/fatura2/gates/E22-A1-granite.json`
- [r31] Claude Sonnet 5.5, 3-shot, dev: `runs/manifests/E19-baselines-claudesonnet55-3shot-dev-20261211-1333.json`
- [r32] Gemini 4 Hydrogen, 3-shot, dev: `runs/manifests/E19-baselines-gemini4hydrogen-3shot-dev-20261213-1323.json`
- [r33] Gemini 4 Argon, 3-shot, dev: `runs/manifests/E19-baselines-gemini4argon-3shot-dev-20261213-1421.json`
- [r34] Qwen3.5-9B, not fine-tuned, 3-shot, test pass (E44): `runs/manifests/E44-baselines-e44-qwen9b-raw-3shot-test-20261225-1727.json`
- [r35] Qwen3.5-9B, not fine-tuned, 0-shot, dev (E44): `runs/manifests/E44-baselines-e44-qwen9b-raw-0shot-dev-20261225-1455.json`
- [r36] Qwen3.5-9B, not fine-tuned, 3-shot, dev (E44): `runs/manifests/E44-baselines-e44-qwen9b-raw-3shot-dev-20261225-1504.json`
- [r37] E44 selection on dev (3-shot): `release/fatura2/gates/gate-e44-select.json`
