# The analogy training corpus (version 2)

This is the corpus that AEH conditions D and E1 are to train on. It is corpus version 1 with every example assessed by an AI judge, the examples that were not accepted taken out, and further examples from the same four sources put in their place after the same assessment.

- Built on 2026-12-04 by `scripts/build_training_corpus_v2.py` from `config/training_corpus_v2.toml`.
- 10,456 examples: 9,456 for training and 1,000 for validation. 9,728 distinct underlying analogies.
- Four sources, as in version 1: StoryAnalogy, AnalogyKB, E-KAR (training file) and ProPara-Logy.
- **AI-vetted, not human-validated.** Every example was accepted by one AI judge under one written set of criteria. No person checked the judgments. It is not a gold standard.
- Two judging models are represented. Each example names its own judge.
- Corpus version 1 is unchanged: its script, configuration and released files are as they were (`docs/training_corpus.md`).

## 1. How it differs from version 1

| | Version 1 | Version 2 |
|---|---|---|
| Examples | 9,199 (8,281 + 918) | 10,456 (9,456 + 1,000) |
| Selection | Rules only | The same rules, then an AI judge's acceptance |
| Version 1 examples kept | | 6,876 of 9,199 |
| Version 1 examples not kept | | 2,323 (AnalogyKB 506, E-KAR 358, StoryAnalogy 1,097, ProPara-Logy 362) |
| Examples that version 1 did not have | | 3,580 |
| Record of the assessment in each example | none | `vetting`: judge, configuration, prompt, time, audit |

Everything else is as in version 1: the task wordings, the way answers and wrong choices are obtained, the exclusion of evaluation material, the partition groups and the length limits. `docs/training_corpus.md` describes them and is not repeated here.

## 2. How to build it

```bash
python scripts/build_training_corpus_v2.py config/training_corpus_v2.toml release
```

It takes about a minute and a half. It needs what version 1 needs (the retained source files, the evaluation-item manifest, the tokenizer file) and the record of the assessment in `docs/training_corpus/v2/` (`vetting_candidates.tsv`, `vetting_judgments.jsonl`).

The builder:

1. Makes version 1's examples again with version 1's configuration and stops unless they are the released version 1 files, byte for byte.
2. Makes every further candidate again (section 4).
3. Checks each registered candidate against the checksum of the text that was judged, and its partition. It stops if one differs.
4. Keeps a candidate if its production judgment is ACCEPT and the audit did not decline it (section 6).
5. Runs version 1's partition and overlap checks on the selection, and writes the release with version 1's reports.

The same inputs give the same files, byte for byte. This was checked by building twice with different Python hash seeds.

No judge is called when the corpus is built. The judgments are an input, fixed by checksum in the manifest.

## 3. What is written

The release folder is `data/exports/training_corpus/v2/`. Git ignores it, because it holds source text whose redistribution rights are not established. The files without source text are copied to `docs/training_corpus/v2/` and are in Git: `manifest.json`, `exclusion_report.json`, `length_report.json`, `overlap_findings.json`.

| File | What it holds |
|---|---|
| `train.jsonl` | 9,456 examples. SHA-256 `b1a0b467448d1ecfd1e2eede400528942d1b156665df6ca5279af6708acd8b4c` |
| `validation.jsonl` | 1,000 examples. SHA-256 `f9596d5960412f645c1e396da93d7ced354fd62da2637b96ef9a7deff24638ca` |
| `manifest.json` | Checksums of every input and output, the counts, the overlap findings, and the counts of the assessment. SHA-256 `af70f0012857a63a54071544696c0115f28f9bcf6de116d948b51a706cac47f8` |
| Other files | As in version 1: `exclusion_report.json`, `excluded_records.tsv`, `partition_manifest.tsv`, `length_report.json`, `overlap_findings.json`, `representative_examples.jsonl` |

Each example has the fields of version 1 and four more:

| Field | Meaning |
|---|---|
| `candidate_stage` | Where the candidate came from: `v1`, `story_reserve`, `analogykb_more`, `second_tasks` or `refined` (section 4) |
| `derived_from` | For a derived task, the id of the candidate it was made from; otherwise null |
| `refinement` | For a derived task, what was changed and why |
| `vetting` | The judgment that admitted the example (below) |

`vetting` holds:

| Key | Meaning |
|---|---|
| `disposition` | Always `ACCEPT` |
| `model` | The judging model: `claude-fable-5.2`, or the model name the API returned (`gpt-6.1-sol`) |
| `access` | `Cursor subagent` or `openai responses API` |
| `reasoning_effort`, `examples_in_request` | For the API judge: `low`, and the number of examples sent in the request (10; fewer in the last request of a stage). Null for the Cursor judge, whose batches held 30 |
| `judge`, `judge_name` | Short names of the judge used in the reports |
| `prompt_version`, `prompt_sha256` | The judge prompt: version 2, `config/vetting_judge_prompt_v2.md` |
| `pass`, `job`, `batch`, `judged_at` | Where the judgment is in the record |
| `adopted_from` | Present for 30 examples: the calibration pass the production judgment was taken from (section 5) |
| `notes` | The judge's notes that do not prevent acceptance (for instance `other_answers`) |
| `audited`, `audit` | Whether the example was drawn for the audit and, if so, the second judge and its judgment, which is also ACCEPT |

For a completion task whose judge noted `other_answers`, `answer_kind` is `reference` rather than `unique` (63 examples). The change is recorded in `transformations`.

## 4. Counts

| Source | Form | Task | Training | Validation | All |
|---|---|---|---|---|---|
| AnalogyKB | proportional | recognition | 3,284 | 350 | 3,634 |
| AnalogyKB | proportional | completion | 417 | 40 | 457 |
| E-KAR | proportional | recognition | 274 | 32 | 306 |
| E-KAR | proportional | explanation | 245 | 32 | 277 |
| E-KAR | multi-term | recognition | 238 | 25 | 263 |
| E-KAR | multi-term | explanation | 214 | 22 | 236 |
| StoryAnalogy | narrative | recognition | 2,220 | 221 | 2,441 |
| StoryAnalogy | narrative | generation | 2,014 | 219 | 2,233 |
| ProPara-Logy | scientific process | recognition | 289 | 32 | 321 |
| ProPara-Logy | scientific process | explanation | 261 | 27 | 288 |
| **All** | | | **9,456** | **1,000** | **10,456** |

| By source | Examples | Target | Distinct analogies | Partition groups (in validation) |
|---|---|---|---|---|
| AnalogyKB | 4,091 | 3,750 | 4,091 | 134 (18) |
| StoryAnalogy | 4,674 | 4,900 | 4,674 | 3,717 (363) |
| E-KAR | 1,082 | 1,000 | 614 | 597 (56) |
| ProPara-Logy | 609 | 800 | 349 | 78 (11) |
| **All** | **10,456** | **10,000** | **9,728** | |

A distinct analogy is one base-and-answer pairing (AnalogyKB), one question (E-KAR), one story pair (StoryAnalogy) or one process pair (ProPara-Logy). E-KAR and ProPara-Logy analogies can appear as two tasks, recognition and explanation.

| By form | Examples | | By task | Examples |
|---|---|---|---|---|
| proportional | 4,674 | | recognition | 6,965 |
| narrative | 4,674 | | generation | 2,233 |
| scientific process | 609 | | explanation | 801 |
| multi-term | 499 | | completion | 457 |

| By stage | Candidates assessed | Accepted | Released |
|---|---|---|---|
| `v1` | 9,199 | 6,907 | 6,876 |
| `story_reserve` | 1,735 | 1,271 | 1,268 |
| `analogykb_more` | 1,889 | 1,550 | 1,545 |
| `second_tasks` | 661 | 425 | 423 |
| `refined` | 392 | 344 | 344 |
| **All** | **13,876** | **10,497** | **10,456** |

The targets were aims, not quotas. Nothing was accepted to reach a number and nothing accepted was taken out to meet one. AnalogyKB is 341 over its target and ProPara-Logy 191 under.

Answer kind: 7,359 `unique`, 3,097 `reference`.

## 5. The candidates

Every candidate was made by the builder before it was judged, with its partition fixed by its group. The task that is released is the task that was judged, checked by checksum.

| Stage | What it is | Depends on judgments? |
|---|---|---|
| `v1` | The 9,199 examples of corpus version 1 | No |
| `story_reserve` | StoryAnalogy pairs that qualified for version 1 and were left out only because their domain was over its cap. 121 more were not made because they would have joined a training group to a validation group | No |
| `analogykb_more` | Further pairs of items from the relations version 1 used, from items version 1 did not use, in the same seeded order. Relations of which the judge accepted under half of version 1's tasks give none (2 of 193 relations) | Only through that rule |
| `second_tasks` | For an E-KAR or ProPara-Logy analogy, the task version 1 did not make (explanation or recognition). Made only where the judge found the analogy itself `sound` in the first task | Yes |
| `refined` | A derived task for a candidate that was not accepted, whose analogy the judge found `sound`, and whose only named defect is in how the task is put | Yes |

Derived tasks (`refined`), all judged afresh as new candidates:

| Source | Change | Made | Accepted and released |
|---|---|---|---|
| AnalogyKB | The judge found a wrong choice as defensible as the answer: the wrong choices were made again without it | 161 | 139 |
| AnalogyKB | A completion that needs a context, or has other right answers: the same analogy as a recognition task | 101 | 96 |
| E-KAR | A wrong choice as defensible as the answer: that choice was left out (three choices remain) | 96 | 80 |
| StoryAnalogy | A wrong choice as defensible as the answer: the wrong choices were drawn again without it | 21 | 19 |
| ProPara-Logy | The same | 13 | 10 |
| **All** | | **392** | **344** |

The original candidate keeps its judgment and is not released. No source text was rewritten: a derived task uses the same source material as its original with other wrong choices, one choice fewer, or the other task form. For 10 E-KAR candidates no derived task could be made.

## 6. The assessment

### The criteria

One prompt, `config/vetting_judge_prompt_v2.md` (version 2, SHA-256 `ca7e7ef022eaf9b6b0e5cb4986ebeb684b8fe28ba57b11f752ec6de9c435ec98`), was used for every judgment by both judges, unchanged. The judge sees what the model would see, how the answer and wrong choices were obtained, and for AnalogyKB the relation under which the source lists each pairing. It uses its own knowledge only. It gives:

- a disposition: ACCEPT, QUESTIONABLE or REJECT;
- its view of the analogy itself (`sound`, `weak`, `defective`), of the task, and of how sure its knowledge is;
- named defects, the letters of competing choices, notes, and a reason in a sentence or two.

The prompt asks the judge to accept a correspondence that holds in the context the example supplies, a partial correspondence where the task says so, narrative and multi-term analogies, analogies between two instances of one process, and tasks with several defensible answers where the given answer is one of them. It asks the judge to decline factual errors, relationships that carry no meaning, a wrong or inadequate answer, and a wrong choice as good as the answer. Only ACCEPT admits an example. The standard was not relaxed at any point to reach a number.

### The judges

| Judge | How | Production judgments | Accepted |
|---|---|---|---|
| Claude Fable 5.2 | Subagents of the Cursor session, 30 examples a batch, three batches a judge | 1,080 | 858 (79.4 %) |
| `gpt-6.1-sol`, reasoning effort low | OpenAI Responses API, 10 examples a request, structured output, no tools, `scripts/judge_with_api.py` | 12,796 | 9,639 (75.3 %) |

Fable judged the first 1,080 candidates of version 1 before judging by subagent was stopped for its cost. Sol judged the rest after a calibration against Fable (below). The two were not given each other's judgments. Completed judgments were not repeated to make the corpus the work of one judge.

In the release, 851 examples were admitted by Fable and 9,605 by Sol (training 764 and 8,692; validation 87 and 913).

### Which judgment decides

Each judgment belongs to a pass, and each pass has one role.

| Role | Passes | Judgments | Use |
|---|---|---|---|
| Production | `first` | 13,876 | Decides whether a candidate is released |
| Audit | `audit` | 1,389 | A second, blind judgment of a tenth; can only take an accepted example out |
| Supplementary | `check1`, `check2` | 180 | Fable's two side checks of 90 pilot examples. Evidence of Fable's repeatability; decide nothing |
| Calibration | `cal_*` (ten passes) | 2,500 | The comparison of API judges. Decide nothing, except as below |

A candidate has exactly one production judgment and is never given another. It is, in this order:

1. Fable's first-pass judgment, for the 1,080 candidates that had one.
2. For a candidate without one, the judgment of the calibration pass `cal_sol_low_b10`, if it exists. That pass was made under exactly the production configuration (same model, effort, ten to a request, same prompt). This applied to 78 candidates, the side-check examples Fable had not judged in its first pass: 30 accepted, 23 questionable, 25 rejected. The judgment is copied into pass `first` with `adopted_from`, and stays in the calibration pass as well.
3. Otherwise the judgment of the production run.

The rule looks at no disposition. Where a candidate has several judgments (a calibration example can have ten), the one that decides is fixed by this order, not by which is more favorable. The repeat pass `cal_sol_low_b10r` and the judgments of other models and settings are never used.

### Calibration of the API judge

Before production, three API models were compared with Fable on 400 candidates (2,500 judgments, $1.88). In short:

- Sol at low effort agreed with Fable's first pass on accept-or-not for 84 % (kappa 0.58, weighted to the 1,080), accepted 2 % of what Fable rejected, and was somewhat stricter than Fable overall (72 % accepted against 79 %).
- On 100 examples judged twice by Sol, 93 got the same accept-or-not. Fable's two side checks agreed on 78 of 90.
- Ten examples to a request changed the judgments no more than repeating a request did.
- Fable's judgments are not ground truth. Where the disagreements were read, each judge was sometimes the better one.

**On two figures in that report.** Fable's two side checks gave the same disposition of the three to 76 of 90 examples, so 14 differ. Of those 14, twelve are ACCEPT in one check and QUESTIONABLE in the other, and two are QUESTIONABLE in one and REJECT in the other. The two are "not accepted" both times, so accept-or-not agreement is 90 − 12 = 78. Both figures are right; they count different things. The report now says so.

### Results

By source: AnalogyKB 4,102 accepted of 4,968 (83 %), StoryAnalogy 4,692 of 6,240 (75 %), E-KAR 1,090 of 1,492 (73 %), ProPara-Logy 613 of 1,176 (52 %). Of all 13,876 candidates: 10,497 accepted, 1,709 questionable, 1,670 rejected.

Tables by source, form, task and judge, and the defects named, are in `docs/training_corpus/v2/vetting_report.md`.

What was declined, and why (a candidate can have several defects):

| Source | Most frequent defects of candidates not accepted |
|---|---|
| StoryAnalogy | weak correspondence 961, factual error 557, near duplicate 146, unclear 124, surface cue 109 |
| ProPara-Logy | factual error 432, near duplicate 90, weak correspondence 79, inadequate output 64 |
| AnalogyKB | weak correspondence 268, factual error 243, competing choice 213, needs context 176, wrong output 164 |
| E-KAR | weak correspondence 177, competing choice 144, inadequate output 104, unclear 58, factual error 57 |

Systematic problems of the sources that the assessment brought out:

- **ProPara-Logy.** Nearly half the candidates were declined, mostly for a factual error in a process paragraph or in the mapping the expected output states. The paragraphs were written by a language model for the source dataset. The judge declines these for being wrong, not for being complex.
- **StoryAnalogy.** Many target stories copy the source story with a few words changed (`near_duplicate`), share only a mood or a topic with it (`weak_correspondence`), or state something false about how a thing works (`factual_error`).
- **AnalogyKB.** Some source pairings are false or are listed under a relation they do not have, and some relations admit several answers.
- **E-KAR.** Translated questions in which a wrong choice is as defensible as the answer. Most refinements came from here and from AnalogyKB.

The two judges differ where the calibration said they would: Sol accepts fewer stories (72 to 77 % against Fable's 83 to 85 %) and fewer ProPara-Logy tasks, and more AnalogyKB tasks. The cells Fable judged are small.

## 7. The audit

**Sample.** After all production judgments were made, a tenth of the candidates was drawn within each of 20 strata: source, form and task (ten cells) by production judge (two). The draw is seeded (`vetting-v2`), is from all candidates with a production judgment whatever the disposition, and gave 1,389 candidates: 109 judged by Fable and 1,280 judged by Sol. The strata are listed in `vetting_report.md`.

**Second judge.** Sol, in the production configuration. The request holds the prompt and the examples and nothing else: no first judgment, no disposition, no judge's name. Fable was not used as a second judge, because no further Cursor judging was authorized.

**Two different things are measured**, and they are reported apart:

| | Cross-model agreement | Same-model repeatability |
|---|---|---|
| First judge, second judge | Fable, Sol | Sol, Sol |
| Audited | 109 | 1,280 |
| Same disposition of the three | 88 (80.7 %) | 1,149 (89.8 %) |
| Same accept-or-not | 95 (87.2 %) | 1,194 (93.3 %) |
| Kappa of accept-or-not | 0.60 | 0.82 |
| Accepted by the first | 87 | 949 |
| of those, not accepted by the second | 7 (8.0 %) | 34 (3.6 %) |
| Not accepted by the first | 22 | 331 |
| of those, accepted by the second | 7 | 52 |

The Sol-and-Sol figures say how far Sol repeats itself. They say nothing about whether Sol is right: a judge can repeat its own mistake. The Fable-and-Sol figures say how far two models agree, on 109 examples; by source the cells are too small to read (ProPara-Logy has 9).

**Resolution.** Decided before the audit was run, and built into the builder:

- An accepted example that the second judge did not accept is left out. 41 examples (7 of Fable's, 34 of Sol's).
- A second judgment never admits an example. 59 candidates that the production judgment did not accept and the second judge accepted stay out.
- Both judgments, with their reasons, are kept for all 1,389. Nothing is overwritten.

So the audit can only make the corpus smaller. The 152 candidates whose two judgments differ are listed with both judgments in `docs/training_corpus/v2/vetting_audit_disagreements.tsv`: the 41, the 59, and 52 that neither judgment accepted (QUESTIONABLE in one, REJECT in the other).

**What the audit shows.**

- No source, form or task stands out in the Sol-and-Sol figures (90 to 95 % by source).
- The defects the second judge named for the 41 are spread over the kinds: weak correspondence 16, factual error 7, competing choice 7, others 4 or fewer. They are borderline cases, not a kind of fault the first judgment misses.
- The audit covered a tenth. At the audited rates, about 3.6 % of the Sol-accepted examples that were not audited, and about 8 % of the Fable-accepted ones, would not be accepted on a second look: roughly 370 of the 9,461 released examples that have one judgment only. They were not looked for. A second judgment of the whole corpus was not authorized and was not made.

## 8. Expenditure and time

Production assessment and audit, by API (budget `production-2026-12-04`, limit $30):

| | Requests | Failed or retried | Examples | Input tokens (cached) | Visible output | Reasoning | Cost |
|---|---|---|---|---|---|---|---|
| Production | 1,275 | 0 | 12,718 | 5,862,154 (3,269,100) | 879,998 | 139,272 | $17.00 |
| Audit | 139 | 0 | 1,389 | 639,289 (356,396) | 95,668 | 15,681 | $1.86 |
| **Both** | **1,414** | **0** | **14,107** | **6,501,443 (3,625,496)** | **975,666** | **154,953** | **$18.86** |

- $1.34 per 1,000 examples. The cost is computed from the token counts each response reported, at the published prices; it has not been compared with an invoice.
- 59 minutes from the first production request to the last audit judgment; requests were in flight for 48 of them. About 295 examples a minute with eight requests at once. No rate limit was met.
- The limit was enforced before each request: spent, plus the most that requests in flight could cost, plus the most the next could cost, had to stay under $29.50.
- The calibration cost $1.88 and is separate. Fable's 1,080 judgments and 180 side checks were made by Cursor subagents, whose token use cannot be read from inside the session.

Progress was recorded at each tenth of the 10,000 target.

## 9. Safeguards

| Safeguard | Result |
|---|---|
| Version 1 unchanged | The builder reproduces `train.jsonl` and `validation.jsonl` of version 1 byte for byte (`683cbfab…f6ee`, `016be4d3…84d5`); the files were compared before and after |
| Source files | Checked against `docs/retained_source_files.sha256` before anything is read, as in version 1 |
| Judged text is released text | Every registered candidate is compared with the checksum of the input and output that was judged, and its partition |
| Reproducibility | Two builds with different hash seeds: identical files |
| Partitions | By group, fixed before judging. No group, source pairing, story, paragraph, sentence of five or more words or source item is in both partitions (`overlap_findings.json`) |
| Duplicates | No example id twice; no input and output pair twice. One input occurs twice with different reference outputs (two E-KAR explanation tasks of one group, both in training) |
| Evaluation benchmarks | The builder's own exclusion, as in version 1; and the independent AEH check (`check_corpus_overlap.py`, which shares no code with the builder) on the release: **pass, 0 prohibited matches** in 10,456 examples against 9,723 evaluation items, on the Mac and on the T4 |
| Nothing from a benchmark was sent to a judge | The independent check was also run on every stage of candidates before it was sent (version 1's 9,199; 1,735; 1,889; 661; 392) and on the judge prompt with the request wording: pass each time. A request holds the prompt and the candidates only |
| Lengths | Longest input 393 tokens (limit 512), longest output 125 (limit 128) |
| The trainer's tokenizer | On the T4, the tokenizer the trainer loads (`google/flan-t5-large` at the pinned revision) counts all 10,456 examples as the corpus records them; none is over a limit |
| D and E1 use one corpus | `scripts/experiments/analogy_conditions_d_e/configs/expected_inputs.json` in the AEH repository names version 2 with these two checksums for both conditions; the queue does not start if a file differs |


The release was verified independently of the builder against the full judgment record: every released example is a registered candidate with the same text and partition, has a production ACCEPT, was not declined by the audit, and carries the provenance of its own judgment; the released set is exactly the 10,497 accepted less the 41.

## 10. Limitations

- **No human validation.** All judgments are by language models. An accepted example can be wrong, and a declined one can be good.
- **One judgment decides for nine in ten.** The audited rates suggest that a few per cent of the released examples would be declined on a second look (section 7).
- **Two judges with different strictness.** Fable accepted 79 % of what it judged and Sol 75 %; on the same candidates Sol is the stricter (calibration: 72 % against 79 %). The 851 examples Fable admitted passed a somewhat more lenient judge. Each example names its judge, so an analysis can separate them.
- **The audit does not test the judge's correctness.** For nine in ten audited candidates the two judgments are by the same model.
- **The judge's knowledge is not checked.** A `factual_error` is the judge's belief. It used no tools and no sources.
- **The reasons are not in Git.** A reason can quote the example. The judgments with reasons are kept privately; the exported record has everything but the reason.
- **Selection changes the mix.** Against version 1 the corpus has relatively more AnalogyKB and less ProPara-Logy, because the judge accepted them at different rates. Results by analogy form should be read with the counts in section 4.
- **The second judge was never Fable.** How Fable would judge Sol's acceptances is known only from the calibration sample.
- What version 1's documentation says about the sources, the constructed wrong choices and the exclusion of evaluation material applies unchanged.

## 11. Where things are

| What | Where | In Git |
|---|---|---|
| The release | `data/exports/training_corpus/v2/` | No |
| Manifest and reports without source text | `docs/training_corpus/v2/` | Yes |
| Candidates with checksums; all judgments without reasons | `docs/training_corpus/v2/vetting_candidates.tsv`, `vetting_judgments.jsonl`, `vetting_record.json` | Yes |
| Figures of the assessment and the audit | `docs/training_corpus/v2/vetting_report.md`, `vetting_statistics.json`, `vetting_audit_disagreements.tsv` | Yes |
| Candidates with text, judgments with reasons, API usage log, jobs, audit sample | `data/exports/training_corpus/vetting/v2/` | No |

Programs: `scripts/build_training_corpus_v2.py` (candidates and release), `scripts/vet_training_corpus.py` (registering, jobs, collecting, adopting, audit sample, progress, export), `scripts/judge_with_api.py` (the API judge and its spending limit), `scripts/report_vetting_v2.py` (figures).
