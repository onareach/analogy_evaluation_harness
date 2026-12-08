# Vetting for corpus v2: figures

Written by `scripts/report_vetting_v2.py` from the vetting work folder. The same figures are in `vetting_statistics.json`. All judgments were made by AI judges; none was checked by a person.

## Judgments by role

| Role | Pass | Judge | Judgments |
|---|---|---|---|
| audit | `audit` | gpt-6.1-sol (low effort, API) | 1389 |
| calibration | `cal_luna_low_b1` | gpt-6-luna (low effort, API) | 100 |
| calibration | `cal_luna_low_b10` | gpt-6-luna (low effort, API) | 400 |
| calibration | `cal_luna_low_b10r` | gpt-6-luna (low effort, API) | 100 |
| calibration | `cal_luna_medium_b10` | gpt-6-luna (medium effort, API) | 400 |
| calibration | `cal_sol_low_b10` | gpt-6.1-sol (low effort, API) | 400 |
| calibration | `cal_sol_low_b10r` | gpt-6.1-sol (low effort, API) | 100 |
| calibration | `cal_terra_low_b1` | gpt-6.1-terra (low effort, API) | 100 |
| calibration | `cal_terra_low_b10` | gpt-6.1-terra (low effort, API) | 400 |
| calibration | `cal_terra_low_b10r` | gpt-6.1-terra (low effort, API) | 100 |
| calibration | `cal_terra_medium_b10` | gpt-6.1-terra (medium effort, API) | 400 |
| production | `first` | claude-fable-5.2 (Cursor subagent) | 1080 |
| production | `first` | gpt-6.1-sol (low effort, API) | 12796 |
| supplementary | `check1` | claude-fable-5.2 (Cursor subagent) | 90 |
| supplementary | `check2` | claude-fable-5.2 (Cursor subagent) | 90 |

17945 judgments in all. 13876 candidates are registered and 13876 have a production judgment, of which 78 were adopted from the calibration pass made under exactly the production configuration.

## Production judgments

### By judge

| Judge | Assessed | Accepted | Questionable | Rejected | Accepted % |
|---|---|---|---|---|---|
| claude-fable-5.2 (Cursor subagent) | 1080 | 858 | 180 | 42 | 79.4 % |
| gpt-6.1-sol (low effort, API) | 12796 | 9639 | 1529 | 1628 | 75.3 % |

### By stage and judge

| Stage | Judge | Assessed | Accepted | Questionable | Rejected | Accepted % |
|---|---|---|---|---|---|---|
| analogykb_more | gpt-6.1-sol (low effort, API) | 1889 | 1550 | 196 | 143 | 82.1 % |
| refined | gpt-6.1-sol (low effort, API) | 392 | 344 | 42 | 6 | 87.8 % |
| second_tasks | gpt-6.1-sol (low effort, API) | 661 | 425 | 97 | 139 | 64.3 % |
| story_reserve | gpt-6.1-sol (low effort, API) | 1735 | 1271 | 206 | 258 | 73.3 % |
| v1 | claude-fable-5.2 (Cursor subagent) | 1080 | 858 | 180 | 42 | 79.4 % |
| v1 | gpt-6.1-sol (low effort, API) | 8119 | 6049 | 988 | 1082 | 74.5 % |

### By source, form, task and judge

| Source | Form | Task | Judge | Assessed | Accepted | Questionable | Rejected | Accepted % |
|---|---|---|---|---|---|---|---|---|
| AnalogyKB | proportional | completion | claude-fable-5.2 (Cursor subagent) | 37 | 21 | 11 | 5 | 56.8 % |
| AnalogyKB | proportional | completion | gpt-6.1-sol (low effort, API) | 618 | 439 | 118 | 61 | 71.0 % |
| AnalogyKB | proportional | recognition | claude-fable-5.2 (Cursor subagent) | 299 | 239 | 47 | 13 | 79.9 % |
| AnalogyKB | proportional | recognition | gpt-6.1-sol (low effort, API) | 4014 | 3403 | 337 | 274 | 84.8 % |
| E-KAR | multi-term | explanation | claude-fable-5.2 (Cursor subagent) | 30 | 25 | 4 | 1 | 83.3 % |
| E-KAR | multi-term | explanation | gpt-6.1-sol (low effort, API) | 269 | 212 | 33 | 24 | 78.8 % |
| E-KAR | multi-term | recognition | claude-fable-5.2 (Cursor subagent) | 37 | 30 | 7 | 0 | 81.1 % |
| E-KAR | multi-term | recognition | gpt-6.1-sol (low effort, API) | 320 | 235 | 64 | 21 | 73.4 % |
| E-KAR | proportional | explanation | claude-fable-5.2 (Cursor subagent) | 27 | 20 | 6 | 1 | 74.1 % |
| E-KAR | proportional | explanation | gpt-6.1-sol (low effort, API) | 348 | 258 | 54 | 36 | 74.1 % |
| E-KAR | proportional | recognition | claude-fable-5.2 (Cursor subagent) | 44 | 32 | 10 | 2 | 72.7 % |
| E-KAR | proportional | recognition | gpt-6.1-sol (low effort, API) | 417 | 278 | 100 | 39 | 66.7 % |
| ProPara-Logy | scientific process | explanation | claude-fable-5.2 (Cursor subagent) | 49 | 32 | 11 | 6 | 65.3 % |
| ProPara-Logy | scientific process | explanation | gpt-6.1-sol (low effort, API) | 533 | 258 | 68 | 207 | 48.4 % |
| ProPara-Logy | scientific process | recognition | claude-fable-5.2 (Cursor subagent) | 37 | 21 | 12 | 4 | 56.8 % |
| ProPara-Logy | scientific process | recognition | gpt-6.1-sol (low effort, API) | 557 | 302 | 73 | 182 | 54.2 % |
| StoryAnalogy | narrative | generation | claude-fable-5.2 (Cursor subagent) | 263 | 219 | 37 | 7 | 83.3 % |
| StoryAnalogy | narrative | generation | gpt-6.1-sol (low effort, API) | 2824 | 2021 | 362 | 441 | 71.6 % |
| StoryAnalogy | narrative | recognition | claude-fable-5.2 (Cursor subagent) | 257 | 219 | 35 | 3 | 85.2 % |
| StoryAnalogy | narrative | recognition | gpt-6.1-sol (low effort, API) | 2896 | 2233 | 320 | 343 | 77.1 % |

### Defects named for candidates that were not accepted

| Source | Defects (a candidate may have several) |
|---|---|
| AnalogyKB | weak_correspondence 268, factual_error 243, competing_choice 213, needs_context 176, wrong_output 164, factual_doubt 98, unclear 33, garbled 13, inadequate_output 11 |
| E-KAR | weak_correspondence 177, competing_choice 144, inadequate_output 104, unclear 58, factual_error 57, wrong_output 44, garbled 19, needs_context 12, factual_doubt 4, low_value 3, near_duplicate 2, surface_cue 1 |
| ProPara-Logy | factual_error 432, near_duplicate 90, weak_correspondence 79, inadequate_output 64, wrong_output 37, competing_choice 27, low_value 10, surface_cue 9, factual_doubt 9, garbled 3, unclear 3 |
| StoryAnalogy | weak_correspondence 961, factual_error 557, near_duplicate 146, unclear 124, surface_cue 109, inadequate_output 96, competing_choice 60, wrong_output 56, garbled 29, factual_doubt 29, needs_context 19, low_value 18 |

## Derived tasks

| Source and kind | Made | Accepted | Questionable | Rejected |
|---|---|---|---|---|
| AnalogyKB | completion made a recognition task | 101 | 96 | 5 | 0 |
| AnalogyKB | wrong choices made again without the competing one | 161 | 139 | 19 | 3 |
| E-KAR | competing choice left out (E-KAR) | 96 | 80 | 14 | 2 |
| ProPara-Logy | wrong choices made again without the competing one | 13 | 10 | 2 | 1 |
| StoryAnalogy | wrong choices made again without the competing one | 21 | 19 | 2 | 0 |

## The audit

1389 candidates were drawn in 20 strata (source, form, task and production judge), a tenth of each; 1389 have a second judgment. The second judge was given the prompt and the examples and nothing of the first judgment.

### Cross-model agreement: claude-fable-5.2 (Cursor subagent), audited by gpt-6.1-sol (low effort, API)

| | Audited | Same disposition | Same accept-or-not | Kappa | Accepted by the first | Of those, not by the second | Not accepted by the first | Of those, accepted by the second |
|---|---|---|---|---|---|---|---|---|
| All | 109 | 88 | 95 (87.2 %) | 0.601 | 87 | 7 | 22 | 7 |
| AnalogyKB | 34 | 28 | 29 (85.3 %) | 0.465 | 27 | 1 | 7 | 4 |
| E-KAR | 14 | 10 | 11 (78.6 %) | 0.432 | 11 | 2 | 3 | 1 |
| ProPara-Logy | 9 | 3 | 6 (66.7 %) | 0.308 | 3 | 1 | 6 | 2 |
| StoryAnalogy | 52 | 47 | 49 (94.2 %) | 0.768 | 46 | 3 | 6 | 0 |

Production judgment then audit judgment: ACCEPT then ACCEPT 80; ACCEPT then QUESTIONABLE 4; ACCEPT then REJECT 3; QUESTIONABLE then ACCEPT 7; QUESTIONABLE then QUESTIONABLE 4; QUESTIONABLE then REJECT 7; REJECT then REJECT 4.

### Same-model repeatability: gpt-6.1-sol (low effort, API), audited by gpt-6.1-sol (low effort, API)

| | Audited | Same disposition | Same accept-or-not | Kappa | Accepted by the first | Of those, not by the second | Not accepted by the first | Of those, accepted by the second |
|---|---|---|---|---|---|---|---|---|
| All | 1280 | 1149 | 1194 (93.3 %) | 0.822 | 949 | 34 | 331 | 52 |
| AnalogyKB | 463 | 424 | 436 (94.2 %) | 0.793 | 381 | 10 | 82 | 17 |
| E-KAR | 136 | 119 | 123 (90.4 %) | 0.775 | 94 | 6 | 42 | 7 |
| ProPara-Logy | 109 | 100 | 103 (94.5 %) | 0.888 | 62 | 3 | 47 | 3 |
| StoryAnalogy | 572 | 506 | 532 (93.0 %) | 0.823 | 412 | 15 | 160 | 25 |

Production judgment then audit judgment: ACCEPT then ACCEPT 915; ACCEPT then QUESTIONABLE 27; ACCEPT then REJECT 7; QUESTIONABLE then ACCEPT 45; QUESTIONABLE then QUESTIONABLE 101; QUESTIONABLE then REJECT 22; REJECT then ACCEPT 7; REJECT then QUESTIONABLE 23; REJECT then REJECT 133.

Candidates whose two judgments differ: 152, listed in `vetting_audit_disagreements.tsv`.

| Outcome | Candidates |
|---|---|
| left out: accepted, then not accepted by the second judge | 41 |
| stays out: accepted by neither | 52 |
| stays out: not accepted by the production judgment; the second judgment does not admit it | 59 |

Defects the second judge named for accepted candidates it did not accept: weak_correspondence 16, factual_error 7, competing_choice 7, near_duplicate 4, surface_cue 4, inadequate_output 3, factual_doubt 3, needs_context 3, unclear 2, garbled 1, wrong_output 1, low_value 1.

### Strata

| Source | Form | Task | Production judge | Candidates | Drawn | Judged |
|---|---|---|---|---|---|---|
| AnalogyKB | proportional | completion | claude-fable-5.2 (Cursor subagent) | 37 | 4 | 4 |
| AnalogyKB | proportional | completion | gpt-6.1-sol (low effort, API) | 618 | 62 | 62 |
| AnalogyKB | proportional | recognition | claude-fable-5.2 (Cursor subagent) | 299 | 30 | 30 |
| AnalogyKB | proportional | recognition | gpt-6.1-sol (low effort, API) | 4014 | 401 | 401 |
| E-KAR | multi-term | explanation | claude-fable-5.2 (Cursor subagent) | 30 | 3 | 3 |
| E-KAR | multi-term | explanation | gpt-6.1-sol (low effort, API) | 269 | 27 | 27 |
| E-KAR | multi-term | recognition | claude-fable-5.2 (Cursor subagent) | 37 | 4 | 4 |
| E-KAR | multi-term | recognition | gpt-6.1-sol (low effort, API) | 320 | 32 | 32 |
| E-KAR | proportional | explanation | claude-fable-5.2 (Cursor subagent) | 27 | 3 | 3 |
| E-KAR | proportional | explanation | gpt-6.1-sol (low effort, API) | 348 | 35 | 35 |
| E-KAR | proportional | recognition | claude-fable-5.2 (Cursor subagent) | 44 | 4 | 4 |
| E-KAR | proportional | recognition | gpt-6.1-sol (low effort, API) | 417 | 42 | 42 |
| ProPara-Logy | scientific process | explanation | claude-fable-5.2 (Cursor subagent) | 49 | 5 | 5 |
| ProPara-Logy | scientific process | explanation | gpt-6.1-sol (low effort, API) | 533 | 53 | 53 |
| ProPara-Logy | scientific process | recognition | claude-fable-5.2 (Cursor subagent) | 37 | 4 | 4 |
| ProPara-Logy | scientific process | recognition | gpt-6.1-sol (low effort, API) | 557 | 56 | 56 |
| StoryAnalogy | narrative | generation | claude-fable-5.2 (Cursor subagent) | 263 | 26 | 26 |
| StoryAnalogy | narrative | generation | gpt-6.1-sol (low effort, API) | 2824 | 282 | 282 |
| StoryAnalogy | narrative | recognition | claude-fable-5.2 (Cursor subagent) | 257 | 26 | 26 |
| StoryAnalogy | narrative | recognition | gpt-6.1-sol (low effort, API) | 2896 | 290 | 290 |

## API usage

| | Requests | Failed or retried | Examples | Input tokens | Of which cached | Visible output | Reasoning | Cost | Examples a minute | Elapsed minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| production (pass first) | 1275 | 0 | 12718 | 5,862,154 | 3,269,100 | 879,998 | 139,272 | $17.0003 | 290.8 | 52.9 |
| audit | 139 | 0 | 1389 | 639,289 | 356,396 | 95,668 | 15,681 | $1.8562 | 347.2 | 4.0 |
| production and audit | 1414 | 0 | 14107 | 6,501,443 | 3,625,496 | 975,666 | 154,953 | $18.8565 | 295.5 | 58.9 |
