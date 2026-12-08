# Tables: Conditions A to E

Written by `16_reproduce_tables/principal_results.py` from the published records in `15_results/records/`, with the study's analysis programs (`scripts/analysis/`). Nothing was rescored; correctness is read from the result files. `./16_reproduce_tables/run.sh` regenerates this file and compares.

## 1. Conditions

| Condition | Training | SLOG updates | Analogy updates | FIM updates | Checkpoint evaluated |
|---|---|---:|---:|---:|---|
| A | none: pretrained FLAN-T5-large | 0 | 0 | 0 | the released weights |
| B | SLOG | 5,000 | 0 | 0 | chosen by early stopping on SLOG development loss |
| C | SLOG + FIM, 4:1 | 10,000 | 0 | 2,499 | final checkpoint of a fixed length (10,000 SLOG updates) |
| D | analogy + FIM, 2:1 | 0 | 2,500 | 1,250 | final checkpoint of a fixed budget |
| E | SLOG + analogy + FIM, 4:2:1 | 5,000 | 2,500 | 1,250 | final checkpoint of a fixed budget |
| Sol | GPT-6.1-Sol, external reference; names an option in text, one question to a request | | | | not a FLAN-T5 condition |

Every update is 16 examples. All fine-tuned conditions start from the pretrained model, seed 42, Adafactor at 1e-4, and each is one training run. Condition C was trained in two stages (section 7.1).

## 2. Accuracy by benchmark (headline rule; correct (%))

| Benchmark | n | A | B | C | D | E | Sol |
|---|---:|---:|---:|---:|---:|---:|---:|
| sat | 337 | 135 (40.06) | 119 (35.31) | 134 (39.76) | 127 (37.69) | 137 (40.65) | 334 (99.11) |
| u2 | 228 | 94 (41.23) | 90 (39.47) | 102 (44.74) | 110 (48.25) | 107 (46.93) | 216 (94.74) |
| u4 | 432 | 191 (44.21) | 174 (40.28) | 193 (44.68) | 209 (48.38) | 203 (46.99) | 407 (94.21) |
| google | 500 | 354 (70.80) | 323 (64.60) | 320 (64.00) | 395 (79.00) | 412 (82.40) | 500 (100.00) |
| bats | 1799 | 1134 (63.04) | 974 (54.14) | 1049 (58.31) | 1169 (64.98) | 1255 (69.76) | 1781 (99.00) |
| scan | 1616 | 241 (14.91) | 219 (13.55) | 213 (13.18) | 202 (12.50) | 222 (13.74) | 902 (55.82) |
| arn | 975 | 509 (52.21) | 491 (50.36) | 556 (57.03) | 509 (52.21) | 494 (50.67) | 830 (85.13) |
| analobench | 280 | 159 (56.79) | 79 (28.21) | 126 (45.00) | 146 (52.14) | 136 (48.57) | 264 (94.29) |
| piqa | 1838 | 1312 (71.38) | 1229 (66.87) | 1301 (70.78) | 1298 (70.62) | 1283 (69.80) | 1796 (97.71) |
| copa | 100 | 68 (68.00) | 48 (48.00) | 69 (69.00) | 63 (63.00) | 68 (68.00) | 100 (100.00) |

## 3. Aggregates

Micro: questions pooled. Macro: unweighted mean of the benchmark accuracies.

### 3.1 Micro-average (%)

| Aggregate | n | A | B | C | D | E | Sol |
|---|---:|---:|---:|---:|---:|---:|---:|
| conventional word-pair (SAT, U2, U4, Google, BATS) | 3296 | 1908 (57.89) | 1680 (50.97) | 1798 (54.55) | 2010 (60.98) | 2114 (64.14) | 3238 (98.24) |
| narrative (ARN, AnaloBench) | 1255 | 668 (53.23) | 570 (45.42) | 682 (54.34) | 655 (52.19) | 630 (50.20) | 1094 (87.17) |
| SCAN | 1616 | 241 (14.91) | 219 (13.55) | 213 (13.18) | 202 (12.50) | 222 (13.74) | 902 (55.82) |
| tier 1, excluding SCAN | 4551 | 2576 (56.60) | 2250 (49.44) | 2480 (54.49) | 2665 (58.56) | 2744 (60.29) | 4332 (95.19) |
| all eight analogy benchmarks | 6167 | 2817 (45.68) | 2469 (40.04) | 2693 (43.67) | 2867 (46.49) | 2966 (48.09) | 5234 (84.87) |
| controls (PIQA, COPA) | 1938 | 1380 (71.21) | 1277 (65.89) | 1370 (70.69) | 1361 (70.23) | 1351 (69.71) | 1896 (97.83) |

### 3.2 Macro-average (%)

| Aggregate | n | A | B | C | D | E | Sol |
|---|---:|---:|---:|---:|---:|---:|---:|
| conventional word-pair (SAT, U2, U4, Google, BATS) | 3296 | 51.87 | 46.76 | 50.30 | 55.66 | 57.35 | 97.41 |
| narrative (ARN, AnaloBench) | 1255 | 54.50 | 39.29 | 51.01 | 52.17 | 49.62 | 89.71 |
| SCAN | 1616 | 14.91 | 13.55 | 13.18 | 12.50 | 13.74 | 55.82 |
| tier 1, excluding SCAN | 4551 | 52.62 | 44.63 | 50.50 | 54.66 | 55.14 | 95.21 |
| all eight analogy benchmarks | 6167 | 47.90 | 40.74 | 45.84 | 49.39 | 49.96 | 90.29 |
| controls (PIQA, COPA) | 1938 | 69.69 | 57.43 | 69.89 | 66.81 | 68.90 | 98.86 |

## 4. Paired comparisons on the aggregates

Y - X in percentage points on the same questions; 95% paired-bootstrap interval (2000 resamples, seed 0); matched-pairs Wald interval as a cross-check; exact McNemar test; Holm correction over the 10 pairs of conditions within one aggregate. Sol is not part of these tests.

### conventional word-pair (SAT, U2, U4, Google, BATS)

| Y vs X | n | X correct (%) | Y correct (%) | Y - X, pp (95% bootstrap) | 95% Wald | X only / Y only | McNemar p | Holm p | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B vs A | 3296 | 1908 (57.89) | 1680 (50.97) | -6.92 (-8.56, -5.31) | (-8.52, -5.31) | 487 / 259 | <0.0001 | <0.0001 | supported |
| C vs A | 3296 | 1908 (57.89) | 1798 (54.55) | -3.34 (-4.82, -1.85) | (-4.80, -1.88) | 359 / 249 | <0.0001 | <0.0001 | supported |
| D vs A | 3296 | 1908 (57.89) | 2010 (60.98) | +3.09 (+1.61, +4.73) | (+1.50, +4.68) | 308 / 410 | 0.0002 | 0.0002 | supported |
| E vs A | 3296 | 1908 (57.89) | 2114 (64.14) | +6.25 (+4.73, +7.89) | (+4.69, +7.81) | 248 / 454 | <0.0001 | <0.0001 | supported |
| C vs B | 3296 | 1680 (50.97) | 1798 (54.55) | +3.58 (+1.88, +5.34) | (+1.85, +5.31) | 368 / 486 | <0.0001 | 0.0001 | supported |
| D vs B | 3296 | 1680 (50.97) | 2010 (60.98) | +10.01 (+8.37, +11.80) | (+8.23, +11.80) | 302 / 632 | <0.0001 | <0.0001 | supported |
| E vs B | 3296 | 1680 (50.97) | 2114 (64.14) | +13.17 (+11.38, +14.99) | (+11.38, +14.96) | 264 / 698 | <0.0001 | <0.0001 | supported |
| D vs C | 3296 | 1798 (54.55) | 2010 (60.98) | +6.43 (+4.79, +8.07) | (+4.75, +8.11) | 299 / 511 | <0.0001 | <0.0001 | supported |
| E vs C | 3296 | 1798 (54.55) | 2114 (64.14) | +9.59 (+7.98, +11.20) | (+7.95, +11.23) | 238 / 554 | <0.0001 | <0.0001 | supported |
| E vs D | 3296 | 2010 (60.98) | 2114 (64.14) | +3.16 (+1.91, +4.40) | (+1.85, +4.46) | 191 / 295 | <0.0001 | <0.0001 | supported |

### narrative (ARN, AnaloBench)

| Y vs X | n | X correct (%) | Y correct (%) | Y - X, pp (95% bootstrap) | 95% Wald | X only / Y only | McNemar p | Holm p | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B vs A | 1255 | 668 (53.23) | 570 (45.42) | -7.81 (-10.92, -4.78) | (-10.94, -4.68) | 254 / 156 | <0.0001 | <0.0001 | supported |
| C vs A | 1255 | 668 (53.23) | 682 (54.34) | +1.12 (-1.91, +3.90) | (-1.70, +3.93) | 156 / 170 | 0.4716 | 0.9432 | not supported |
| D vs A | 1255 | 668 (53.23) | 655 (52.19) | -1.04 (-4.06, +1.91) | (-4.14, +2.07) | 204 / 191 | 0.5460 | 0.9432 | not supported |
| E vs A | 1255 | 668 (53.23) | 630 (50.20) | -3.03 (-6.14, +0.08) | (-6.19, +0.13) | 224 / 186 | 0.0675 | 0.3376 | not supported |
| C vs B | 1255 | 570 (45.42) | 682 (54.34) | +8.92 (+5.58, +12.35) | (+5.60, +12.25) | 176 / 288 | <0.0001 | <0.0001 | supported |
| D vs B | 1255 | 570 (45.42) | 655 (52.19) | +6.77 (+3.35, +10.04) | (+3.38, +10.16) | 196 / 281 | 0.0001 | 0.0009 | supported |
| E vs B | 1255 | 570 (45.42) | 630 (50.20) | +4.78 (+1.51, +8.13) | (+1.39, +8.17) | 207 / 267 | 0.0067 | 0.0467 | supported |
| D vs C | 1255 | 682 (54.34) | 655 (52.19) | -2.15 (-5.50, +1.35) | (-5.40, +1.10) | 230 / 203 | 0.2114 | 0.6343 | not supported |
| E vs C | 1255 | 682 (54.34) | 630 (50.20) | -4.14 (-7.33, -0.72) | (-7.40, -0.89) | 244 / 192 | 0.0145 | 0.0870 | not supported |
| E vs D | 1255 | 655 (52.19) | 630 (50.20) | -1.99 (-4.06, +0.32) | (-4.25, +0.26) | 117 / 92 | 0.0967 | 0.3866 | not supported |

### SCAN

| Y vs X | n | X correct (%) | Y correct (%) | Y - X, pp (95% bootstrap) | 95% Wald | X only / Y only | McNemar p | Holm p | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B vs A | 1616 | 241 (14.91) | 219 (13.55) | -1.36 (-3.09, +0.43) | (-3.14, +0.42) | 119 / 97 | 0.1529 | 1.0000 | not supported |
| C vs A | 1616 | 241 (14.91) | 213 (13.18) | -1.73 (-3.40, -0.12) | (-3.35, -0.12) | 103 / 75 | 0.0427 | 0.3842 | not supported |
| D vs A | 1616 | 241 (14.91) | 202 (12.50) | -2.41 (-4.27, -0.56) | (-4.22, -0.61) | 131 / 92 | 0.0108 | 0.1077 | not supported |
| E vs A | 1616 | 241 (14.91) | 222 (13.74) | -1.18 (-2.91, +0.62) | (-2.91, +0.56) | 112 / 93 | 0.2086 | 1.0000 | not supported |
| C vs B | 1616 | 219 (13.55) | 213 (13.18) | -0.37 (-2.17, +1.49) | (-2.18, +1.44) | 114 / 108 | 0.7373 | 1.0000 | not supported |
| D vs B | 1616 | 219 (13.55) | 202 (12.50) | -1.05 (-3.03, +0.93) | (-2.93, +0.82) | 128 / 111 | 0.3007 | 1.0000 | not supported |
| E vs B | 1616 | 219 (13.55) | 222 (13.74) | +0.19 (-1.73, +2.04) | (-1.68, +2.05) | 117 / 120 | 0.8967 | 1.0000 | not supported |
| D vs C | 1616 | 213 (13.18) | 202 (12.50) | -0.68 (-2.54, +1.05) | (-2.46, +1.10) | 113 / 102 | 0.4953 | 1.0000 | not supported |
| E vs C | 1616 | 213 (13.18) | 222 (13.74) | +0.56 (-1.18, +2.29) | (-1.27, +2.38) | 109 / 118 | 0.5955 | 1.0000 | not supported |
| E vs D | 1616 | 202 (12.50) | 222 (13.74) | +1.24 (-0.19, +2.66) | (-0.21, +2.68) | 61 / 81 | 0.1105 | 0.8841 | not supported |

### tier 1, excluding SCAN

| Y vs X | n | X correct (%) | Y correct (%) | Y - X, pp (95% bootstrap) | 95% Wald | X only / Y only | McNemar p | Holm p | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B vs A | 4551 | 2576 (56.60) | 2250 (49.44) | -7.16 (-8.59, -5.71) | (-8.61, -5.71) | 741 / 415 | <0.0001 | <0.0001 | supported |
| C vs A | 4551 | 2576 (56.60) | 2480 (54.49) | -2.11 (-3.41, -0.73) | (-3.42, -0.79) | 515 / 419 | 0.0019 | 0.0056 | supported |
| D vs A | 4551 | 2576 (56.60) | 2665 (58.56) | +1.96 (+0.53, +3.36) | (+0.52, +3.39) | 512 / 601 | 0.0083 | 0.0083 | supported |
| E vs A | 4551 | 2576 (56.60) | 2744 (60.29) | +3.69 (+2.31, +5.10) | (+2.26, +5.12) | 472 / 640 | <0.0001 | <0.0001 | supported |
| C vs B | 4551 | 2250 (49.44) | 2480 (54.49) | +5.05 (+3.54, +6.64) | (+3.50, +6.61) | 544 / 774 | <0.0001 | <0.0001 | supported |
| D vs B | 4551 | 2250 (49.44) | 2665 (58.56) | +9.12 (+7.56, +10.70) | (+7.52, +10.71) | 498 / 913 | <0.0001 | <0.0001 | supported |
| E vs B | 4551 | 2250 (49.44) | 2744 (60.29) | +10.85 (+9.25, +12.55) | (+9.25, +12.46) | 471 / 965 | <0.0001 | <0.0001 | supported |
| D vs C | 4551 | 2480 (54.49) | 2665 (58.56) | +4.07 (+2.53, +5.52) | (+2.55, +5.58) | 529 / 714 | <0.0001 | <0.0001 | supported |
| E vs C | 4551 | 2480 (54.49) | 2744 (60.29) | +5.80 (+4.33, +7.21) | (+4.30, +7.30) | 482 / 746 | <0.0001 | <0.0001 | supported |
| E vs D | 4551 | 2665 (58.56) | 2744 (60.29) | +1.74 (+0.64, +2.86) | (+0.60, +2.87) | 308 / 387 | 0.0031 | 0.0061 | supported |

### all eight analogy benchmarks

| Y vs X | n | X correct (%) | Y correct (%) | Y - X, pp (95% bootstrap) | 95% Wald | X only / Y only | McNemar p | Holm p | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B vs A | 6167 | 2817 (45.68) | 2469 (40.04) | -5.64 (-6.86, -4.48) | (-6.81, -4.47) | 860 / 512 | <0.0001 | <0.0001 | supported |
| C vs A | 6167 | 2817 (45.68) | 2693 (43.67) | -2.01 (-3.10, -0.96) | (-3.07, -0.95) | 618 / 494 | 0.0002 | 0.0007 | supported |
| D vs A | 6167 | 2817 (45.68) | 2867 (46.49) | +0.81 (-0.42, +1.96) | (-0.35, +1.97) | 643 / 693 | 0.1800 | 0.1800 | not supported |
| E vs A | 6167 | 2817 (45.68) | 2966 (48.09) | +2.42 (+1.23, +3.58) | (+1.26, +3.57) | 584 / 733 | <0.0001 | 0.0002 | supported |
| C vs B | 6167 | 2469 (40.04) | 2693 (43.67) | +3.63 (+2.38, +4.90) | (+2.39, +4.88) | 658 / 882 | <0.0001 | <0.0001 | supported |
| D vs B | 6167 | 2469 (40.04) | 2867 (46.49) | +6.45 (+5.19, +7.77) | (+5.17, +7.73) | 626 / 1024 | <0.0001 | <0.0001 | supported |
| E vs B | 6167 | 2469 (40.04) | 2966 (48.09) | +8.06 (+6.83, +9.37) | (+6.77, +9.34) | 588 / 1085 | <0.0001 | <0.0001 | supported |
| D vs C | 6167 | 2693 (43.67) | 2867 (46.49) | +2.82 (+1.67, +4.04) | (+1.61, +4.03) | 642 / 816 | <0.0001 | <0.0001 | supported |
| E vs C | 6167 | 2693 (43.67) | 2966 (48.09) | +4.43 (+3.24, +5.66) | (+3.22, +5.63) | 591 / 864 | <0.0001 | <0.0001 | supported |
| E vs D | 6167 | 2867 (46.49) | 2966 (48.09) | +1.61 (+0.70, +2.58) | (+0.69, +2.52) | 369 / 468 | 0.0007 | 0.0014 | supported |

### controls (PIQA, COPA)

| Y vs X | n | X correct (%) | Y correct (%) | Y - X, pp (95% bootstrap) | 95% Wald | X only / Y only | McNemar p | Holm p | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B vs A | 1938 | 1380 (71.21) | 1277 (65.89) | -5.31 (-6.86, -3.77) | (-6.87, -3.76) | 173 / 70 | <0.0001 | <0.0001 | supported |
| C vs A | 1938 | 1380 (71.21) | 1370 (70.69) | -0.52 (-2.01, +0.88) | (-1.92, +0.89) | 102 / 92 | 0.5183 | 1.0000 | not supported |
| D vs A | 1938 | 1380 (71.21) | 1361 (70.23) | -0.98 (-2.22, +0.31) | (-2.26, +0.30) | 90 / 71 | 0.1558 | 0.7790 | not supported |
| E vs A | 1938 | 1380 (71.21) | 1351 (69.71) | -1.50 (-2.89, -0.10) | (-2.87, -0.12) | 107 / 78 | 0.0392 | 0.2355 | not supported |
| C vs B | 1938 | 1277 (65.89) | 1370 (70.69) | +4.80 (+3.04, +6.55) | (+3.04, +6.56) | 107 / 200 | <0.0001 | <0.0001 | supported |
| D vs B | 1938 | 1277 (65.89) | 1361 (70.23) | +4.33 (+2.68, +5.93) | (+2.69, +5.98) | 92 / 176 | <0.0001 | <0.0001 | supported |
| E vs B | 1938 | 1277 (65.89) | 1351 (69.71) | +3.82 (+2.12, +5.52) | (+2.09, +5.55) | 111 / 185 | <0.0001 | 0.0001 | supported |
| D vs C | 1938 | 1370 (70.69) | 1361 (70.23) | -0.46 (-1.86, +0.98) | (-1.93, +1.00) | 109 / 100 | 0.5801 | 1.0000 | not supported |
| E vs C | 1938 | 1370 (70.69) | 1351 (69.71) | -0.98 (-2.43, +0.46) | (-2.42, +0.46) | 111 / 92 | 0.2064 | 0.8254 | not supported |
| E vs D | 1938 | 1361 (70.23) | 1351 (69.71) | -0.52 (-1.60, +0.72) | (-1.71, +0.68) | 75 / 65 | 0.4470 | 1.0000 | not supported |

## 5. The external reference model and each condition (descriptive)

Questions both answer correctly, only Sol, only the condition. Different answering methods; no test.

| Aggregate | A: both / Sol only / A only | B: both / Sol only / B only | C: both / Sol only / C only | D: both / Sol only / D only | E: both / Sol only / E only |
|---|---:|---:|---:|---:|---:|
| conventional word-pair (SAT, U2, U4, Google, BATS) | 1891 / 1347 / 17 | 1665 / 1573 / 15 | 1778 / 1460 / 20 | 1988 / 1250 / 22 | 2093 / 1145 / 21 |
| narrative (ARN, AnaloBench) | 619 / 475 / 49 | 509 / 585 / 61 | 600 / 494 / 82 | 603 / 491 / 52 | 577 / 517 / 53 |
| SCAN | 188 / 714 / 53 | 180 / 722 / 39 | 162 / 740 / 51 | 161 / 741 / 41 | 175 / 727 / 47 |
| tier 1, excluding SCAN | 2510 / 1822 / 66 | 2174 / 2158 / 76 | 2378 / 1954 / 102 | 2591 / 1741 / 74 | 2670 / 1662 / 74 |
| all eight analogy benchmarks | 2698 / 2536 / 119 | 2354 / 2880 / 115 | 2540 / 2694 / 153 | 2752 / 2482 / 115 | 2845 / 2389 / 121 |
| controls (PIQA, COPA) | 1360 / 536 / 20 | 1257 / 639 / 20 | 1352 / 544 / 18 | 1340 / 556 / 21 | 1331 / 565 / 20 |

## 6. SLOG (exact match of the generated logical form)

| Split | n | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|---:|
| test (all; the split SLOG calls in-distribution) | 4046 | 0 (0.00) | 3964 (97.97) | 3983 (98.44) | 0 (0.00) | 3922 (96.94) |
| test: center_embed_2 | 22 | 0 | 18 | 22 | 0 | 13 |
| test: center_embed_4 | 21 | 0 | 13 | 17 | 0 | 5 |
| test: cp_4 | 20 | 0 | 6 | 8 | 0 | 4 |
| test: in_distribution | 3000 | 0 | 2986 | 2990 | 0 | 2975 |
| test: object_modifying_RC | 636 | 0 | 604 | 607 | 0 | 593 |
| test: pp_4 | 57 | 0 | 47 | 49 | 0 | 42 |
| test: wh_Q_simple_trans | 290 | 0 | 290 | 290 | 0 | 290 |
| gen (generalization split, all) | 17000 | 0 (0.00) | 4610 (27.12) | 4652 (27.36) | 0 (0.00) | 4055 (23.85) |
| gen: CP_3 | 1000 | 0 | 365 | 286 | 0 | 142 |
| gen: CP_5-12 | 1000 | 0 | 12 | 5 | 0 | 2 |
| gen: PP_3 | 1000 | 0 | 839 | 839 | 0 | 749 |
| gen: PP_5-12 | 1000 | 0 | 101 | 113 | 0 | 90 |
| gen: PP_modif_iobj | 1000 | 0 | 397 | 422 | 0 | 410 |
| gen: PP_modif_subj | 1000 | 0 | 0 | 2 | 0 | 0 |
| gen: Q_dobj_ditransV | 1000 | 0 | 468 | 475 | 0 | 400 |
| gen: Q_iobj_ditransV | 1000 | 0 | 282 | 93 | 0 | 138 |
| gen: Q_long_mv | 1000 | 0 | 519 | 577 | 0 | 371 |
| gen: Q_modified_NPs | 1000 | 0 | 200 | 223 | 0 | 193 |
| gen: Q_subj_active | 1000 | 0 | 977 | 949 | 0 | 973 |
| gen: Q_subj_passive | 1000 | 0 | 175 | 266 | 0 | 266 |
| gen: RC_iobj_extracted | 1000 | 0 | 0 | 0 | 0 | 11 |
| gen: RC_modif_iobj | 1000 | 0 | 275 | 402 | 0 | 310 |
| gen: RC_modif_subj | 1000 | 0 | 0 | 0 | 0 | 0 |
| gen: center_embed_3 | 1000 | 0 | 0 | 0 | 0 | 0 |
| gen: center_embed_5-12 | 1000 | 0 | 0 | 0 | 0 | 0 |

Logical-form metrics on the generalization split, where the evaluation wrote them beside the predictions:

| Metric | C | D | E |
|---|---:|---:|---:|
| micro_f1 | 78.90 | 0.00 | 75.05 |
| micro_precision | 80.58 | 0.00 | 75.39 |
| micro_recall | 77.29 | 0.00 | 74.71 |
| structural_equivalence | 52.06 | 0.00 | 45.79 |

### Paired comparisons on SLOG

The conditions trained on SLOG. Matched-pairs Wald interval; exact McNemar; Holm over the 3 pairs within one split.

| Split | Y vs X | n | X correct | Y correct | Y - X, pp (95% Wald) | X only / Y only | McNemar p | Holm p | |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| test | C vs B | 4046 | 3964 | 3983 | +0.47 (+0.14, +0.80) | 14 / 33 | 0.0079 | 0.0079 | supported |
| test | E vs B | 4046 | 3964 | 3922 | -1.04 (-1.46, -0.62) | 59 / 17 | <0.0001 | <0.0001 | supported |
| test | E vs C | 4046 | 3983 | 3922 | -1.51 (-1.96, -1.06) | 74 / 13 | <0.0001 | <0.0001 | supported |
| gen | C vs B | 17000 | 4610 | 4652 | +0.25 (-0.21, +0.70) | 749 / 791 | 0.2961 | 0.2961 | not supported |
| gen | E vs B | 17000 | 4610 | 4055 | -3.26 (-3.73, -2.80) | 1091 / 536 | <0.0001 | <0.0001 | supported |
| gen | E vs C | 17000 | 4652 | 4055 | -3.51 (-3.95, -3.08) | 1016 / 419 | <0.0001 | <0.0001 | supported |

## 7. Training records

### 7.1 Condition C

One training run in two stages. Stage 2 restored the saved state of stage 1 and continued it.

| Item | Record |
|---|---|
| Stage 1 | run `SLOG_FIM_convergence_v1/slog_interleaved_fim_early_stopping`: from the pretrained model to 5,000 SLOG updates |
| Stage 2 | run `interleaved_continuation_lr1e-4_seed42`: from the state of stage 1 at 5,000 SLOG updates to 10,000 |
| Restoration 1 | 2026-12-02T18:56:17+00:00, at 5,000 SLOG updates (6,249 updates in all), from the saved state of stage 1. SLOG development loss recomputed before the first update: 0.001129116; recorded when the state was saved: 0.001129. Weights `c718978b1d78739c7d2913d4a753fbfadf5000abc9f3d3141cf5a0d6e53c49db` |
| Restoration 2 | 2026-12-02T22:46:22+00:00, at 6,000 SLOG updates (7,499 updates in all), from the saved state of stage 2 itself. SLOG development loss recomputed before the first update: 0.000775582; recorded when the state was saved: 0.000775582. Weights `d2c52a297b9b77e87767932ffec7863d95d6c308ffec7200a074d02405236616` |
| Stopping rule | Early stopping on SLOG development loss was enforced up to 6,000 SLOG updates and did not trigger. From 6,000 on (2026-12-02T22:43:26+00:00) it was computed and recorded and not enforced, and the length was fixed at 10,000 SLOG updates. The rule was first met at 7,400 |
| End of training | 10,000 SLOG and 2,499 FIM updates, 12,499 in all; stop reason `capped_not_converged`; finished 2026-12-03T04:57:25+00:00 |
| Final checkpoint | `ckpt_S10000`, saved 2026-12-03T04:55:35+00:00; weights `eb71aa4d35e21900763484f4eeaa010a63a08f0eb92ce9aec2e37070ca9124c4`; SLOG development loss 0.000530; copy in the study's archive verified by checksum: yes |
| Evaluated weights are the final weights | analogy benchmarks and controls: yes (2026-12-03T05:05:17+00:00 to 2026-12-03T08:23:40+00:00); SLOG: yes (2026-12-03T11:42:35+00:00 to 2026-12-03T16:27:57+00:00) |
| Lowest SLOG development loss of the run | 0.000449 at 9,800 SLOG updates (weights `2fc9e4377cbb…`). That checkpoint is not the one evaluated |

### 7.2 Conditions D and E: what the training runs were given

| Run | Stream | Updates | Examples | Records in the file | Passes over the file | Source tokens | Target tokens | Truncated inputs / targets | Hours | Peak GPU MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D | analogy (corpus v2) | 2,500 | 40,000 | 9,456 | 4.2301 | 3,117,134 | 739,218 | 0 / 0 | 1.82 | 9,821 |
| D | FIM | 1,250 | 20,000 | 8,522 | 2.3469 | 3,628,844 | 369,545 | 0 / 0 | 1.57 | 12,300 |
| E | SLOG | 5,000 | 80,000 | 32,755 | 2.4424 | 1,843,172 | 6,533,480 | 0 / 0 | 3.67 | 9,623 |
| E | analogy (corpus v2) | 2,500 | 40,000 | 9,456 | 4.2301 | 3,117,134 | 739,218 | 0 / 0 | 1.81 | 9,821 |
| E | FIM | 1,250 | 20,000 | 8,522 | 2.3469 | 3,628,844 | 369,545 | 0 / 0 | 1.57 | 12,291 |

| Run | Pattern | Cycles done / planned | Total updates | Stopped because | Interruptions | Wall-clock hours | Final checkpoint | Evaluated weights are the final weights | Overlap check |
|---|---|---:|---:|---|---:|---:|---|---|---|
| D | `A,A,I` | 1250 / 1250 | 3,750 | budget_reached | 0 | 4.17 | `ckpt_C01250` | yes | pass, 0 prohibited |
| E | `S,S,A,S,S,A,I` | 1250 / 1250 | 8,750 | budget_reached | 0 | 8.66 | `ckpt_C01250` | yes | pass, 0 prohibited |

## 8. Validation during training (recorded, never used to choose anything)

### C, from the end of stage 1

| SLOG updates | FIM updates | SLOG dev loss | SLOG dev subset exact match | Held-out FIM loss | Held-out FIM exact match |
|---:|---:|---:|---:|---:|---:|
| 5,000 | 1,249 | 0.001129 | 0.979 | 1.1301 | 0.425 |
| 6,000 | 1,499 | 0.000776 | 0.979 | 1.1253 | 0.405 |
| 7,000 | 1,749 | 0.000748 | 0.988 | 1.1545 | 0.425 |
| 7,500 | 1,874 | 0.000572 | 0.990 | 1.1659 | 0.405 |
| 8,000 | 1,999 | 0.000579 | 0.984 | 1.1739 | 0.420 |
| 9,000 | 2,249 | 0.000608 | 0.988 | 1.2278 | 0.410 |
| 10,000 | 2,499 | 0.000530 | 0.986 | 1.2282 | 0.400 |

### D

| Cycles | Analogy validation loss | Analogy validation exact match | Held-out FIM loss | Held-out FIM exact match | SLOG dev loss | SLOG dev subset exact match |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.7804 |  | 1.0829 |  |  |  |
| 125 | 0.6333 |  | 1.1072 |  |  |  |
| 250 | 0.6167 | 0.669 | 1.1058 | 0.430 |  |  |
| 375 | 0.6200 |  | 1.1146 |  |  |  |
| 500 | 0.6127 | 0.668 | 1.1031 | 0.430 |  |  |
| 625 | 0.6281 |  | 1.1122 |  |  |  |
| 750 | 0.6422 | 0.693 | 1.1249 | 0.420 |  |  |
| 875 | 0.6301 |  | 1.1351 |  |  |  |
| 1000 | 0.6690 | 0.688 | 1.1363 | 0.435 |  |  |
| 1125 | 0.6671 |  | 1.1481 |  |  |  |
| 1250 | 0.7321 | 0.701 | 1.1747 | 0.420 |  |  |

### E

| Cycles | Analogy validation loss | Analogy validation exact match | Held-out FIM loss | Held-out FIM exact match | SLOG dev loss | SLOG dev subset exact match |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.7804 |  | 1.0829 |  | 2.1357 |  |
| 125 | 0.6377 |  | 1.1217 |  |  |  |
| 250 | 0.6239 | 0.703 | 1.1426 | 0.440 | 0.0053 | 0.903 |
| 375 | 0.6226 |  | 1.1493 |  |  |  |
| 500 | 0.6245 | 0.682 | 1.1213 | 0.455 | 0.0028 | 0.950 |
| 625 | 0.6438 |  | 1.1479 |  |  |  |
| 750 | 0.6527 | 0.697 | 1.1549 | 0.440 | 0.0020 | 0.968 |
| 875 | 0.6433 |  | 1.1499 |  |  |  |
| 1000 | 0.6900 | 0.679 | 1.1503 | 0.435 | 0.0024 | 0.933 |
| 1125 | 0.6974 |  | 1.1692 |  |  |  |
| 1250 | 0.7594 | 0.707 | 1.1745 | 0.430 | 0.0011 | 0.978 |

### Held-out FIM at the evaluated checkpoints

The same 200 held-out instruction examples in the three conditions trained with FIM; exact match.

| Condition | Correct / n | cot | dialog | flan2021 | niv2 | t0 |
|---|---:|---:|---:|---:|---:|---:|
| C | 80 / 200 | 0 / 13 | 0 / 4 | 37 / 87 | 11 / 46 | 32 / 50 |
| D | 84 / 200 | 0 / 13 | 0 / 4 | 35 / 87 | 11 / 46 | 38 / 50 |
| E | 86 / 200 | 0 / 13 | 0 / 4 | 37 / 87 | 12 / 46 | 37 / 50 |

### Analogy validation by source and task, final checkpoints of D and E

Loss: teacher-forced cross-entropy per target token (before training -> final). Exact match only where the answer is unique.

| Group | Examples | D loss | D exact match | E loss | E exact match |
|---|---:|---:|---:|---:|---:|
| AnalogyKB/completion | 40 | 3.194 -> 3.991 | 0 / 20 | 3.194 -> 3.997 | 0 / 20 |
| AnalogyKB/recognition | 350 | 1.583 -> 0.189 | 193 / 350 | 1.583 -> 0.228 | 196 / 350 |
| E-KAR/explanation | 54 | 1.919 -> 0.944 |  | 1.919 -> 0.983 |  |
| E-KAR/recognition | 57 | 2.299 -> 0.291 | 32 / 57 | 2.299 -> 0.276 | 35 / 57 |
| ProPara-Logy/explanation | 27 | 1.812 -> 0.240 |  | 1.812 -> 0.247 |  |
| ProPara-Logy/recognition | 32 | 2.321 -> 0.002 | 32 / 32 | 2.321 -> 0.000 | 32 / 32 |
| StoryAnalogy/generation | 219 | 2.708 -> 1.864 |  | 2.708 -> 1.914 |  |
| StoryAnalogy/recognition | 221 | 0.793 -> 0.001 | 220 / 221 | 0.793 -> 0.002 | 218 / 221 |

## 9. Inputs

The published records this file was computed from. The SLOG and reference-model files are reduced copies without benchmark text.

| File | SHA-256 |
|---|---|
| `15_results/records/analysis/full_program_analogy_comparison/2026-12-06_six_conditions/tables/per_question.csv` | `02a1a2b4a789e79bb170fad2a63990f808cb96d7b54196db233771eb619e1d25` |
| `15_results/records/analysis/full_program_analogy_comparison/2026-12-06_six_conditions/summary.json` | `e7066ee0b5720473302120d4f959dfefd4226d7b9b418b8b2df699e06424cbf4` |
| `15_results/records/experiments/external_reference_gpt_6_1_sol/predictions.main.jsonl` | `84193ae56a41446ffca907ce5afd83b39db3975a0d22f50b1dbbb1b8bec2d5e9` |
| `15_results/records/experiments/pretrained_baseline/flan_t5_large/2026-12-02_slog_zero_shot/evaluations/semantic_parsing/slog/test.summary.json` | `f4a4fb0974325ac7f1fb861900b67726791a6c94c4da2e5dfecbdf38b142f239` |
| `15_results/records/experiments/pretrained_baseline/flan_t5_large/2026-12-02_slog_zero_shot/evaluations/semantic_parsing/slog/test.predictions.jsonl` | `fbf7959029fbcc895fd359987a9056ba4d909dbe825da75b7d6b7c6fc349aac8` |
| `15_results/records/experiments/pretrained_baseline/flan_t5_large/2026-12-02_slog_zero_shot/evaluations/semantic_parsing/slog/gen.summary.json` | `de136ef70bfe7ac349376793c070e4d9df252f529d699e877648c978df99e5b0` |
| `15_results/records/experiments/pretrained_baseline/flan_t5_large/2026-12-02_slog_zero_shot/evaluations/semantic_parsing/slog/gen.predictions.jsonl` | `d224430113d1df1e50716a65ef5022090cc4d5ae1d3f9650b6f089ba45a3ce62` |
| `15_results/records/experiments/slog_fim_convergence_v1/slog_no_fim_early_stopping/evaluations/semantic_parsing/slog/test.summary.json` | `e2a849b79da9e6caddeb91eed1a91b0ebfc1d930c29b2b248684ff1f55891690` |
| `15_results/records/experiments/slog_fim_convergence_v1/slog_no_fim_early_stopping/evaluations/semantic_parsing/slog/test.predictions.jsonl` | `69b984bbbf631301c68a06a7bf76130834e30b363a9ba606e30f81ea71b1b04c` |
| `15_results/records/experiments/slog_fim_convergence_v1/slog_no_fim_early_stopping/evaluations/semantic_parsing/slog/gen.summary.json` | `f4d2e78baab178696920413fcd45221fe930021ff75df62963843b0425dd346b` |
| `15_results/records/experiments/slog_fim_convergence_v1/slog_no_fim_early_stopping/evaluations/semantic_parsing/slog/gen.predictions.jsonl` | `c2a9988ece393cdde95e221dad79520b47ac376b9e24bd84463f7c7d2f57b87e` |
| `15_results/records/experiments/slog_fim_convergence_v2/evaluations/interleaved_continuation_lr1e-4_seed42/S10000/slog/test.summary.json` | `5d9ea5bc7bedfed732a984751f34b1afdf621fc11fffb1c8bc5273c94cae6552` |
| `15_results/records/experiments/slog_fim_convergence_v2/evaluations/interleaved_continuation_lr1e-4_seed42/S10000/slog/test.predictions.jsonl` | `01bc6983943ebb63ab2ea4e1848576dd4d47b7c5713ed017317484f7e9c7e884` |
| `15_results/records/experiments/slog_fim_convergence_v2/evaluations/interleaved_continuation_lr1e-4_seed42/S10000/slog/gen.summary.json` | `ccb7260b04e7edaf84d05c901ff815e2fe1ae9746284b7f35bba8b63d360c46e` |
| `15_results/records/experiments/slog_fim_convergence_v2/evaluations/interleaved_continuation_lr1e-4_seed42/S10000/slog/gen.predictions.jsonl` | `e4633c5f6b851d6cc3da061a5df67e7f6ed28da1fa2d94d339bc0aab914a8f49` |
| `15_results/records/experiments/analogy_conditions_d_e/evaluations/condition_d_lr1e-4_seed42/final/slog/test.summary.json` | `2571d8b8f02441e9d76c698f20bfeac9f49e82948916aeec1476ff247c4cada6` |
| `15_results/records/experiments/analogy_conditions_d_e/evaluations/condition_d_lr1e-4_seed42/final/slog/test.predictions.jsonl` | `fbf7959029fbcc895fd359987a9056ba4d909dbe825da75b7d6b7c6fc349aac8` |
| `15_results/records/experiments/analogy_conditions_d_e/evaluations/condition_d_lr1e-4_seed42/final/slog/gen.summary.json` | `f84e0a1286ef7c2255f585a5aa31bf53d4c4b98d2d2f55d4c063be0d47992336` |
| `15_results/records/experiments/analogy_conditions_d_e/evaluations/condition_d_lr1e-4_seed42/final/slog/gen.predictions.jsonl` | `d224430113d1df1e50716a65ef5022090cc4d5ae1d3f9650b6f089ba45a3ce62` |
| `15_results/records/experiments/analogy_conditions_d_e/evaluations/condition_e1_lr1e-4_seed42/final/slog/test.summary.json` | `14044cf533e9b05016519636b50f4913404651101911c11ef1f6d59958d5f68d` |
| `15_results/records/experiments/analogy_conditions_d_e/evaluations/condition_e1_lr1e-4_seed42/final/slog/test.predictions.jsonl` | `51ba7b1a043e80d4ba140a57cbb13111348e06627d62c570258446aa3cbe70dd` |
| `15_results/records/experiments/analogy_conditions_d_e/evaluations/condition_e1_lr1e-4_seed42/final/slog/gen.summary.json` | `fd3a6b0d57f5ed5d3c920b3961119e98374325e040210892e8aa95131b9b0d16` |
| `15_results/records/experiments/analogy_conditions_d_e/evaluations/condition_e1_lr1e-4_seed42/final/slog/gen.predictions.jsonl` | `8d75dd1c47774e4485e7ad5f13c47fd754b544ae2c1ba7901bd97dea107dcbb0` |
| `15_results/records/experiments/slog_fim_convergence_v2/summary_report/continuation_record.json` | `af88ff7bec0771e5ba905a6f8ad2b26668713bbd3267abbf8d4becfebfeba064` |
| `15_results/records/experiments/slog_fim_convergence_v2/evaluations/interleaved_continuation_lr1e-4_seed42/S10000/eval_record.analogy.json` | `a7886efb8d31b2d1807efccbbeab375e54b67e7da56c73c57534e59b60be4da4` |
| `15_results/records/experiments/slog_fim_convergence_v2/evaluations/interleaved_continuation_lr1e-4_seed42/S10000/eval_record.slog.json` | `2a07b11cc9273fd52ef0d5aa148a4d62ef49bb19f367f8b2e535f86a486c0ea6` |
| `15_results/records/experiments/analogy_conditions_d_e/training/condition_d_lr1e-4_seed42/run_summary.json` | `faf4a653c11fdb6405d95ad6183b33d7b346dba925ed8a102e3765d44f1c41e8` |
| `15_results/records/experiments/analogy_conditions_d_e/training/condition_d_lr1e-4_seed42/history.json` | `650963f95831fb5fbc5913632b83ecd64a61450a6186092ced5beb7fca734c98` |
| `15_results/records/experiments/analogy_conditions_d_e/training/condition_d_lr1e-4_seed42/checkpoint_manifest.json` | `818d69f8902309b4af11208ef0cdf60a98f7f9d463d81fdbe27d96f98b4a8a43` |
| `15_results/records/experiments/analogy_conditions_d_e/training/condition_e1_lr1e-4_seed42/run_summary.json` | `3f6788806502e31d779f09bdd865704435e4c77ed5a9452d5be9f6a1c29c0f51` |
| `15_results/records/experiments/analogy_conditions_d_e/training/condition_e1_lr1e-4_seed42/history.json` | `6c84fd2577118538b05a72695e433e3612a1d5af3ceceefaa25d4442e0e4a983` |
| `15_results/records/experiments/analogy_conditions_d_e/training/condition_e1_lr1e-4_seed42/checkpoint_manifest.json` | `4b8be9b8efa9cd468b10cf50ce644a2ce224f61f99af804eaec8a851e855ca8f` |
| `15_results/records/experiments/analogy_conditions_d_e/evaluations/condition_d_lr1e-4_seed42/final/eval_record.analogy.json` | `bae6e06693a111bf53b226dbe0a525516de4628943258e704642d0cc821b74e3` |
| `15_results/records/experiments/analogy_conditions_d_e/evaluations/condition_e1_lr1e-4_seed42/final/eval_record.analogy.json` | `8e8e6cb51162f28e4af96fec0d4ab6ab4e6ec6386c0981e275829848c5519079` |
