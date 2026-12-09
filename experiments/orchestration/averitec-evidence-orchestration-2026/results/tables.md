Table 2. Results on the 300 held-out claims

| Condition | Accuracy | Macro-F1 | Ev2R recall | AVeriTeC-Ev2R | Tokens per claim | Median episode, s |
|:--|--:|--:|--:|--:|--:|--:|
| L1 fixed procedure | 0.607 | 0.430 | 0.445 | 0.297 | 37k | 360 |
| L2 free agent | 0.677 | 0.477 | 0.476 | 0.327 | 57k | 340 |
| L3 graph agent | 0.660 | 0.403 | 0.501 | 0.343 | 106k | 600 |
| L2 base, same-server rerun | 0.640 | 0.393 | 0.470 | 0.300 | – | 362 |
| L2 + shared adapter | 0.677 | 0.429 | 0.529 | 0.387 | – | 221 |
| L2 + per-role adapters | 0.670 | 0.407 | 0.501 | 0.367 | – | 219 |
| C0, claim only | 0.617 | | | | | |
| Always Refuted | 0.613 | | | | | |

Table 3. Paired differences with 95% bootstrap intervals; bold in the article: the interval excludes zero

| Contrast | Accuracy | Macro-F1 | AVeriTeC-Ev2R | Ev2R recall |
|:--|:--|:--|:--|:--|
| L2 − L1 | **+0.070** [0.023, 0.117] | +0.048 [−0.024, 0.118] | +0.030 [−0.027, 0.087] | +0.031 [−0.007, 0.069] |
| L3 − L1 | **+0.053** [0.007, 0.100] | −0.026 [−0.089, 0.037] | +0.047 [−0.007, 0.103] | **+0.056** [0.017, 0.095] |
| L3 − L2 | −0.017 [−0.063, 0.030] | **−0.074** [−0.135, −0.012] | +0.017 [−0.043, 0.073] | +0.024 [−0.012, 0.060] |
| shared − L2 | 0.000 [−0.050, 0.050] | −0.048 [−0.127, 0.032] | **+0.060** [0.003, 0.117] | **+0.053** [0.019, 0.088] |
| per-role − L2 | −0.007 [−0.053, 0.040] | **−0.070** [−0.136, −0.004] | +0.040 [−0.020, 0.100] | +0.025 [−0.013, 0.063] |
| shared − per-role | +0.007 [−0.040, 0.053] | +0.022 [−0.041, 0.088] | +0.020 [−0.033, 0.073] | +0.028 [−0.007, 0.063] |
| shared − rerun | +0.037 [−0.010, 0.087] | +0.036 [−0.030, 0.103] | **+0.087** [0.030, 0.143] | **+0.059** [0.027, 0.091] |
| per-role − rerun | +0.030 [−0.017, 0.077] | +0.014 [−0.040, 0.067] | **+0.067** [0.010, 0.123] | +0.031 [−0.006, 0.068] |
| rerun − L2 | −0.037 [−0.077, 0.007] | **−0.084** [−0.145, −0.024] | −0.027 [−0.077, 0.023] | −0.006 [−0.040, 0.028] |
| L2 − C0 | +0.060 [0.000, 0.123] | – | – | – |
| L2 − always Refuted | +0.063 [−0.003, 0.130] | – | – | – |
| shared − C0 | +0.060 [−0.003, 0.123] | – | – | – |

Claims right only under the first : only under the second condition

| Contrast | Accuracy | AVeriTeC-Ev2R |
|:--|--:|--:|
| L2 − L1 | 37:16 | 44:35 |
| L3 − L1 | 35:19 | 44:30 |
| L3 − L2 | 22:27 | 42:37 |
| shared − L2 | 29:29 | 47:29 |
| per-role − L2 | 25:27 | 46:34 |
| shared − per-role | 26:24 | 36:30 |
| shared − rerun | 33:22 | 50:24 |
| per-role − rerun | 31:22 | 48:28 |
| rerun − L2 | 15:26 | 26:34 |
| L2 − C0 | 57:39 | – |
| L2 − always Refuted | 64:45 | – |
| shared − C0 | 56:38 | – |

Tests of Table 3: two-sided p-value (Holm over all cells)

| Contrast | Accuracy | Macro-F1 | AVeriTeC-Ev2R | Ev2R recall |
|:--|:--|:--|:--|:--|
| L2 − L1 | 0.005 (0.198) | 0.200 (1.000) | 0.368 (1.000) | 0.111 (1.000) |
| L3 − L1 | 0.040 (1.000) | 0.466 (1.000) | 0.130 (1.000) | 0.006 (0.206) |
| L3 − L2 | 0.568 (1.000) | 0.029 (0.944) | 0.653 (1.000) | 0.193 (1.000) |
| shared − L2 | 1.000 (1.000) | 0.284 (1.000) | 0.050 (1.000) | 0.003 (0.118) |
| per-role − L2 | 0.890 (1.000) | 0.087 (1.000) | 0.219 (1.000) | 0.197 (1.000) |
| shared − per-role | 0.888 (1.000) | 0.530 (1.000) | 0.539 (1.000) | 0.115 (1.000) |
| shared − rerun | 0.177 (1.000) | 0.297 (1.000) | 0.003 (0.125) | 0.001 (0.031) |
| per-role − rerun | 0.272 (1.000) | 0.640 (1.000) | 0.029 (0.944) | 0.117 (1.000) |
| rerun − L2 | 0.117 (1.000) | 0.007 (0.252) | 0.366 (1.000) | 0.733 (1.000) |
| L2 − C0 | 0.082 (1.000) | – | – | – |
| L2 − always Refuted | 0.084 (1.000) | – | – | – |
| shared − C0 | 0.079 (1.000) | – | – | – |

Primary accuracy contrasts, Holm over the four

| Contrast | p | Holm-adjusted p |
|:--|--:|--:|
| L2 − L1 | 0.005 | 0.022 |
| L3 − L1 | 0.040 | 0.121 |
| per-role − L2 | 0.890 | 1.000 |
| shared − L2 | 1.000 | 1.000 |

Loss types of wrong verdicts and the gold-question funnel on the 300 held-out claims

| Loss type of a wrong verdict | L1 | L2 | L3 | rerun | shared | per-role |
|:--|--:|--:|--:|--:|--:|--:|
| No final (invalid output) | 7 | 3 | 4 | 3 | 1 | 7 |
| Submitted Not Enough Evidence | 46 | 28 | 15 | 34 | 28 | 18 |
| Gold evidence present (Ev2R > 0.5), wrong verdict | 8 | 10 | 20 | 10 | 16 | 15 |
| Gold page never in the visible results | 34 | 44 | 46 | 47 | 40 | 46 |
| Gold page in the results, not read | 8 | 1 | 3 | 1 | 5 | 3 |
| Gold page read, evidence not carried into the final | 15 | 11 | 14 | 13 | 7 | 10 |
| Wrong verdicts | 118 | 97 | 102 | 108 | 97 | 99 |
| Gold questions surfaced / read / cited (of 595) | 164/85/68 | 103/93/68 | 134/111/82 | 95/89/70 | 97/70/63 | 100/78/64 |

Fig. 4 values. Thinking per role of the free agent: calls per episode; median thinking tokens per call; share of calls at the budget

| Condition | Agent (2,048) | Extractor (1,024) | Finalizer (4,096) |
|:--|:--|:--|:--|
| L2 base | 8.2; 2,049; 78% | 8.7; 1,025; 100% | 1.0; 3,743; 44% |
| rerun | 8.1; 2,049; 79% | 8.3; 1,025; 100% | 1.0; 3,731; 43% |
| shared | 6.6; 2,049; 74% | 5.6; 222; 0% | 1.0; 509; 0% |
| per-role | 6.5; 2,049; 69% | 5.6; 216; 0% | 1.0; 517; 0% |

Table 4. Six visible results against all 50 with snippets on the 100 development claims

| Level, visible results | Accuracy | Ev2R recall | Claims with gold page in results | Gold questions read | Median input tokens | Median episode, s |
|:--|--:|--:|--:|--:|--:|--:|
| L2, 6 | 0.690 | 0.389 | 25 | 30 | 18.7k | 335 |
| L2, 50 | 0.740 | 0.484 | 54 | 37 | 39.3k | 425 |
| L3, 6 | 0.700 | 0.497 | 30 | 35 | 38.3k | 489 |
| L3, 50 | 0.690 | 0.421 | 68 | 35 | 174.4k | 1057 |

Differences 50 − 6 on the development claims, cited in the text; bold: the interval excludes zero

| Level | Accuracy | Ev2R recall |
|:--|:--|:--|
| L2 | +0.050 [−0.030, 0.130] | **+0.095** [0.025, 0.164] |
| L3 | −0.010 [−0.090, 0.060] | **−0.076** [−0.146, −0.008] |
