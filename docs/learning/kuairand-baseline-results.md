# KuaiRand-Pure baseline validation

E1 ran on the full and development preparations from the official Pure release. The full run used `is_click`, a ranking cutoff of 10, a 3-day decay half-life, 100 neighbors per item, a 60-minute training-label gap, and random seeds 42, 123 and 2024. The gap excluded 1,211 training rows from supervision. After collapsing 970 agreeing variants and dropping a conflicting exposure key, the fit used 525,259 positive events. [Validation protocol](../decisions/0002-matched-baseline-validation.md).

## Full validation results

| Model | Standard Recall@10 | Standard NDCG@10 | Randomized Recall@10 | Randomized NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Random, seed 42 | 0.001102 | 0.000528 | 0.001061 | 0.000582 |
| Random, seed 123 | 0.001309 | 0.000676 | 0.001271 | 0.000646 |
| Random, seed 2024 | 0.001392 | 0.000757 | 0.001310 | 0.000713 |
| Popularity | 0.032164 | 0.019466 | 0.002350 | 0.001142 |
| Decayed popularity | 0.043438 | 0.024751 | 0.002307 | 0.001134 |
| Item–item CF | 0.054446 | 0.030654 | 0.002447 | 0.001243 |

CF had the highest observed Recall@10 and NDCG@10 in each regime. The differences were much smaller on randomized exposures. Time decay increased both observed standard metrics relative to global popularity. The randomized point estimates did not show the same pattern. The comparisons are descriptive and use logged positives from a restricted pool. Paired uncertainty and final test evaluation remain pending.

## Candidate support and cohorts

The nine daily candidate sets ranged from 7,538 to 7,546 eligible items and were shared by all models and both regimes. Candidate pairs count eligible query–item combinations, including queries filtered out of ranking metrics when they lack an eligible positive.

| Regime | User-day queries | Scored queries | Candidate pairs across scored queries | Observed positive items | Eligible positive items | Eligible cold-item positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 82,801 | 48,794 | 368,010,752 | 71,279 | 71,274 | 4 |
| Randomized | 88,731 | 33,017 | 249,036,746 | 67,253 | 66,875 | 37 |

Counts of positive items are summed over user-day queries. Cold items were absent from the standard training exposures. There were 9 observed cold-item positives in standard validation and 415 in randomized validation, including the eligible ones above.

| Regime | Training-history cohort | All queries | Scored queries | CF Recall@10 | CF NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Cold user | 1,319 | 885 | 0.088612 | 0.052333 |
| Standard | Exposed, no mature positive | 1,217 | 527 | 0.080212 | 0.047555 |
| Standard | With mature positives | 80,265 | 47,382 | 0.053521 | 0.030061 |
| Randomized | Cold user | 1,883 | 798 | 0.001984 | 0.000867 |
| Randomized | Exposed, no mature positive | 2,043 | 609 | 0.002791 | 0.001500 |
| Randomized | With mature positives | 84,805 | 31,610 | 0.002452 | 0.001248 |

The CF metrics for the two cohorts without mature positives match global popularity within each regime because they use its fallback. Differences across cohorts may reflect exposure and activity differences.

## Reproduce

Run `readams baselines` with the full dataset preparation and the documented defaults. The full CPU run elapsed 101.43 s with 406,528 KiB peak process RSS on an AMD Ryzen 7 6800HS under WSL2, using Python 3.12.3, NumPy 2.5.5, pandas 3.1.2 and SciPy 1.18.1. The full JSON report SHA-256 is `a5bde4328820272e392451a2071f64c417c726669fbce036b571daa4ed3fd097`. Two development runs produced byte-identical JSON and scored 970 standard and 532 randomized queries. The development report SHA-256 is `f048a4ac3279a637d1f9e7cd0a2a9c436b926f05b2ff1b90a2a81c89450deb29`. [Commands](../../README.md).
