# KuaiRand-Pure matrix factorization validation

The full comparison used `is_click`, a 60-minute training-label gap, 24 factors, six ALS iterations and six BPR epochs, with seeds 42, 123 and 2024. ALS used confidence scale 20 and L2 regularization 0.1. BPR used learning rate 0.05, L2 regularization 0.01 and minibatches of 512. The evaluation reproduced the M2 input hashes, daily candidate counts, cohort and support counts, and metrics for the existing baselines. It scored 48,794 standard and 33,017 randomized user-day queries, with 7,538–7,546 eligible candidates per day. [M2 comparison](kuairand-baseline-results.md) · [Factorization protocol](../decisions/0003-implicit-feedback-factorization.md).

## Full validation

Stochastic model rows give the arithmetic mean of the three runs. Popularity, time decay, and item–item CF are deterministic.

| Model | Standard Recall@10 | Standard NDCG@10 | Randomized Recall@10 | Randomized NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Random | 0.001268 | 0.000653 | 0.001214 | 0.000647 |
| Popularity | 0.032164 | 0.019466 | 0.002350 | 0.001142 |
| Decayed popularity | 0.043438 | 0.024751 | 0.002307 | 0.001134 |
| Item–item CF | 0.054446 | 0.030654 | 0.002447 | 0.001243 |
| Implicit ALS | 0.047296 | 0.023236 | 0.001908 | 0.000947 |
| BPR with exposed negatives | 0.013871 | 0.007290 | 0.002240 | 0.001208 |
| BPR with sampled unobserved items | 0.040542 | 0.022128 | 0.002423 | 0.001214 |

| Factorization arm | Seed | Standard Recall@10 | Standard NDCG@10 | Randomized Recall@10 | Randomized NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Implicit ALS | 42 | 0.046716 | 0.023064 | 0.001896 | 0.000884 |
| Implicit ALS | 123 | 0.047094 | 0.023069 | 0.001940 | 0.000948 |
| Implicit ALS | 2024 | 0.048078 | 0.023577 | 0.001889 | 0.001011 |
| BPR, exposed | 42 | 0.014950 | 0.007822 | 0.002187 | 0.001134 |
| BPR, exposed | 123 | 0.013902 | 0.007425 | 0.002526 | 0.001424 |
| BPR, exposed | 2024 | 0.012760 | 0.006623 | 0.002008 | 0.001066 |
| BPR, unobserved | 42 | 0.040365 | 0.021981 | 0.002543 | 0.001267 |
| BPR, unobserved | 123 | 0.043856 | 0.024381 | 0.002498 | 0.001215 |
| BPR, unobserved | 2024 | 0.037404 | 0.020022 | 0.002227 | 0.001160 |

Item–item CF had the highest mean Recall@10 and NDCG@10 in both regimes. Among the factorization arms, ALS had the highest standard NDCG@10 and BPR with sampled unobserved items had the highest randomized mean NDCG@10. The mean randomized NDCG@10 values for the two BPR arms were close and their seed-level ranges overlapped. These are descriptive results on logged validation support with fixed initial hyperparameters.

## Training support

| Factorization arm | Fitted users | Fitted items | Positive anchors per epoch | Pairs per epoch |
| --- | ---: | ---: | ---: | ---: |
| Implicit ALS | 25,433 | 7,130 | — | — |
| BPR, exposed | 23,678 | 7,506–7,507 | 525,259 | 471,544 |
| BPR, unobserved | 25,433 | 7,537–7,538 | 525,259 | 525,258 |

The BPR comparison includes a difference in anchor and item support. A check of the first development epoch across all three seeds independently verified prior catalogue eligibility and exposure provenance for 29,229 exposed pairs and 32,397 unobserved pairs. On development data the fits used 9,743 exposed pairs and 10,799 unobserved pairs per epoch and scored 970 standard and 532 randomized validation queries.

## Reproduce

The full CPU run elapsed 220.18 s and used 566,260 KiB peak process RSS on an AMD Ryzen 7 6800HS under WSL2, with Python 3.12.3, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, and one configured OpenBLAS and OpenMP thread. The full JSON SHA-256 is `75ec251c3c208c5b31e2e862cb2f8ae4645a1eecfc7ac555400a17a0134a24eb`. Repeated development reports were byte-identical, with SHA-256 `def59caae318b5f0c7565597f4ee50914c1d4893cc8ede0a3b02fd3e0ad43127`. [Commands](../../README.md).
