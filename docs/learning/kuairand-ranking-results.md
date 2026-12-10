# KuaiRand-Pure LightGBM ranking validation

The CPU reference used the official full preparation, seed 42, the early tower's 6,842 indexed items, and exact top-1,000 retrieval. Both objectives used 80 rounds, 15 leaves, a minimum of eight rows per leaf and learning rate 0.05. Times are UTC+08:00. [Protocol and feature definitions](../decisions/0006-exposure-supported-ranking.md).

| Stage | Time interval in 2022 |
| --- | --- |
| Retriever fit | Before April 13 00:00, with a one-hour label gap |
| Retriever checkpoint selection | April 13 00:00 to April 15 00:00 |
| Ranker fit labels | April 15 01:00 to April 21 23:00 |
| Ranker validation | April 22 00:00 to May 1 00:00 |

## Candidate support

All counts use the first resolved label per item in a user–surface–day window. Candidate inclusion is retrieved observed positives divided by all observed positives in that partition.

| Split | Observed item-window rows | Retrieved labeled rows | Observed positive inclusion | Mixed windows | Rows in mixed windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard train | 242,429 | 88,181 | 38.52% | 8,302 | 29,546 |
| Standard validation | 157,425 | 51,620 | 34.80% | 3,558 | 9,788 |
| Randomized validation | 401,047 | 51,726 | 15.69% | 3,891 | 13,444 |

The standard and randomized validation sets had 40,479 and 30,880 windows with retrieved labels. Of those, 32,917 and 20,447 were singleton windows. The median retrieved group had one item in each regime. Mixed-window metrics therefore describe a selected subset of the replay. The report distinguishes rows missing from the index, rows outside top-1,000 and exclusions due to exposure resolution.

## Full validation

| Regime | Model | Recall@3 | NDCG@3 | Recall@10 | NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Retrieval | 0.937876 | 0.778038 | 0.999159 | 0.805362 |
| Standard | Pointwise | 0.944952 | 0.807839 | 0.998990 | 0.831668 |
| Standard | LambdaMART | 0.944405 | 0.805515 | 0.998990 | 0.829524 |
| Randomized | Retrieval | 0.870812 | 0.708201 | 0.996946 | 0.764133 |
| Randomized | Pointwise | 0.884767 | 0.725052 | 0.998514 | 0.774697 |
| Randomized | LambdaMART | 0.881599 | 0.722596 | 0.998120 | 0.773662 |

Both rankers increased observed NDCG in the full mixed windows, with pointwise slightly ahead of LambdaMART. Recall@10 was close to saturation for these short supported groups. Pointwise AUC and log loss on all retrieved labeled rows were **0.695615 and 0.646453** on standard validation and **0.595416 and 0.704989** on randomized validation. The positive rates for those rows were 48.06% and 20.40%, respectively. The results are descriptive and conditional on the logged support. Paired uncertainty and final test evaluation remain pending.

## Development width sensitivity

| Candidate width | Training mixed windows | Standard validation mixed windows | Randomized validation mixed windows | Standard NDCG@10 retrieval / pointwise / LambdaMART | Randomized NDCG@10 retrieval / pointwise / LambdaMART |
| --- | ---: | ---: | ---: | --- | --- |
| 1,000 | 131 | 67 | 88 | 0.786479 / 0.788972 / 0.820086 | 0.740799 / 0.761512 / 0.747228 |
| 300 | 27 | 17 | 15 | 0.792883 / 0.785660 / 0.764647 | 0.761101 / 0.719039 / 0.694434 |

Reducing width changed the training and validation cohorts. Standard observed-positive inclusion fell from 31.87% to 12.37%, and randomized inclusion fell from 15.01% to 4.79%. Both rankers trailed retrieval among the remaining mixed validation windows at width 300. Compare arms within a width. Across-width changes include changes in support.

## Reproduce

The full ranking command ran in 133.95 seconds and used 1,004,728 KiB peak process RSS on an AMD Ryzen 7 6800HS under WSL2. It used one configured CPU thread for PyTorch, FAISS and LightGBM, with Python 3.12.3, LightGBM 4.7.0, FAISS 1.16.1 and PyTorch 2.14.0+cpu. The timing includes replay, feature construction, training and evaluation. A repeated development run reproduced both model files and its report byte for byte. [Commands](../../README.md).

| Local run | Report SHA-256 |
| --- | --- |
| `data/experiments/m6-full-ranking` | `316d576e2ebf07973379026cd9d09178c7afa1e9f634a8ac03ebbdc76574f382` |
| `data/experiments/m6-dev-ranking` | `8ff72060dcf30016f8b8fbfd7a27cddfc150a1529d06290a65909fffd0a4725b` |
| `data/experiments/m6-dev-width300` | `87959c8d0106f3db06a3e8dfddb557e50253f8c9613e79128be77d2e99e3c9c5` |
