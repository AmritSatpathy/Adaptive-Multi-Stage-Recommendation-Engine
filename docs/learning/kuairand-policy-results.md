# KuaiRand-Pure adaptive computation validation

The CPU runs used the saved M6 pointwise model and the early tower's item vectors, indexed by FAISS HNSW. Both used seed 42 for the workload, one model thread, and a warm serial process. The reference host was an AMD Ryzen 7 6800HS under WSL2. The first two validation days, April 22–23 in UTC+08:00, supplied calibration. Paired measurement used April 24–30. Both phases sampled up to 128 windows per exposure regime. Each selected window had at least one resolved positive on the common indexed catalogue. [Replay protocol](../decisions/0008-staged-budget-controller.md).

| Run | Indexed items | Calibration standard / randomized | Measurement standard / randomized |
| --- | ---: | ---: | ---: |
| Full | 6,842 | 128 / 128 | 128 / 128 |
| Dev | 2,268 | 128 / 68 | 128 / 128 |

The full measurement sample had 190 eligible positives out of 191 resolved positives in the selected standard windows and 258 out of 281 in their randomized counterparts. Relevance uses all eligible observed positives in each window, including positives missed by the selected retrieval profile. The metric reflects catalogue recovery of logged positives.

## Fixed calibration

Actual p95 is the processing time measured across whole requests. Stage p95 values are pooled over calibration requests that ran every cascade stage. The controller uses them as planning estimates.

| Profile | Standard NDCG@10 / actual p95 ms | Randomized NDCG@10 / actual p95 ms | Retrieval p95 ms | Ranking p95 ms | Re-ranking p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 0.00757 / 7.11 | 0.00236 / 6.61 | 1.595 | 4.625 | 0.730 |
| Balanced | 0.00681 / 9.89 | 0.00455 / 9.87 | 2.082 | 7.219 | 0.789 |
| Quality | 0.00761 / 18.79 | 0.00000 / 17.49 | 3.217 | 14.388 | 0.862 |

The fitted decision reserve was 0.350 ms. The first sweep at 2, 4 and 8 ms primarily exercised the fast path and fallbacks. The reference workload includes 16 and 32 ms to exercise balanced and quality admission using the same rules.

## Full paired measurement

Each cell is NDCG@10 / total p95 ms / actual SLO miss rate. Queued scenarios add 0.5 ms already elapsed and two in-flight requests as policy inputs. Total latency includes the supplied queue time.

### Standard exposures

| Budget ms | Queue | Fast | Balanced | Quality | Adaptive |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2 | Idle | 0.00604 / 7.14 / 93.0% | 0.01021 / 9.10 / 93.0% | 0.01082 / 18.18 / 93.0% | 0.01213 / 0.34 / 0.0% |
| 2 | Injected | 0.00604 / 7.66 / 93.0% | 0.01021 / 10.39 / 93.0% | 0.01082 / 19.00 / 93.0% | 0.01213 / 0.83 / 0.0% |
| 4 | Idle | 0.00604 / 7.44 / 91.4% | 0.01021 / 10.54 / 93.0% | 0.01082 / 18.91 / 93.0% | 0.01717 / 2.20 / 0.0% |
| 4 | Injected | 0.00604 / 8.64 / 93.0% | 0.01021 / 11.83 / 93.0% | 0.01082 / 20.20 / 93.0% | 0.01717 / 2.69 / 0.0% |
| 8 | Idle | 0.00604 / 7.61 / 4.7% | 0.01021 / 10.85 / 37.5% | 0.01082 / 20.47 / 93.0% | 0.00604 / 7.20 / 1.6% |
| 8 | Injected | 0.00604 / 8.12 / 5.5% | 0.01021 / 11.43 / 41.4% | 0.01082 / 20.84 / 93.0% | 0.01717 / 2.58 / 0.8% |
| 16 | Idle | 0.00604 / 9.00 / 0.0% | 0.01021 / 11.63 / 0.8% | 0.01082 / 20.63 / 36.7% | 0.01021 / 11.53 / 0.0% |
| 16 | Injected | 0.00604 / 8.28 / 0.8% | 0.01021 / 11.15 / 2.3% | 0.01082 / 18.54 / 32.0% | 0.01021 / 11.08 / 0.8% |
| 32 | Idle | 0.00604 / 8.51 / 0.0% | 0.01021 / 11.10 / 0.0% | 0.01082 / 19.57 / 0.0% | 0.01082 / 19.01 / 0.0% |
| 32 | Injected | 0.00604 / 7.50 / 0.0% | 0.01021 / 10.74 / 0.0% | 0.01082 / 18.94 / 0.0% | 0.01082 / 18.29 / 0.8% |

### Randomized exposures

| Budget ms | Queue | Fast | Balanced | Quality | Adaptive |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2 | Idle | 0.00302 / 7.17 / 89.1% | 0.00302 / 10.72 / 89.1% | 0.00302 / 19.05 / 89.1% | 0.00302 / 0.36 / 0.8% |
| 2 | Injected | 0.00302 / 7.62 / 89.1% | 0.00302 / 9.31 / 89.1% | 0.00302 / 18.36 / 89.1% | 0.00302 / 0.79 / 0.0% |
| 4 | Idle | 0.00302 / 7.92 / 87.5% | 0.00302 / 10.68 / 89.1% | 0.00302 / 21.23 / 89.1% | 0.00302 / 2.41 / 0.8% |
| 4 | Injected | 0.00302 / 7.43 / 89.1% | 0.00302 / 10.50 / 89.1% | 0.00302 / 18.40 / 89.1% | 0.00302 / 2.39 / 0.0% |
| 8 | Idle | 0.00302 / 6.53 / 0.8% | 0.00302 / 9.43 / 19.5% | 0.00302 / 17.46 / 89.1% | 0.00302 / 7.09 / 0.0% |
| 8 | Injected | 0.00302 / 6.89 / 0.8% | 0.00302 / 9.55 / 28.1% | 0.00302 / 17.76 / 89.1% | 0.00302 / 2.29 / 0.0% |
| 16 | Idle | 0.00302 / 8.20 / 0.0% | 0.00302 / 11.00 / 0.0% | 0.00302 / 20.73 / 42.2% | 0.00302 / 11.21 / 0.0% |
| 16 | Injected | 0.00302 / 8.26 / 0.0% | 0.00302 / 11.19 / 0.0% | 0.00302 / 20.35 / 55.5% | 0.00302 / 11.14 / 0.0% |
| 32 | Idle | 0.00302 / 8.11 / 0.0% | 0.00302 / 10.66 / 0.8% | 0.00302 / 20.57 / 0.8% | 0.00302 / 19.71 / 0.8% |
| 32 | Injected | 0.00302 / 7.74 / 0.0% | 0.00302 / 9.88 / 0.0% | 0.00302 / 19.11 / 0.0% | 0.00302 / 19.95 / 0.0% |

Adaptive controller p95 ranged from 22.1 to 94.3 µs per request across these scenarios. At 2 ms the adaptive path used popularity fallback. At 4 ms it returned the fast retrieval order for warm users. At 16 ms it admitted balanced on all 233 warm windows across regimes. At 32 ms it admitted quality on 194 warm windows and balanced on the remaining 39 in each load scenario. The full report also includes Recall@10, p50 and p99, processing-only timing, predicted and actual misses, stage-level measurements and exit counts.

For the standard windows at idle 16 ms, adaptive matched the fixed balanced NDCG@10 of 0.01021, with p95 of 11.53 ms versus 11.63 ms and zero misses versus one. At idle 32 ms it matched fixed quality's NDCG@10 of 0.01082. Randomized NDCG@10 was 0.00302 for every arm in this sample. These observed outcomes are descriptive. The benchmark uses one seed, a small positive-supported sample and injected load inputs. Multi-seed uncertainty, final-test results, and real concurrency and service latency are pending.

## Reproduce

Use the M8 command with the full or development data and the matching M6 artifacts. The seed fixes query sampling and order. Wall-clock timing and timing-dependent choices can vary between runs. [Commands](../../README.md).

| Local run directory | Report SHA-256 | Trace SHA-256 |
| --- | --- | --- |
| `data/experiments/m8-full-sweep` | `44dd73b002e2c84ee25f5f2666f2823db567edbc7065b78ce01b58628a4503ad` | `26c0e8c4813e4ca4ece587951a17a6fd8a55bbb7b98676df3f59dc8f6082074a` |
| `data/experiments/m8-dev-sweep` | `3ce3bfa13b7a02c04491410ac7072017e7a612c9ff17d5ee605a301747c19cbe` | `1d93eff2559b6cb458ccdedd5ad529e7e506d408a277e41831f5b66d5d199893` |
