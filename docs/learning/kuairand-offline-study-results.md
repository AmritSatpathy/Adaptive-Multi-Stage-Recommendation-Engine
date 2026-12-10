# KuaiRand-Pure offline policy and stage evaluation

The full-data study reused the frozen M6 tower and pointwise model, the M8 HNSW index and measured stage costs, and M7 re-ranking. It used workload and candidate-sampling seeds 42, 123 and 2024. Validation covered April 24–30, 2022 in UTC+08:00, after the M8 calibration slice. The final test started May 1. The comparison used 1,000 paired bootstrap draws, a warm single-thread CPU process, and zero injected queue time. [Study protocol](../decisions/0009-frozen-offline-study.md).

## Support and plan

| Phase | Exposure | All positive windows | Positive windows outside index | Sampled windows | Distinct sampled users | Sampled eligible / observed positives |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Validation | Standard | 36,291 | 249 | 768 | 753 | 1,053 / 1,054 |
| Validation | Randomized | 26,572 | 1,243 | 768 | 737 | 1,413 / 1,496 |
| Final test | Standard | 41,684 | 203 | 768 | 748 | 1,064 / 1,066 |
| Final test | Randomized | 61,912 | 2,629 | 768 | 756 | 1,654 / 1,765 |

The selection uses standard-exposure validation NDCG@10 among fixed profiles with measured p95 at or below the budget. The comparator selected for a budget is also used for randomized exposures and retained on the final test, even if the measured test latency changes.

| Budget ms | Selected fixed | Standard validation NDCG@10 | Standard validation p95 ms |
| ---: | --- | ---: | ---: |
| 8 | Fast | 0.00960 | 7.38 |
| 16 | Fast | 0.00960 | 8.52 |
| 32 | Fast | 0.00960 | 7.86 |

## Final catalogue recovery

Each policy cell is NDCG@10 / p95 ms / deadline-miss rate. Differences are adaptive minus the fixed comparator, with paired 95% intervals. Negative latency differences favor adaptive.

| Exposure | Budget ms | Adaptive | Frozen fixed | Δ NDCG@10 | Δ p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 8 | 0.00345 / 6.01 / 0.5% | Fast 0.00345 / 6.06 / 0.5% | +0.00000 [+0.00000, +0.00000] | -0.05 [-0.30, +0.07] |
| Standard | 16 | 0.00166 / 9.59 / 0.3% | Fast 0.00345 / 6.67 / 0.1% | -0.00179 [-0.00358, -0.00022] | +2.93 [+2.33, +3.47] |
| Standard | 32 | 0.00155 / 17.00 / 0.3% | Fast 0.00345 / 6.65 / 0.0% | -0.00190 [-0.00416, +0.00041] | +10.35 [+9.87, +10.83] |
| Randomized | 8 | 0.00130 / 6.00 / 0.3% | Fast 0.00130 / 5.94 / 0.1% | +0.00000 [+0.00000, +0.00000] | +0.06 [-0.25, +0.16] |
| Randomized | 16 | 0.00151 / 9.17 / 0.3% | Fast 0.00130 / 6.44 / 0.3% | +0.00020 [+0.00000, +0.00061] | +2.74 [+2.23, +3.11] |
| Randomized | 32 | 0.00214 / 17.18 / 0.4% | Fast 0.00130 / 6.77 / 0.0% | +0.00084 [+0.00000, +0.00231] | +10.41 [+10.26, +10.59] |

At 8 ms, adaptive matched the fixed policy's NDCG@10 in both regimes. At 16 ms on standard exposures, adaptive reduced NDCG@10 while increasing p95. At 32 ms on randomized exposures, adaptive increased the point estimate for NDCG@10, with a quality interval reaching zero and a p95 increase of 10.41 ms. The observed results give no consistent quality–latency advantage to the adaptive rule.

### Quality–latency frontiers

These arm–budget points are nondominated on measured p95 and NDCG@10 within each phase and regime. The final frontier includes the policies locked in the validation plan.

| Phase | Exposure | Nondominated settings |
| --- | --- | --- |
| Validation | Standard | `8ms/adaptive` |
| Validation | Randomized | `16ms/fast`, `16ms/adaptive` |
| Final test | Standard | `8ms/adaptive` |
| Final test | Randomized | `8ms/fast`, `16ms/adaptive`, `32ms/adaptive` |

### Final coverage by cohort

The highest tested budget is shown. Coverage divides the distinct IDs returned by the 6,842 indexed items. History and item-indexing cohorts are separate slices of the same windows.

| Exposure | Cohort | Queries | Distinct users | Adaptive NDCG@10 | Adaptive catalogue coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | all positives indexed | 766 | 746 | 0.00156 | 4.97% |
| Standard | cold user | 94 | 90 | 0.00455 | 0.15% |
| Standard | some positives outside index | 2 | 2 | 0.00000 | 0.29% |
| Standard | warm 1 to 4 | 49 | 47 | 0.00000 | 1.51% |
| Standard | warm 5 plus | 625 | 611 | 0.00122 | 4.62% |
| Randomized | all positives indexed | 669 | 663 | 0.00246 | 4.38% |
| Randomized | cold user | 98 | 98 | 0.01020 | 0.15% |
| Randomized | some positives outside index | 99 | 98 | 0.00000 | 2.46% |
| Randomized | warm 1 to 4 | 66 | 66 | 0.00000 | 1.62% |
| Randomized | warm 5 plus | 604 | 592 | 0.00107 | 3.95% |

### Final results by workload seed

These are the highest-budget catalogue comparisons. Each seed uses distinct windows within an exposure regime.

| Exposure | Seed | Adaptive | Frozen fixed |
| --- | ---: | ---: | ---: |
| Standard | 42 | 0.00243 / 16.50 / 0.4% | Fast 0.00354 / 6.65 / 0.0% |
| Standard | 123 | 0.00120 / 17.29 / 0.4% | Fast 0.00120 / 6.65 / 0.0% |
| Standard | 2024 | 0.00103 / 16.74 / 0.0% | Fast 0.00562 / 6.53 / 0.0% |
| Randomized | 42 | 0.00000 / 17.31 / 0.8% | Fast 0.00000 / 6.76 / 0.0% |
| Randomized | 123 | 0.00000 / 17.21 / 0.0% | Fast 0.00000 / 6.78 / 0.0% |
| Randomized | 2024 | 0.00643 / 17.06 / 0.4% | Fast 0.00391 / 6.70 / 0.0% |

## Final stage ablations

Compare rows within each protocol and regime. The two restricted protocols use exact ordering of the candidate pool before pointwise ranking. Their NDCG values use different candidate and exposure support from catalogue recovery.

| Protocol | Exposure | Windows | Retrieval NDCG@10 | Pointwise NDCG@10 | MMR NDCG@10 | Δ MMR vs. pointwise |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Catalogue | Standard | 768 | 0.00414 | 0.00199 | 0.00155 | -0.00043 [-0.00131, +0.00000] |
| Catalogue | Randomized | 768 | 0.00287 | 0.00191 | 0.00214 | +0.00023 [+0.00000, +0.00069] |
| Logged mixed | Standard | 251 | 0.79245 | 0.81076 | 0.81056 | -0.00020 [-0.00112, +0.00053] |
| Logged mixed | Randomized | 668 | 0.63776 | 0.65125 | 0.65138 | +0.00013 [-0.00111, +0.00138] |
| Sampled unobserved | Standard | 768 | 0.14272 | 0.13840 | 0.13372 | -0.00468 [-0.00790, -0.00123] |
| Sampled unobserved | Randomized | 768 | 0.06164 | 0.06738 | 0.06730 | -0.00008 [-0.00221, +0.00232] |

Pointwise scoring raised the NDCG point estimate inside the logged mixed pools in both regimes and lowered it in both catalogue ablations. Candidate support changes the measured comparison.

## Reproduction and interpretation

The seeds vary paired workloads and candidate samples, while the trained model artifacts remain fixed. Timing and adaptive choices may vary between runs. The reported uncertainty is conditional on the sampled windows and frozen artifacts. The latency bootstrap has three trial units, and small cohorts have correspondingly limited support. Logged exposures and sampled alternatives leave unknown item outcomes. The evaluation measures offline catalogue recovery and ranking on supported pools. Actual throughput and real HTTP concurrency are M10 measurements.

Each phase records all relevance metrics, per-seed and cohort support, item coverage, embedding diversity and exposure novelty. Its trace stores the paired requests and outputs, and `frontier.svg` visualizes the reported points. The development validation smoke sampled 24 windows per seed and regime. The official held-out files were opened for the full frozen final run. [Commands](../../README.md).

| Run | Report SHA-256 | Trace SHA-256 |
| --- | --- | --- |
| `data/experiments/m9-full-study` | `3311396e53557435b2c34264468d1ee69b431f9cb23d78ab0c27ed4b45a9f608` | `36522e024e0b6c0f5e396b2c4b9615b45c42c7a974fd5099178d4561ec54d6c0` |
| `data/experiments/m9-full-study/final` | `9cca152cb9bc3931b044d4e8ba63f68e78470f0ab146ef83f510c0bbda6e048c` | `a01d6ad8264b2a1da9ca5da03b1cd01d64e44af024e9578713697873eaf1bcdd` |

Frozen plan SHA-256 `b267e9bbf8fcbf278a194674152eeffdf5335f16e7f9075090ac3b0e534bdbf4`.
