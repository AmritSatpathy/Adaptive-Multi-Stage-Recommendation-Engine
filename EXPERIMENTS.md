# Experiments

E0 verified data preparation, E1 measured the first retrieval baselines, and M3 extended the same comparison to matrix factorization. Subsequent experiments cover neural retrieval, ranking, and serving performance. [Dataset audit](docs/learning/kuairand-pure-audit.md) · [E1 results](docs/learning/kuairand-baseline-results.md) · [Factorization results](docs/learning/kuairand-factorization-results.md).

## Evaluation protocols

| Protocol | Candidate and outcome definition | Interpretation |
| --- | --- | --- |
| Full eligible catalogue | Score all available candidates under a shared as-of eligibility rule. Use observed held-out positives in the query's label window as relevance. | Measures recovery of known positives under the logs. Incomplete labels and the logging policy affect interpretation. |
| Sampled candidates | Freeze eligible samples, known positives and sampler seed per query. Track sampled unobserved items separately from exposed outcomes. | Report ranking relative to the declared sampling distribution and count. |
| Logged standard exposures | Assess binary outcome prediction on observed standard exposures. Evaluate ranking within a group only after validating its offline query definition. | Conditional on the production logging policy and recorded surfaces. |
| Logged random exposures | Keep randomized video substitutions separate. Evaluate binary predictions on supported rows, stratified by surface where sample sizes permit. | Conditional on intervention contexts and pool support. Replay or IPS requires a separately established estimand and validated propensities. |

E1 uses full-catalogue ranking and reports relevance from standard and randomized exposures separately. Exposure-only binary prediction is a later evaluation task. [E1 validation protocol](docs/decisions/0002-matched-baseline-validation.md).

Use the same split, query construction, target, eligible item IDs, and ties policy across model arms. At each query freeze features and state their availability assumptions. Report query counts, support and exclusions, including ineligible observed positives, empty denominators, and rows excluded due to ambiguous exposure identity. Use `is_click` under its mixed UI definition. Treat unobserved items as unknown outcomes.

Use macro query-level Recall, Precision, NDCG, MRR and Hit Rate at fixed cutoffs where ground truth is defined. Document whether requests with zero positives enter each summary. Report AUC and log loss only on observed outcome tasks with prediction scores, calibration and sample weighting specified. Report catalogue coverage over the eligible catalogue union, intra-list diversity with one archived similarity definition, and novelty using training-only smoothed item frequencies. Include count and metric tables for history/activity buckets and cold user/item groups defined relative to the training vocabulary.

## Controlled comparisons

| ID | Vary | Hold fixed and measure |
| --- | --- | --- |
| E1 | Random, popularity, time decay, item–item CF | Completed at shared eligibility and cutoffs. Reports Recall@10, NDCG@10, and cohort and support counts. |
| E2 | ALS, BPR and two towers | Matrix factorization uses the E1 split, eligible items, queries and ranking metrics. Two-tower comparison is planned for M4. |
| E3 | Negative provenance and sampling strategy, history pooling, embedding dimensions | M3 compares two BPR negative sources under shared hyperparameters and seeds, and reports differences in training support. History pooling and embedding dimension ablations remain planned. |
| E4 | Exact versus HNSW, effort and retrieval width | Same vectors, score, eligibility, threads, warm-up and batch sizes. Report recall to exact, p50/p95/p99, index build, memory and throughput. |
| E5 | Retrieval order, pointwise click predictor and LambdaMART | Same retrieval candidates and supported evaluation queries. Report candidate inclusion, ranking and click prediction metrics where applicable. |
| E6 | Re-ranking weights, category or popularity features | Same input scores and list lengths. Report relevance, coverage, diversity and novelty. |
| E7 | Fixed fast/balanced/quality and adaptive policies | Same process resources, replay trace, arrival pattern, concurrency and per-request budgets. Record stage and controller cost, end-to-end percentiles, throughput and SLO attainment. |
| E8 | Cohort and exposure sensitivity across E1–E7 | Report activity, short histories, cold IDs, and standard versus random exposures. Report sample sizes and uncertainty by protocol. |

Use seeds 42, 123 and 2024 for stochastic comparisons initially. Preserve paired requests across arms and report seed-level estimates. For uncertainty in model differences, resample users with all their paired requests and compute 95% bootstrap intervals. For latency, repeat whole workload trials and use trial or time-block resampling where observations are dependent. Save the seed, bootstrap setup, hardware, OS, dependency versions, dataset and artifact checksums, configuration, and effective process/thread settings.

Select hyperparameters and thresholds using validation. Before opening final model evaluation, freeze selected artifacts and test protocols. Use NDCG@10 and end-to-end p95 for the primary quality–latency Pareto frontier, with budget-attainment rate and p99 alongside it. Compare the adaptive policy against the strongest fixed profile at each feasible budget and report paired differences and uncertainty. Label timing from a service under actual HTTP load separately from timing replayed by a simulator. Serving latency and adaptive policy effects remain unmeasured.
